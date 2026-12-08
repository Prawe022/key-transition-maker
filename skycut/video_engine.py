from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


ProgressCallback = Callable[[int], None]


@dataclass(frozen=True)
class VideoOptions:
    strip_count: int = 12
    duration: float = 9.0
    fps: int = 30
    width: int = 1920
    height: int = 1080
    border: int = 4


@dataclass
class PatchAsset:
    fill: np.ndarray
    outline: np.ndarray
    combined: np.ndarray
    x: int
    y: int


@dataclass
class PinAsset:
    fill: np.ndarray
    outline: np.ndarray
    combined: np.ndarray
    x: int
    source_top: int
    center_x: int


@dataclass
class PreparedScene:
    original: np.ndarray
    keep_alpha: np.ndarray
    roi: tuple[int, int, int, int]
    key: PatchAsset
    rail: PatchAsset
    pins: list[PinAsset]
    skyline: np.ndarray
    initial_pin_y: int
    key_entry_dx: int
    element_bbox: tuple[int, int, int, int]


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def _smootherstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value**3 * (value * (value * 6.0 - 15.0) + 10.0)


def _alpha_over(
    destination: np.ndarray,
    source: np.ndarray,
    x: int,
    y: int,
    opacity: float = 1.0,
    extra_alpha: np.ndarray | None = None,
) -> None:
    """Composite an RGBA patch onto an RGB image, clipping at canvas edges."""
    if source.size == 0 or opacity <= 0.0:
        return
    canvas_h, canvas_w = destination.shape[:2]
    patch_h, patch_w = source.shape[:2]
    dst_x1, dst_y1 = max(0, x), max(0, y)
    dst_x2, dst_y2 = min(canvas_w, x + patch_w), min(canvas_h, y + patch_h)
    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return
    src_x1, src_y1 = dst_x1 - x, dst_y1 - y
    src_x2, src_y2 = src_x1 + (dst_x2 - dst_x1), src_y1 + (dst_y2 - dst_y1)
    patch = source[src_y1:src_y2, src_x1:src_x2]
    alpha = patch[..., 3:4].astype(np.float32) / 255.0
    alpha *= float(opacity)
    if extra_alpha is not None:
        alpha *= extra_alpha[dst_y1:dst_y2, dst_x1:dst_x2, None].astype(
            np.float32
        )
    target = destination[dst_y1:dst_y2, dst_x1:dst_x2]
    blended = patch[..., :3].astype(np.float32) * alpha + target.astype(
        np.float32
    ) * (1.0 - alpha)
    target[:] = np.clip(blended, 0, 255).astype(np.uint8)


def _combine_rgba(bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    rgb = np.zeros(bottom.shape[:2] + (3,), dtype=np.uint8)
    _alpha_over(rgb, bottom, 0, 0)
    _alpha_over(rgb, top, 0, 0)
    bottom_alpha = bottom[..., 3].astype(np.float32) / 255.0
    top_alpha = top[..., 3].astype(np.float32) / 255.0
    alpha = top_alpha + bottom_alpha * (1.0 - top_alpha)
    return np.dstack((rgb, np.round(alpha * 255.0).astype(np.uint8)))


def _outline_for(alpha: np.ndarray, thickness: int) -> np.ndarray:
    thickness = max(1, int(thickness))
    kernel_size = thickness * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    dilated = cv2.dilate(alpha, kernel, iterations=1)
    eroded = cv2.erode(alpha, kernel, iterations=1)
    ring = np.clip(
        dilated.astype(np.int16) - eroded.astype(np.int16), 0, 255
    ).astype(np.uint8)
    outline = np.zeros(alpha.shape + (4,), dtype=np.uint8)
    outline[..., 3] = ring
    return outline


def _rgba_from(rgb: np.ndarray, alpha: np.ndarray, border: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alpha_u8 = alpha.astype(np.uint8)
    thickness = max(1, int(border))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (thickness * 2 + 1, thickness * 2 + 1)
    )
    eroded = cv2.erode(alpha_u8, kernel, iterations=1)
    inner_edge = alpha_u8.astype(np.int16) - eroded.astype(np.int16)
    styled_rgb = rgb.copy()
    styled_rgb[inner_edge > 16] = 0
    fill = np.dstack((styled_rgb, alpha_u8))
    outline = _outline_for(alpha_u8, thickness)
    return fill, outline, _combine_rgba(outline, fill)


def _crop_rgba(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    yy, xx = np.where(image[..., 3] > 0)
    if xx.size == 0:
        return np.zeros((1, 1, 4), dtype=np.uint8), (0, 0)
    x1, x2 = int(xx.min()), int(xx.max()) + 1
    y1, y2 = int(yy.min()), int(yy.max()) + 1
    return np.ascontiguousarray(image[y1:y2, x1:x2]), (x1, y1)


def _rotated_about_left(
    patch: np.ndarray, angle_degrees: float
) -> tuple[np.ndarray, tuple[int, int]]:
    if abs(angle_degrees) < 0.01:
        return patch, (0, 0)
    h, w = patch.shape[:2]
    pivot = np.array([0.0, h * 0.5], dtype=np.float32)
    matrix = cv2.getRotationMatrix2D(tuple(pivot), angle_degrees, 1.0)
    corners = np.array(
        [[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], dtype=np.float32
    )
    transformed = corners @ matrix.T
    min_x, min_y = np.floor(transformed.min(axis=0)).astype(int)
    max_x, max_y = np.ceil(transformed.max(axis=0)).astype(int)
    matrix[0, 2] -= min_x
    matrix[1, 2] -= min_y
    rotated = cv2.warpAffine(
        patch,
        matrix,
        (max(1, max_x - min_x), max(1, max_y - min_y)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return rotated, (int(min_x), int(min_y))


class LockKeyVideoEngine:
    """Generate the building-pin/key animation demonstrated by the reference video."""

    def __init__(
        self,
        rgb: np.ndarray,
        keep_alpha: np.ndarray,
        building_selection: tuple[int, int, int, int],
        options: VideoOptions,
    ) -> None:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("输入图像必须是 RGB 三通道格式")
        if keep_alpha.shape != rgb.shape[:2]:
            raise ValueError("建筑蒙版尺寸与原图不一致")
        self.rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        self.keep_alpha = np.ascontiguousarray(keep_alpha, dtype=np.uint8)
        self.selection = building_selection
        self.options = options
        self.scene = self._prepare_scene()

    def _fit_to_output(
        self,
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
        out_w, out_h = self.options.width, self.options.height
        src_h, src_w = self.rgb.shape[:2]
        scale = min(out_w / src_w, out_h / src_h)
        fit_w, fit_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
        offset_x, offset_y = (out_w - fit_w) // 2, (out_h - fit_h) // 2
        interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized_rgb = cv2.resize(
            self.rgb, (fit_w, fit_h), interpolation=interpolation
        )
        resized_alpha = cv2.resize(
            self.keep_alpha, (fit_w, fit_h), interpolation=cv2.INTER_LINEAR
        )
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        alpha = np.zeros((out_h, out_w), dtype=np.uint8)
        canvas[offset_y : offset_y + fit_h, offset_x : offset_x + fit_w] = resized_rgb
        alpha[offset_y : offset_y + fit_h, offset_x : offset_x + fit_w] = resized_alpha

        x1, y1, x2, y2 = self.selection
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        mapped = (
            int(np.clip(offset_x + round(x1 * scale), 0, out_w - 2)),
            int(np.clip(offset_y + round(y1 * scale), 0, out_h - 2)),
            int(np.clip(offset_x + round(x2 * scale), 2, out_w)),
            int(np.clip(offset_y + round(y2 * scale), 2, out_h)),
        )
        if mapped[2] - mapped[0] < 30 or mapped[3] - mapped[1] < 30:
            raise ValueError("锁芯建筑区域太小，请框选一段完整的城市天际线")
        return canvas, alpha, mapped

    @staticmethod
    def _skyline_profile(
        keep_alpha: np.ndarray, roi: tuple[int, int, int, int]
    ) -> np.ndarray:
        x1, y1, x2, y2 = roi
        profile = np.full(keep_alpha.shape[1], y2 - 1, dtype=np.float32)
        region = keep_alpha[y1:y2, x1:x2] > 96
        for local_x in range(region.shape[1]):
            yy = np.flatnonzero(region[:, local_x])
            if yy.size:
                profile[x1 + local_x] = y1 + float(yy[0])
        segment = profile[x1:x2]
        if segment.size >= 5:
            kernel = min(9, segment.size if segment.size % 2 else segment.size - 1)
            if kernel >= 3:
                pad = kernel // 2
                padded = np.pad(segment, (pad, pad), mode="edge")
                windows = np.lib.stride_tricks.sliding_window_view(padded, kernel)
                profile[x1:x2] = np.median(windows, axis=1)
        return profile

    def _make_key(
        self,
        original: np.ndarray,
        keep_alpha: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> PatchAsset:
        height, width = keep_alpha.shape
        x1, y1, x2, y2 = roi
        roi_h = y2 - y1
        shaft_top = max(8, y1 - max(12, round(height * 0.045)))
        head_right = width - max(10, round(width * 0.02))
        head_start = min(
            max(x1 + 20, x2 - round(width * 0.03)),
            head_right - 80,
        )
        head_width = max(80, head_right - head_start)
        head_top = max(8, shaft_top - round(height * 0.12))
        head_bottom = min(height - 8, y2 + round(height * 0.04))
        head_center_y = (head_top + head_bottom) // 2

        mechanical = np.zeros((height, width), dtype=np.uint8)
        tip = max(18, round(width * 0.018))
        shaft_polygon = np.array(
            [
                [x1 + tip, shaft_top],
                [x2 + round(width * 0.02), shaft_top],
                [x2 + round(width * 0.02), y2],
                [x1 + tip, y2],
                [x1, y2 - tip],
                [x1, shaft_top + tip],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mechanical, [shaft_polygon], 255)

        sky_alpha = 255 - keep_alpha
        shaft_alpha = cv2.bitwise_and(sky_alpha, mechanical)

        head_mask = np.zeros_like(mechanical)
        shoulder = max(24, round(head_width * 0.13))
        head_polygon = np.array(
            [
                [head_start, shaft_top],
                [head_start + shoulder, head_top + round((head_bottom - head_top) * 0.08)],
                [head_start + round(head_width * 0.42), head_top],
                [head_right - shoulder, head_top],
                [head_right, head_center_y],
                [head_right - shoulder, head_bottom],
                [head_start + round(head_width * 0.38), head_bottom],
                [head_start, y2],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(head_mask, [head_polygon], 255)
        radius = max(20, round(min(head_width, head_bottom - head_top) * 0.18))
        hole_x = head_start + round(head_width * 0.58)
        cv2.circle(head_mask, (hole_x, head_center_y), radius, 0, thickness=-1)

        key_alpha = np.maximum(shaft_alpha, head_mask)
        # A very small blur gives anti-aliased mechanical edges without softening teeth.
        key_alpha = cv2.GaussianBlur(key_alpha, (0, 0), sigmaX=0.45)
        fill_full, outline_full, combined_full = _rgba_from(
            original, key_alpha, self.options.border
        )
        combined, (bx, by) = _crop_rgba(combined_full)
        fill = np.ascontiguousarray(
            fill_full[by : by + combined.shape[0], bx : bx + combined.shape[1]]
        )
        outline = np.ascontiguousarray(
            outline_full[by : by + combined.shape[0], bx : bx + combined.shape[1]]
        )
        return PatchAsset(fill, outline, combined, bx, by)

    def _make_rail(
        self,
        original: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> PatchAsset:
        height, _ = original.shape[:2]
        x1, y1, x2, _ = roi
        rail_h = max(5, round(height * 0.009))
        rail_y = max(5, y1 - round(height * 0.055))
        sample_y = max(0, y1 - round(height * 0.095))
        sample = original[sample_y : sample_y + rail_h, x1:x2]
        if sample.shape[0] != rail_h:
            sample = cv2.resize(sample, (x2 - x1, rail_h), interpolation=cv2.INTER_LINEAR)
        alpha = np.full(sample.shape[:2], 255, dtype=np.uint8)
        fill, outline, combined = _rgba_from(sample, alpha, max(1, self.options.border // 2))
        return PatchAsset(fill, outline, combined, x1, rail_y)

    def _make_pins(
        self,
        original: np.ndarray,
        keep_alpha: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> list[PinAsset]:
        x1, y1, x2, y2 = roi
        count = int(np.clip(self.options.strip_count, 4, 32))
        edges = np.linspace(x1, x2, count + 1).round().astype(int)
        pins: list[PinAsset] = []
        for index in range(count):
            px1, px2 = int(edges[index]), int(edges[index + 1])
            if px2 <= px1:
                continue
            region_alpha = keep_alpha[y1:y2, px1:px2]
            yy = np.flatnonzero(np.any(region_alpha > 96, axis=1))
            if yy.size == 0:
                continue
            top = y1 + int(yy[0])
            rgb_patch = original[top:y2, px1:px2]
            alpha_patch = keep_alpha[top:y2, px1:px2]
            fill, outline, combined = _rgba_from(
                rgb_patch, alpha_patch, self.options.border
            )
            pins.append(
                PinAsset(
                    fill=fill,
                    outline=outline,
                    combined=combined,
                    x=px1,
                    source_top=top,
                    center_x=(px1 + px2) // 2,
                )
            )
        if len(pins) < 3:
            raise ValueError("框选区域内识别到的建筑太少，请重新框选城市天际线")
        return pins

    def _prepare_scene(self) -> PreparedScene:
        original, keep_alpha, roi = self._fit_to_output()
        skyline = self._skyline_profile(keep_alpha, roi)
        key = self._make_key(original, keep_alpha, roi)
        rail = self._make_rail(original, roi)
        pins = self._make_pins(original, keep_alpha, roi)
        x1, y1, x2, y2 = roi
        initial_pin_y = y1 + round((y2 - y1) * 0.20)
        entry_dx = max(80, (x2 - x1) + round(self.options.width * 0.035))
        element_bbox = (
            min(key.x, rail.x, x1),
            min(key.y, rail.y, y1),
            max(key.x + key.fill.shape[1], rail.x + rail.fill.shape[1], x2),
            max(key.y + key.fill.shape[0], rail.y + rail.fill.shape[0], y2),
        )
        return PreparedScene(
            original=original,
            keep_alpha=keep_alpha,
            roi=roi,
            key=key,
            rail=rail,
            pins=pins,
            skyline=skyline,
            initial_pin_y=initial_pin_y,
            key_entry_dx=entry_dx,
            element_bbox=element_bbox,
        )

    def _pin_y(self, pin: PinAsset, key_dx: int) -> int:
        scene = self.scene
        x1, _, x2, _ = scene.roi
        sample_x = pin.center_x - key_dx
        if sample_x < x1 or sample_x >= x2:
            return scene.initial_pin_y
        base_profile = float(scene.skyline[pin.center_x])
        sampled_profile = float(scene.skyline[sample_x])
        target = pin.source_top + sampled_profile - base_profile
        strip_width = max(4, pin.fill.shape[1])
        front_x = x1 + key_dx
        contact = _smoothstep((pin.center_x - front_x) / (strip_width * 1.35))
        y = scene.initial_pin_y * (1.0 - contact) + target * contact
        return int(round(y))

    def _draw_pins(
        self,
        frame: np.ndarray,
        key_dx: int,
        outlines_only: bool = False,
        opacity: float = 1.0,
        extra_alpha: np.ndarray | None = None,
    ) -> None:
        for pin in self.scene.pins:
            patch = pin.outline if outlines_only else pin.combined
            _alpha_over(
                frame,
                patch,
                pin.x,
                self._pin_y(pin, key_dx),
                opacity,
                extra_alpha,
            )

    def _draw_final_elements(
        self,
        frame: np.ndarray,
        outlines_only: bool = False,
        opacity: float = 1.0,
        extra_alpha: np.ndarray | None = None,
    ) -> None:
        scene = self.scene
        rail_patch = scene.rail.combined if not outlines_only else scene.rail.combined
        key_patch = scene.key.outline if outlines_only else scene.key.combined
        _alpha_over(
            frame,
            rail_patch,
            scene.rail.x,
            scene.rail.y,
            opacity,
            extra_alpha,
        )
        _alpha_over(
            frame,
            key_patch,
            scene.key.x,
            scene.key.y,
            opacity,
            extra_alpha,
        )
        self._draw_pins(frame, 0, outlines_only, opacity, extra_alpha)

    def _soft_reveal_mask(self, progress: float) -> np.ndarray:
        scene = self.scene
        height, width = scene.original.shape[:2]
        p = _smootherstep(progress)
        x1, y1, x2, y2 = scene.element_bbox
        margin_x, margin_y = round(width * 0.04), round(height * 0.06)
        start = (
            max(0, x1 - margin_x),
            max(0, y1 - margin_y),
            min(width, x2 + margin_x),
            min(height, y2 + margin_y),
        )
        current = (
            round(start[0] * (1.0 - p)),
            round(start[1] * (1.0 - p)),
            round(start[2] * (1.0 - p) + width * p),
            round(start[3] * (1.0 - p) + height * p),
        )
        mask = np.zeros((height, width), dtype=np.float32)
        cv2.rectangle(mask, (current[0], current[1]), (current[2], current[3]), 1.0, -1)
        sigma = max(1.0, height * (0.035 * (1.0 - p) + 0.003))
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip(mask, 0.0, 1.0)

    def _wipe_keep_mask(self, progress: float) -> np.ndarray:
        height, width = self.scene.original.shape[:2]
        p = _smootherstep(progress)
        edge = p * (width + round(width * 0.08)) - round(width * 0.04)
        feather = max(4.0, width * 0.012)
        x = np.arange(width, dtype=np.float32)
        keep = np.clip((x - edge) / feather + 0.5, 0.0, 1.0)
        return np.repeat(keep[None, :], height, axis=0)

    def render_frame(self, time_seconds: float) -> np.ndarray:
        scene = self.scene
        duration = max(3.0, float(self.options.duration))
        static_end = duration * 0.072
        rotate_end = duration * 0.183
        entry_start = duration * 0.205
        entry_end = duration * 0.606
        reveal_end = duration * 0.694
        wipe_end = duration * 0.817
        frame = np.zeros_like(scene.original)

        if time_seconds < static_end:
            _alpha_over(frame, scene.rail.combined, scene.rail.x, scene.rail.y)
            self._draw_pins(frame, scene.key_entry_dx)
            show_dy = -round(self.options.height * 0.27)
            _alpha_over(
                frame,
                scene.key.combined,
                scene.key.x,
                scene.key.y + show_dy,
            )
            return frame

        if time_seconds < rotate_end:
            p = _smootherstep(
                (time_seconds - static_end) / max(0.001, rotate_end - static_end)
            )
            _alpha_over(frame, scene.rail.combined, scene.rail.x, scene.rail.y)
            self._draw_pins(frame, scene.key_entry_dx)
            rotated, offset = _rotated_about_left(scene.key.combined, -19.0 * p)
            dx = round(self.options.width * 0.58 * p)
            dy = -round(self.options.height * 0.27) + round(
                self.options.height * 0.10 * p
            )
            opacity = 1.0 - _smoothstep((p - 0.78) / 0.22)
            _alpha_over(
                frame,
                rotated,
                scene.key.x + dx + offset[0],
                scene.key.y + dy + offset[1],
                opacity,
            )
            return frame

        if time_seconds < entry_start:
            _alpha_over(frame, scene.rail.combined, scene.rail.x, scene.rail.y)
            self._draw_pins(frame, scene.key_entry_dx)
            return frame

        if time_seconds < entry_end:
            p = _smootherstep(
                (time_seconds - entry_start) / max(0.001, entry_end - entry_start)
            )
            key_dx = round(scene.key_entry_dx * (1.0 - p))
            _alpha_over(frame, scene.rail.combined, scene.rail.x, scene.rail.y)
            _alpha_over(
                frame,
                scene.key.combined,
                scene.key.x + key_dx,
                scene.key.y,
            )
            self._draw_pins(frame, key_dx)
            return frame

        if time_seconds < reveal_end:
            p = (time_seconds - entry_end) / max(0.001, reveal_end - entry_end)
            reveal = self._soft_reveal_mask(p)
            frame[:] = np.round(
                scene.original.astype(np.float32) * reveal[..., None]
            ).astype(np.uint8)
            self._draw_final_elements(frame)
            return frame

        if time_seconds < wipe_end:
            frame[:] = scene.original
            p = (time_seconds - reveal_end) / max(0.001, wipe_end - reveal_end)
            keep = self._wipe_keep_mask(p)
            self._draw_final_elements(frame, outlines_only=True, extra_alpha=keep)
            return frame

        frame[:] = scene.original
        return frame

    def storyboard(self, times: list[float] | None = None) -> list[np.ndarray]:
        if times is None:
            d = self.options.duration
            times = [0.0, d * 0.14, d * 0.25, d * 0.43, d * 0.60, d * 0.67, d * 0.77, d * 0.92]
        return [self.render_frame(float(t)) for t in times]

    def write_video(
        self,
        output_path: str | Path,
        progress: ProgressCallback | None = None,
    ) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        total_frames = max(1, round(self.options.duration * self.options.fps))
        temp_fd, temp_name = tempfile.mkstemp(prefix="skycut_video_", suffix=".mp4")
        os.close(temp_fd)
        temporary = Path(temp_name)
        writer = cv2.VideoWriter(
            str(temporary),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(self.options.fps),
            (self.options.width, self.options.height),
        )
        if not writer.isOpened():
            temporary.unlink(missing_ok=True)
            raise RuntimeError("无法启动 MP4 编码器")
        try:
            last_percent = -1
            for frame_index in range(total_frames):
                time_seconds = frame_index / float(self.options.fps)
                rgb = self.render_frame(time_seconds)
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                percent = round((frame_index + 1) / total_frames * 100)
                if progress is not None and percent != last_percent:
                    progress(percent)
                    last_percent = percent
        finally:
            writer.release()
        if not temporary.is_file() or temporary.stat().st_size < 1024:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("MP4 编码失败，未生成有效文件")
        if output.exists():
            output.unlink()
        shutil.move(str(temporary), str(output))
        return output
