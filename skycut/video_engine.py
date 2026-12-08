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
    handle_style: str = "classic"


@dataclass
class PatchAsset:
    image: np.ndarray
    x: int
    y: int


@dataclass
class PinAsset:
    image: np.ndarray
    x: int
    source_top: int
    center_x: int
    contact_x: int


@dataclass
class PreparedScene:
    original: np.ndarray
    keep_alpha: np.ndarray
    roi: tuple[int, int, int, int]
    key: PatchAsset
    rail: PatchAsset
    pins: list[PinAsset]
    skyline: np.ndarray
    key_profile_y: np.ndarray
    pin_rest_y: int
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
) -> None:
    """Composite an RGBA patch onto an RGB image, clipping to the canvas."""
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
    target = destination[dst_y1:dst_y2, dst_x1:dst_x2]
    target[:] = np.clip(
        patch[..., :3].astype(np.float32) * alpha
        + target.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)


def _crop_rgba(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    yy, xx = np.where(image[..., 3] > 0)
    if xx.size == 0:
        return np.zeros((1, 1, 4), dtype=np.uint8), (0, 0)
    x1, x2 = int(xx.min()), int(xx.max()) + 1
    y1, y2 = int(yy.min()), int(yy.max()) + 1
    return np.ascontiguousarray(image[y1:y2, x1:x2]), (x1, y1)


class LockKeyVideoEngine:
    """Generate a skyline key transition using spring-constrained building pins."""

    SPRING_K = 980.0
    DAMPING_C = 48.0
    GRAVITY = 35.0
    RESTITUTION = 0.04
    PHYSICS_SUBSTEPS = 5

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
        self.pin_positions, self.pin_trigger_frames = self._simulate_pin_physics()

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
        profile = np.full(keep_alpha.shape[1], np.nan, dtype=np.float32)
        region = keep_alpha[y1:y2, x1:x2] > 96
        for local_x in range(region.shape[1]):
            yy = np.flatnonzero(region[:, local_x])
            if yy.size:
                profile[x1 + local_x] = y1 + float(yy[0])

        segment = profile[x1:x2]
        valid = np.flatnonzero(np.isfinite(segment))
        if valid.size < max(8, round(segment.size * 0.08)):
            raise ValueError("框选区域内识别到的建筑太少，请重新框选城市天际线")
        missing = np.flatnonzero(~np.isfinite(segment))
        if missing.size:
            segment[missing] = np.interp(missing, valid, segment[valid])

        kernel = min(11, segment.size if segment.size % 2 else segment.size - 1)
        if kernel >= 3:
            pad = kernel // 2
            padded = np.pad(segment, (pad, pad), mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, kernel)
            segment[:] = np.median(windows, axis=1)
        profile[:x1] = segment[0]
        profile[x2:] = segment[-1]
        return profile

    def _key_depth_profile(
        self,
        skyline: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, y2 = roi
        source = skyline[x1:x2].astype(np.float32)
        low, high = np.percentile(source, [3.0, 97.0])
        span = max(8.0, float(high - low))
        max_depth = min(
            self.options.height * 0.105,
            (y2 - y1) * 0.46,
        )
        depth = np.clip((source - low) / span, 0.0, 1.0) * max_depth

        # A mechanical leading tip begins exactly on the shared pin alignment
        # line, then eases into the image-derived skyline profile.
        tip_width = int(np.clip(round((x2 - x1) * 0.035), 12, 48))
        tip_target = float(depth[min(tip_width, depth.size - 1)])
        depth[:tip_width] = np.linspace(0.0, tip_target, tip_width)
        return np.ascontiguousarray(depth, dtype=np.float32)

    @staticmethod
    def _handle_mask(
        shape: tuple[int, int],
        x2: int,
        rest_y: int,
        upper_y: int,
        max_depth: float,
        style: str,
    ) -> np.ndarray:
        height, width = shape
        margin = max(10, round(width * 0.018))
        overlap = max(12, round(width * 0.012))
        head_start = max(0, x2 - overlap)
        available = width - margin - head_start
        preferred = max(150, round(width * 0.15))
        head_width = int(np.clip(preferred, 110, max(110, available)))
        head_right = min(width - margin, head_start + head_width)
        head_width = max(1, head_right - head_start)

        lower_y = rest_y + round(max_depth)
        center_y = round((upper_y + lower_y) * 0.5)
        half_h = max(
            38,
            round((lower_y - upper_y) * 0.58),
        )
        head_top = max(5, center_y - half_h)
        head_bottom = min(height - 5, center_y + half_h)
        mask = np.zeros(shape, dtype=np.uint8)

        if style == "round":
            neck_end = head_start + round(head_width * 0.38)
            cv2.rectangle(
                mask,
                (x2 - overlap, upper_y),
                (neck_end, lower_y),
                255,
                thickness=-1,
            )
            radius_y = max(20, (head_bottom - head_top) // 2)
            radius_x = max(24, round(head_width * 0.38))
            center_x = head_right - radius_x
            cv2.ellipse(
                mask,
                (center_x, center_y),
                (radius_x, radius_y),
                0,
                0,
                360,
                255,
                thickness=-1,
            )
            hole_radius = max(12, round(min(radius_x, radius_y) * 0.42))
            cv2.circle(mask, (center_x, center_y), hole_radius, 0, thickness=-1)
        elif style == "rounded":
            corner = max(16, round((head_bottom - head_top) * 0.18))
            polygon = np.array(
                [
                    [x2 - overlap, upper_y],
                    [head_start + corner, head_top],
                    [head_right - corner, head_top],
                    [head_right, head_top + corner],
                    [head_right, head_bottom - corner],
                    [head_right - corner, head_bottom],
                    [head_start + corner, head_bottom],
                    [x2 - overlap, lower_y],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [polygon], 255)
            hole_w = max(24, round(head_width * 0.25))
            hole_h = max(22, round((head_bottom - head_top) * 0.30))
            hole_x1 = head_start + round(head_width * 0.48)
            hole_y1 = center_y - hole_h // 2
            cv2.rectangle(
                mask,
                (hole_x1, hole_y1),
                (min(head_right - 8, hole_x1 + hole_w), hole_y1 + hole_h),
                0,
                thickness=-1,
            )
        else:
            shoulder = max(18, round(head_width * 0.12))
            polygon = np.array(
                [
                    [x2 - overlap, upper_y],
                    [head_start + shoulder, head_top + round((head_bottom - head_top) * 0.08)],
                    [head_start + round(head_width * 0.36), head_top],
                    [head_right - shoulder, head_top],
                    [head_right, center_y],
                    [head_right - shoulder, head_bottom],
                    [head_start + round(head_width * 0.32), head_bottom],
                    [x2 - overlap, lower_y],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [polygon], 255)
            hole_radius = max(
                13,
                round(min(head_width, head_bottom - head_top) * 0.17),
            )
            hole_x = head_start + round(head_width * 0.62)
            cv2.circle(mask, (hole_x, center_y), hole_radius, 0, thickness=-1)
        return mask

    def _make_key(
        self,
        original: np.ndarray,
        skyline: np.ndarray,
        depth: np.ndarray,
        roi: tuple[int, int, int, int],
        rest_y: int,
    ) -> tuple[PatchAsset, np.ndarray]:
        height, width = original.shape[:2]
        x1, _, x2, _ = roi
        body_height = max(22, round(height * 0.043))
        upper_y = max(4, rest_y - body_height)
        profile_y = rest_y + depth

        shaft_mask = np.zeros((height, width), dtype=np.uint8)
        lower = np.column_stack(
            (
                np.arange(x1, x2, dtype=np.int32),
                np.round(profile_y).astype(np.int32),
            )
        )
        tip_width = int(np.clip(round((x2 - x1) * 0.035), 12, 48))
        upper = np.array(
            [
                [x2 - 1, upper_y],
                [min(x2 - 1, x1 + tip_width), upper_y],
                [x1, rest_y],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(shaft_mask, [np.vstack((lower, upper))], 255)

        handle_mask = self._handle_mask(
            (height, width),
            x2,
            rest_y,
            upper_y,
            float(depth.max(initial=0.0)),
            self.options.handle_style,
        )
        key_alpha = np.maximum(shaft_mask, handle_mask)
        key_alpha = cv2.GaussianBlur(key_alpha, (0, 0), sigmaX=0.45)

        key_rgb = original.copy()
        for local_x, global_x in enumerate(range(x1, x2)):
            top = upper_y
            bottom = int(round(profile_y[local_x]))
            if bottom < top:
                continue
            source_bottom = int(np.clip(round(skyline[global_x]) - 2, 0, height - 1))
            wanted = bottom - top + 1
            source_top = max(0, source_bottom - wanted + 1)
            column = original[source_top : source_bottom + 1, global_x : global_x + 1]
            if column.size == 0:
                continue
            if column.shape[0] != wanted:
                column = cv2.resize(column, (1, wanted), interpolation=cv2.INTER_LINEAR)
            key_rgb[top : bottom + 1, global_x] = column[:, 0]

        full = np.dstack((key_rgb, key_alpha.astype(np.uint8)))
        image, (bx, by) = _crop_rgba(full)
        return PatchAsset(image=image, x=bx, y=by), profile_y.astype(np.float32)

    def _make_rail(
        self,
        original: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> PatchAsset:
        height, _ = original.shape[:2]
        x1, y1, x2, _ = roi
        rail_h = max(4, round(height * 0.007))
        rail_y = max(5, y1 - round(height * 0.065))
        sample_y = max(0, y1 - round(height * 0.105))
        sample = original[sample_y : sample_y + rail_h, x1:x2]
        if sample.shape[0] != rail_h:
            sample = cv2.resize(sample, (x2 - x1, rail_h), interpolation=cv2.INTER_LINEAR)
        image = np.dstack(
            (sample, np.full(sample.shape[:2], 255, dtype=np.uint8))
        )
        return PatchAsset(image=image, x=x1, y=rail_y)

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
            image = np.dstack((rgb_patch, alpha_patch.astype(np.uint8)))
            pins.append(
                PinAsset(
                    image=np.ascontiguousarray(image),
                    x=px1,
                    source_top=top,
                    center_x=(px1 + px2) // 2,
                    contact_x=px2 - 1,
                )
            )
        if len(pins) < 3:
            raise ValueError("框选区域内识别到的建筑太少，请重新框选城市天际线")
        return pins

    def _prepare_scene(self) -> PreparedScene:
        original, keep_alpha, roi = self._fit_to_output()
        skyline = self._skyline_profile(keep_alpha, roi)
        x1, y1, x2, y2 = roi
        pin_rest_y = y1
        depth = self._key_depth_profile(skyline, roi)
        key, key_profile_y = self._make_key(
            original, skyline, depth, roi, pin_rest_y
        )
        rail = self._make_rail(original, roi)
        pins = self._make_pins(original, keep_alpha, roi)
        entry_dx = self.options.width - key.x + round(self.options.width * 0.025)
        element_bbox = (
            min(key.x, rail.x, x1),
            min(key.y, rail.y, pin_rest_y),
            max(key.x + key.image.shape[1], rail.x + rail.image.shape[1], x2),
            max(
                key.y + key.image.shape[0],
                rail.y + rail.image.shape[0],
                pin_rest_y + max(pin.image.shape[0] for pin in pins),
            ),
        )
        return PreparedScene(
            original=original,
            keep_alpha=keep_alpha,
            roi=roi,
            key=key,
            rail=rail,
            pins=pins,
            skyline=skyline,
            key_profile_y=key_profile_y,
            pin_rest_y=pin_rest_y,
            key_entry_dx=entry_dx,
            element_bbox=element_bbox,
        )

    def _entry_times(self) -> tuple[float, float, float]:
        duration = max(3.0, float(self.options.duration))
        return duration * 0.04, duration * 0.70, duration * 0.84

    def _key_dx_at_time(self, time_seconds: float) -> int:
        entry_start, entry_end, _ = self._entry_times()
        if time_seconds <= entry_start:
            return self.scene.key_entry_dx
        if time_seconds >= entry_end:
            return 0
        progress = _smootherstep(
            (time_seconds - entry_start) / max(0.001, entry_end - entry_start)
        )
        return round(self.scene.key_entry_dx * (1.0 - progress))

    def _profile_surface(self, local_x: float) -> tuple[float, float]:
        profile = self.scene.key_profile_y
        if local_x <= 0.0:
            return float(profile[0]), 0.0
        if local_x >= profile.size - 1:
            return float(profile[-1]), 0.0
        left = int(np.floor(local_x))
        fraction = local_x - left
        value = profile[left] * (1.0 - fraction) + profile[left + 1] * fraction
        slope = float(profile[left + 1] - profile[left])
        return float(value), slope

    def _simulate_pin_physics(self) -> tuple[np.ndarray, list[int]]:
        scene = self.scene
        fps = max(1, int(self.options.fps))
        frame_count = max(2, round(max(3.0, self.options.duration) * fps))
        pin_count = len(scene.pins)
        positions = np.full(
            (frame_count, pin_count), scene.pin_rest_y, dtype=np.float32
        )
        y = np.full(pin_count, float(scene.pin_rest_y), dtype=np.float64)
        velocity_y = np.zeros(pin_count, dtype=np.float64)
        trigger_frames = [-1] * pin_count
        dt = 1.0 / fps
        previous_left = scene.key.x + self._key_dx_at_time(0.0)

        for frame_index in range(frame_count):
            time_seconds = frame_index * dt
            current_left = scene.key.x + self._key_dx_at_time(time_seconds)
            key_velocity_x = (current_left - previous_left) / dt
            sub_dt = dt / self.PHYSICS_SUBSTEPS

            for substep in range(self.PHYSICS_SUBSTEPS):
                blend = (substep + 1) / self.PHYSICS_SUBSTEPS
                key_left = previous_left * (1.0 - blend) + current_left * blend
                acceleration = (
                    -self.SPRING_K * (y - scene.pin_rest_y)
                    - self.DAMPING_C * velocity_y
                    + self.GRAVITY
                )
                velocity_y += acceleration * sub_dt
                y += velocity_y * sub_dt

                for pin_index, pin in enumerate(scene.pins):
                    local_x = pin.contact_x - key_left
                    if 0.0 <= local_x <= scene.key_profile_y.size - 1:
                        if trigger_frames[pin_index] < 0:
                            trigger_frames[pin_index] = frame_index
                        surface_y, slope = self._profile_surface(local_x)
                        surface_velocity_y = slope * (-key_velocity_x)
                        if y[pin_index] < surface_y:
                            relative_velocity = (
                                velocity_y[pin_index] - surface_velocity_y
                            )
                            y[pin_index] = surface_y
                            if relative_velocity < 0.0:
                                velocity_y[pin_index] = (
                                    surface_velocity_y
                                    - self.RESTITUTION * relative_velocity
                                )
                            else:
                                velocity_y[pin_index] = max(
                                    velocity_y[pin_index], surface_velocity_y
                                )
                    elif y[pin_index] < scene.pin_rest_y:
                        y[pin_index] = scene.pin_rest_y
                        velocity_y[pin_index] = max(0.0, velocity_y[pin_index])

            positions[frame_index] = y
            previous_left = current_left
        return positions, trigger_frames

    def _pin_y_at_time(self, pin_index: int, time_seconds: float) -> int:
        frame = int(
            np.clip(
                round(time_seconds * self.options.fps),
                0,
                self.pin_positions.shape[0] - 1,
            )
        )
        return int(round(float(self.pin_positions[frame, pin_index])))

    def _draw_pins(
        self,
        frame: np.ndarray,
        time_seconds: float,
        aligned: bool = False,
    ) -> None:
        for pin_index, pin in enumerate(self.scene.pins):
            y = (
                self.scene.pin_rest_y
                if aligned
                else self._pin_y_at_time(pin_index, time_seconds)
            )
            _alpha_over(frame, pin.image, pin.x, y)

    def _draw_mechanism(
        self,
        frame: np.ndarray,
        time_seconds: float,
        key_dx: int,
        aligned: bool = False,
    ) -> None:
        scene = self.scene
        _alpha_over(frame, scene.rail.image, scene.rail.x, scene.rail.y)
        self._draw_pins(frame, time_seconds, aligned=aligned)
        _alpha_over(
            frame,
            scene.key.image,
            scene.key.x + key_dx,
            scene.key.y,
        )

    def _reveal_mask(self, progress: float) -> np.ndarray:
        scene = self.scene
        height, width = scene.original.shape[:2]
        p = _smootherstep(progress)
        x1, y1, x2, y2 = scene.element_bbox
        start = (
            max(0, x1),
            max(0, y1),
            min(width, x2),
            min(height, y2),
        )
        current = (
            round(start[0] * (1.0 - p)),
            round(start[1] * (1.0 - p)),
            round(start[2] * (1.0 - p) + width * p),
            round(start[3] * (1.0 - p) + height * p),
        )
        mask = np.zeros((height, width), dtype=np.float32)
        cv2.rectangle(
            mask,
            (current[0], current[1]),
            (current[2], current[3]),
            1.0,
            thickness=-1,
        )
        sigma = max(0.8, height * (0.012 * (1.0 - p) + 0.0015))
        return np.clip(
            cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma),
            0.0,
            1.0,
        )

    def render_lock_preview(self) -> np.ndarray:
        """Show how the selected cutout becomes aligned lock pins."""
        scene = self.scene
        frame = np.zeros_like(scene.original)
        _alpha_over(frame, scene.rail.image, scene.rail.x, scene.rail.y)
        self._draw_pins(frame, 0.0, aligned=True)
        _, _, x2, _ = scene.roi
        front_x = min(
            self.options.width - 2,
            x2 + round(self.options.width * 0.035),
        )
        preview_dx = front_x - scene.key.x
        _alpha_over(
            frame,
            scene.key.image,
            scene.key.x + preview_dx,
            scene.key.y,
        )
        cv2.line(
            frame,
            (scene.roi[0], scene.pin_rest_y),
            (front_x, scene.pin_rest_y),
            (56, 189, 248),
            max(1, round(self.options.height / 360)),
            cv2.LINE_AA,
        )
        return frame

    def render_frame(self, time_seconds: float) -> np.ndarray:
        scene = self.scene
        entry_start, entry_end, reveal_end = self._entry_times()
        frame = np.zeros_like(scene.original)

        if time_seconds < entry_start:
            self._draw_mechanism(
                frame,
                time_seconds,
                scene.key_entry_dx,
            )
            return frame

        if time_seconds < entry_end:
            self._draw_mechanism(
                frame,
                time_seconds,
                self._key_dx_at_time(time_seconds),
            )
            return frame

        if time_seconds < reveal_end:
            progress = (time_seconds - entry_end) / max(
                0.001, reveal_end - entry_end
            )
            reveal = self._reveal_mask(progress)
            frame[:] = np.round(
                scene.original.astype(np.float32) * reveal[..., None]
            ).astype(np.uint8)
            return frame

        frame[:] = scene.original
        return frame

    def storyboard(self, times: list[float] | None = None) -> list[np.ndarray]:
        if times is None:
            duration = self.options.duration
            times = [
                0.0,
                duration * 0.12,
                duration * 0.28,
                duration * 0.46,
                duration * 0.62,
                duration * 0.70,
                duration * 0.78,
                duration * 0.92,
            ]
        return [self.render_frame(float(timestamp)) for timestamp in times]

    def write_video(
        self,
        output_path: str | Path,
        progress: ProgressCallback | None = None,
    ) -> Path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        total_frames = max(1, round(self.options.duration * self.options.fps))
        temp_fd, temp_name = tempfile.mkstemp(
            prefix="key_transition_video_", suffix=".mp4"
        )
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
