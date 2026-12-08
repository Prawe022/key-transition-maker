from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np


ProgressCallback = Callable[[int], None]

KEY_TEMPLATES = (
    ("photo_1", "圆环长柄", "key_01.png"),
    ("photo_2", "六角宽柄", "key_02.png"),
    ("photo_3", "花形钥匙柄", "key_03.png"),
    ("photo_4", "圆角方柄", "key_04.png"),
)


def _resource_path(relative: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / relative


def _read_gray(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"无法读取钥匙模板：{path.name}")
    return image


def _vertical_span(binary: np.ndarray) -> float:
    spans: list[int] = []
    for column in range(binary.shape[1]):
        yy = np.flatnonzero(binary[:, column])
        if yy.size >= 2:
            spans.append(int(yy[-1] - yy[0]))
    return float(np.percentile(spans, 90)) if spans else 0.0


@lru_cache(maxsize=8)
def _template_images(style: str) -> tuple[np.ndarray, np.ndarray]:
    mapping = {key: filename for key, _, filename in KEY_TEMPLATES}
    filename = mapping.get(style, KEY_TEMPLATES[0][2])
    gray = _read_gray(_resource_path(f"assets/key_shapes/{filename}"))
    dark = gray < 110
    yy, xx = np.where(dark)
    if xx.size == 0:
        raise RuntimeError(f"钥匙模板没有可识别轮廓：{filename}")
    margin = 6
    x1, x2 = max(0, int(xx.min()) - margin), min(gray.shape[1], int(xx.max()) + margin + 1)
    y1, y2 = max(0, int(yy.min()) - margin), min(gray.shape[0], int(yy.max()) + margin + 1)
    oriented = gray[y1:y2, x1:x2]
    oriented_dark = oriented < 110
    third = max(1, oriented.shape[1] // 3)
    if _vertical_span(oriented_dark[:, :third]) > _vertical_span(
        oriented_dark[:, -third:]
    ):
        oriented = cv2.flip(oriented, 1)
        oriented_dark = cv2.flip(oriented_dark.astype(np.uint8), 1).astype(bool)

    # The supplied pictures show full keys. The animation already derives the
    # shaft and teeth from the skyline, so only the large handle end is used.
    crop_x = round(oriented.shape[1] * 0.50)
    handle_gray = oriented[:, crop_x:]
    handle_dark = handle_gray < 110
    hy, hx = np.where(handle_dark)
    if hx.size == 0:
        raise RuntimeError(f"钥匙柄模板为空：{filename}")
    handle_gray = handle_gray[
        max(0, int(hy.min()) - 4) : min(handle_gray.shape[0], int(hy.max()) + 5),
        max(0, int(hx.min()) - 2) : min(handle_gray.shape[1], int(hx.max()) + 3),
    ]
    barrier = (handle_gray < 145).astype(np.uint8)
    barrier = cv2.dilate(
        barrier,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    # Close the open neck at the crop boundary, then retain the largest white
    # region enclosed by the supplied outline. Smaller enclosed regions remain
    # transparent and therefore become the handle holes.
    near_left = barrier[:, : max(3, round(barrier.shape[1] * 0.06))]
    by, _ = np.where(near_left > 0)
    if by.size >= 2:
        cv2.line(
            barrier,
            (0, int(by.min())),
            (0, int(by.max())),
            1,
            thickness=3,
        )
    barrier = cv2.morphologyEx(
        barrier,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=2,
    )
    contours, _ = cv2.findContours(
        barrier, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise RuntimeError(f"钥匙柄轮廓未闭合：{filename}")
    contour_areas = np.array([cv2.contourArea(contour) for contour in contours])
    outer_index = int(np.argmax(contour_areas))
    outer = contours[outer_index]
    outer_area = max(1.0, float(contour_areas[outer_index]))
    mask = np.zeros_like(barrier, dtype=np.uint8)
    cv2.fillPoly(mask, [outer], 255)

    # Preserve circular and decorative holes drawn inside the supplied handle.
    for index, contour in enumerate(contours):
        area = float(contour_areas[index])
        if index == outer_index or area < outer_area * 0.008 or area > outer_area * 0.60:
            continue
        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-6:
            continue
        center = (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )
        if cv2.pointPolygonTest(outer, center, False) > 0:
            cv2.fillPoly(mask, [contour], 0)
    my, mx = np.where(mask > 0)
    mask = np.ascontiguousarray(
        mask[int(my.min()) : int(my.max()) + 1, int(mx.min()) : int(mx.max()) + 1]
    )
    if style == "photo_3":
        cv2.ellipse(
            mask,
            (mask.shape[1] // 2, mask.shape[0] // 2),
            (
                max(5, round(mask.shape[1] * 0.23)),
                max(5, round(mask.shape[0] * 0.21)),
            ),
            0,
            0,
            360,
            0,
            thickness=-1,
        )
    return np.ascontiguousarray(oriented), mask


def key_shape_thumbnail(
    style: str,
    width: int = 286,
    height: int = 82,
) -> np.ndarray:
    """Return a compact browser thumbnail based on the supplied outline photo."""
    _, mask = _template_images(style)
    scale = min((width - 24) / mask.shape[1], (height - 16) / mask.shape[0])
    resized = cv2.resize(
        mask,
        (
            max(1, round(mask.shape[1] * scale)),
            max(1, round(mask.shape[0] * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )
    canvas = np.full((height, width, 3), (241, 245, 249), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]][resized > 96] = (
        30,
        41,
        59,
    )
    return canvas


@dataclass(frozen=True)
class VideoOptions:
    strip_count: int = 12
    duration: float = 9.0
    fps: int = 30
    width: int = 1920
    height: int = 1080
    handle_style: str = "photo_1"
    key_width_scale: float = 1.0
    handle_size_scale: float = 1.0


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
    contact_offset_y: float


@dataclass
class PreparedScene:
    original: np.ndarray
    keep_alpha: np.ndarray
    roi: tuple[int, int, int, int]
    lock_width_ratio: float
    key: PatchAsset
    rail: PatchAsset
    pins: list[PinAsset]
    skyline: np.ndarray
    key_profile_y: np.ndarray
    key_upper_profile_y: np.ndarray
    key_top_margin: int
    rail_clearance: int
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
    # Geometry is driven by the user's requested normalized lock length:
    #
    #     selected lock width / original photo width
    #
    # This keeps low- and high-resolution photos equivalent while making a
    # long selected lock use a larger handle and thicker shaft than a short
    # selected lock.
    HANDLE_WIDTH_PER_LOCK_RATIO = 0.55
    HANDLE_MIN_WIDTH_RATIO = 0.10
    HANDLE_MAX_WIDTH_RATIO = 0.40
    HANDLE_MAX_HEIGHT_RATIO = 0.72
    KEY_MARGIN_PER_LOCK_RATIO = 0.18
    KEY_MARGIN_MIN_RATIO = 0.035
    KEY_MARGIN_MAX_RATIO = 0.12
    KEY_TIP_LENGTH_RATIO = 0.020
    KEY_TIP_UPPER_DROP_RATIO = 0.28
    KEY_TIP_LOWER_DROP_RATIO = 0.62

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
        selected_x1, _, selected_x2, _ = building_selection
        self.lock_width_ratio = float(
            np.clip(
                abs(selected_x2 - selected_x1) / max(1, self.rgb.shape[1]),
                0.01,
                1.0,
            )
        )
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
        # Preserve the actual cutout edge pixel by pixel. Columns without a
        # building use only linear bridging between the nearest real edge
        # samples; extending them to the ROI bottom would make the key blade
        # unnecessarily thick.
        missing = np.flatnonzero(~np.isfinite(segment))
        if missing.size:
            segment[missing] = np.interp(missing, valid, segment[valid])
        profile[:x1] = segment[0]
        profile[x2:] = segment[-1]
        return profile

    def _key_depth_profile(
        self,
        skyline: np.ndarray,
        roi: tuple[int, int, int, int],
    ) -> np.ndarray:
        x1, y1, x2, _ = roi
        depth = np.maximum(
            0.0,
            skyline[x1:x2].astype(np.float32) - float(y1),
        )
        return np.ascontiguousarray(depth, dtype=np.float32)

    @classmethod
    def _handle_scale(cls, width: int, lock_length: int | None) -> float:
        """Return the selected lock width divided by the complete photo width."""
        if lock_length is None:
            return 0.5
        return float(np.clip(lock_length / max(1, width), 0.01, 1.0))

    @classmethod
    def _handle_width_ratio(
        cls,
        lock_width_ratio: float,
        handle_size_scale: float = 1.0,
    ) -> float:
        handle_size_scale = float(np.clip(handle_size_scale, 0.5, 2.0))
        return float(
            np.clip(
                lock_width_ratio
                * cls.HANDLE_WIDTH_PER_LOCK_RATIO
                * handle_size_scale,
                cls.HANDLE_MIN_WIDTH_RATIO * 0.5,
                cls.HANDLE_MAX_WIDTH_RATIO * 1.5,
            )
        )

    @classmethod
    def _key_margin_ratio(
        cls,
        lock_width_ratio: float,
        key_width_scale: float = 1.0,
    ) -> float:
        key_width_scale = float(np.clip(key_width_scale, 0.5, 2.0))
        automatic_ratio = float(
            np.clip(
                lock_width_ratio * cls.KEY_MARGIN_PER_LOCK_RATIO,
                cls.KEY_MARGIN_MIN_RATIO,
                cls.KEY_MARGIN_MAX_RATIO,
            )
        )
        return float(
            np.clip(
                automatic_ratio * key_width_scale,
                cls.KEY_MARGIN_MIN_RATIO * 0.5,
                cls.KEY_MARGIN_MAX_RATIO * 2.0,
            )
        )

    def _handle_mask(
        self,
        shape: tuple[int, int],
        x2: int,
        join_upper_y: int,
        join_lower_y: int,
        style: str,
        lock_length: int | None = None,
        lock_width_ratio: float | None = None,
        handle_size_scale: float | None = None,
    ) -> np.ndarray:
        height, width = shape
        margin = max(4, round(width * 0.018))
        overlap = max(4, round(width * 0.012))
        if lock_width_ratio is None:
            if lock_length is None:
                lock_width_ratio = self.lock_width_ratio
            else:
                lock_width_ratio = self._handle_scale(width, lock_length)
        lock_width_ratio = float(np.clip(lock_width_ratio, 0.01, 1.0))
        if handle_size_scale is None:
            handle_size_scale = self.options.handle_size_scale
        handle_size_scale = float(np.clip(handle_size_scale, 0.5, 2.0))
        head_width = max(
            24,
            round(
                width
                * self._handle_width_ratio(
                    lock_width_ratio,
                    handle_size_scale,
                )
            ),
        )
        join_upper_y = int(np.clip(join_upper_y, 4, height - 12))
        join_lower_y = int(
            np.clip(join_lower_y, join_upper_y + 8, height - 4)
        )
        center_y = round((join_upper_y + join_lower_y) * 0.5)
        _, template = _template_images(style)
        scale = head_width / max(1, template.shape[1])
        max_height_ratio = min(
            0.92,
            self.HANDLE_MAX_HEIGHT_RATIO * max(1.0, handle_size_scale),
        )
        if template.shape[0] * scale > height * max_height_ratio:
            scale = (height * max_height_ratio) / max(
                1,
                template.shape[0],
            )
        resized = cv2.resize(
            template,
            (
                max(1, round(template.shape[1] * scale)),
                max(1, round(template.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )

        # The supplied key photos contain a short piece of their original
        # shaft.  Reusing that piece caused a square step where the generated
        # skyline shaft met the handle.  Find the point where the actual broad
        # handle begins, discard the old shaft, then build our own smooth neck.
        opaque = resized > 96
        spans = np.zeros(resized.shape[1], dtype=np.float32)
        for column in range(resized.shape[1]):
            rows = np.flatnonzero(opaque[:, column])
            if rows.size >= 2:
                spans[column] = float(rows[-1] - rows[0] + 1)
        valid_spans = spans[spans > 0]
        broad_span = (
            float(np.percentile(valid_spans, 90))
            if valid_spans.size
            else float(resized.shape[0])
        )
        broad_columns = np.flatnonzero(spans >= broad_span * 0.55)
        natural_head_column = (
            int(broad_columns[0])
            if broad_columns.size
            else round(resized.shape[1] * 0.16)
        )
        head_column = int(
            np.clip(
                natural_head_column,
                round(resized.shape[1] * 0.05),
                max(1, round(resized.shape[1] * 0.40)),
            )
        )

        transition_length = max(
            overlap * 2,
            round(resized.shape[1] * 0.20),
        )
        desired_head_x = x2 + transition_length
        paste_x = desired_head_x - head_column
        paste_x = min(paste_x, width - margin - resized.shape[1])
        paste_x = max(0, paste_x)
        paste_y = int(
            np.clip(
                center_y - resized.shape[0] // 2,
                3,
                max(3, height - resized.shape[0] - 3),
            )
        )
        mask = np.zeros(shape, dtype=np.uint8)
        head_only = resized.copy()
        head_only[:, :head_column] = 0
        target = mask[
            paste_y : paste_y + resized.shape[0],
            paste_x : paste_x + resized.shape[1],
        ]
        np.maximum(target, head_only, out=target)

        band_x1 = min(resized.shape[1] - 1, head_column)
        band_x2 = min(
            resized.shape[1],
            max(
                band_x1 + 2,
                head_column + round(resized.shape[1] * 0.04),
            ),
        )
        left_band = head_only[:, band_x1:band_x2]
        left_rows = np.flatnonzero(np.any(left_band > 96, axis=1))
        if left_rows.size:
            neck_top = paste_y + int(np.percentile(left_rows, 10))
            neck_bottom = paste_y + int(np.percentile(left_rows, 90))
        else:
            neck_top, neck_bottom = join_upper_y, join_lower_y
        actual_head_x = paste_x + head_column
        shaft_x = max(
            0,
            min(x2 - overlap, actual_head_x - transition_length),
        )
        blend_x = int(
            np.clip(
                actual_head_x + 2,
                shaft_x + 2,
                width - 1,
            )
        )
        connector_x = np.arange(shaft_x, blend_x + 1, dtype=np.int32)
        progress = (
            (connector_x.astype(np.float32) - float(shaft_x))
            / max(1.0, float(blend_x - shaft_x))
        )
        smooth = progress * progress * (3.0 - 2.0 * progress)
        connector_top = np.round(
            join_upper_y * (1.0 - smooth) + neck_top * smooth
        ).astype(np.int32)
        connector_bottom = np.round(
            join_lower_y * (1.0 - smooth) + neck_bottom * smooth
        ).astype(np.int32)
        connector = np.vstack(
            (
                np.column_stack((connector_x, connector_top)),
                np.column_stack((connector_x[::-1], connector_bottom[::-1])),
            )
        )
        cv2.fillPoly(mask, [connector], 255, lineType=cv2.LINE_AA)
        # Keep the middle of the neck solid even when a large handle has to
        # overlap the selected ROI to stay inside the photo.  The band remains
        # inside the smooth outer envelope and therefore cannot reintroduce a
        # square top/bottom step.
        shaft_center_y = round((join_upper_y + join_lower_y) * 0.5)
        neck_center_y = round((neck_top + neck_bottom) * 0.5)
        solid_end_x = min(width - 1, max(blend_x, x2 + overlap))
        solid_thickness = max(
            4,
            round(
                min(
                    join_lower_y - join_upper_y,
                    max(4, neck_bottom - neck_top),
                )
                * 0.52
            ),
        )
        cv2.line(
            mask,
            (shaft_x, shaft_center_y),
            (solid_end_x, neck_center_y),
            255,
            solid_thickness,
            cv2.LINE_AA,
        )
        # The solid neck may overlap the head when the selection reaches far
        # to the right. Restore the template's interior holes once we are well
        # inside the broad head, while leaving the synthesized neck untouched.
        restore_from = min(
            resized.shape[1],
            head_column + round(resized.shape[1] * 0.18),
        )
        if restore_from < resized.shape[1]:
            mask_region = mask[
                paste_y : paste_y + resized.shape[0],
                paste_x + restore_from : paste_x + resized.shape[1],
            ]
            template_region = head_only[:, restore_from:]
            mask_region[template_region < 96] = 0
        return mask

    def _make_key(
        self,
        original: np.ndarray,
        depth: np.ndarray,
        roi: tuple[int, int, int, int],
        rest_y: int,
    ) -> tuple[PatchAsset, np.ndarray, np.ndarray, int]:
        height, width = original.shape[:2]
        x1, _, x2, _ = roi
        # Both shaft thickness and handle size use the same normalized lock
        # length, so two photos with different pixel resolutions but the same
        # framing produce the same geometry.
        key_top_margin = max(
            1,
            round(
                height
                * self._key_margin_ratio(
                    self.lock_width_ratio,
                    self.options.key_width_scale,
                )
            ),
        )
        profile_y = rest_y + depth
        upper_y = max(4, rest_y - key_top_margin)
        upper_profile_y = np.full(
            profile_y.shape,
            float(upper_y),
            dtype=np.float32,
        )

        shaft_mask = np.zeros((height, width), dtype=np.uint8)
        first_profile_y = int(round(float(profile_y[0])))
        first_blade_height = max(8, first_profile_y - upper_y)
        tip_length = max(4, round(width * self.KEY_TIP_LENGTH_RATIO))
        tip_x = max(0, x1 - tip_length)
        tip_upper_y = int(
            np.clip(
                upper_y
                + round(first_blade_height * self.KEY_TIP_UPPER_DROP_RATIO),
                upper_y + 2,
                max(upper_y + 2, first_profile_y - 3),
            )
        )
        tip_lower_y = int(
            np.clip(
                upper_y
                + round(first_blade_height * self.KEY_TIP_LOWER_DROP_RATIO),
                tip_upper_y + 2,
                max(tip_upper_y + 2, first_profile_y - 1),
            )
        )
        lower = np.column_stack(
            (
                np.arange(x1, x2, dtype=np.int32),
                np.round(profile_y).astype(np.int32),
            )
        )
        upper = np.column_stack(
            (
                np.arange(x2 - 1, x1 - 1, -1, dtype=np.int32),
                np.round(upper_profile_y[::-1]).astype(np.int32),
            )
        )
        # Add the characteristic key nose in front of the skyline-derived
        # shaft: a proportional upper bevel, a short vertical face, and a
        # lower bevel that joins the first complementary tooth.  The nose
        # extends to the left of the lock ROI, while the physical tooth
        # profile still begins at x1 and therefore stays exactly aligned with
        # the original building edge at the end of the insertion.
        tip = np.array(
            [
                [tip_x, tip_upper_y],
                [tip_x, tip_lower_y],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(shaft_mask, [np.vstack((lower, upper, tip))], 255)

        handle_mask = self._handle_mask(
            (height, width),
            x2,
            round(float(upper_profile_y[-1])),
            round(float(profile_y[-1])),
            self.options.handle_style,
            lock_width_ratio=self.lock_width_ratio,
            handle_size_scale=self.options.handle_size_scale,
        )
        key_alpha = np.maximum(shaft_mask, handle_mask)
        key_alpha = cv2.GaussianBlur(key_alpha, (0, 0), sigmaX=0.45)

        # Keep the exact pixels from their final coordinates. The whole key
        # patch moves during insertion, then dx == 0 places every pixel back at
        # its original image location for a jump-free reveal.
        key_rgb = original.copy()

        full = np.dstack((key_rgb, key_alpha.astype(np.uint8)))
        image, (bx, by) = _crop_rgba(full)
        return (
            PatchAsset(image=image, x=bx, y=by),
            profile_y.astype(np.float32),
            upper_profile_y.astype(np.float32),
            key_top_margin,
        )

    def _make_rail(
        self,
        original: np.ndarray,
        roi: tuple[int, int, int, int],
        upper_y: int,
    ) -> PatchAsset:
        height, _ = original.shape[:2]
        x1, _, x2, _ = roi
        rail_h = max(4, round(height * 0.007))
        rail_y = max(3, upper_y - rail_h)
        sample = original[rail_y : rail_y + rail_h, x1:x2]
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
        skyline: np.ndarray,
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
            valid_columns = np.flatnonzero(
                np.any(region_alpha > 96, axis=0)
            )
            if valid_columns.size == 0:
                continue
            top = y1 + int(yy[0])
            contact_x = px1 + int(valid_columns[-1])
            rgb_patch = original[top:y2, px1:px2]
            alpha_patch = keep_alpha[top:y2, px1:px2]
            image = np.dstack((rgb_patch, alpha_patch.astype(np.uint8)))
            pins.append(
                PinAsset(
                    image=np.ascontiguousarray(image),
                    x=px1,
                    source_top=top,
                    center_x=(px1 + px2) // 2,
                    contact_x=contact_x,
                    contact_offset_y=float(skyline[contact_x] - top),
                )
            )
        if len(pins) < 3:
            raise ValueError("框选区域内识别到的建筑太少，请重新框选城市天际线")
        return pins

    def _prepare_scene(self) -> PreparedScene:
        original, keep_alpha, roi = self._fit_to_output()
        skyline = self._skyline_profile(keep_alpha, roi)
        x1, y1, x2, y2 = roi
        # Align the loose pins to the actual highest retained building pixel,
        # rather than the user's selection-box edge. This creates a stable,
        # intentional clearance above the pins even if the box contains sky.
        pin_rest_y = int(round(float(np.min(skyline[x1:x2]))))
        pins = self._make_pins(original, keep_alpha, roi, skyline)
        # The profile stays on the original skyline, while its upper edge
        # follows at a fixed distance. This preserves the exact complementary
        # teeth without filling the whole skyline amplitude as a thick blade.
        depth = np.maximum(
            0.0,
            skyline[x1:x2].astype(np.float32) - float(pin_rest_y),
        )
        (
            key,
            key_profile_y,
            key_upper_profile_y,
            key_top_margin,
        ) = self._make_key(
            original,
            depth,
            roi,
            pin_rest_y,
        )
        # The fixed rail and the straight key top share the exact same level.
        # This removes the accidental black gap between them.
        rail_clearance = key_top_margin
        rail_bottom_y = round(float(key_upper_profile_y[0]))
        rail = self._make_rail(original, roi, rail_bottom_y)
        entry_dx = self.options.width - key.x + round(self.options.width * 0.025)
        element_bbox = (
            min(key.x, rail.x, x1),
            min(key.y, rail.y, pin_rest_y),
            max(key.x + key.image.shape[1], rail.x + rail.image.shape[1], x2),
            max(
                key.y + key.image.shape[0],
                rail.y + rail.image.shape[0],
                pin_rest_y + max(pin.image.shape[0] for pin in pins),
                y2,
            ),
        )
        return PreparedScene(
            original=original,
            keep_alpha=keep_alpha,
            roi=roi,
            lock_width_ratio=self.lock_width_ratio,
            key=key,
            rail=rail,
            pins=pins,
            skyline=skyline,
            key_profile_y=key_profile_y,
            key_upper_profile_y=key_upper_profile_y,
            key_top_margin=key_top_margin,
            rail_clearance=rail_clearance,
            pin_rest_y=pin_rest_y,
            key_entry_dx=entry_dx,
            element_bbox=element_bbox,
        )

    def _entry_times(self) -> tuple[float, float, float]:
        duration = max(1.0, float(self.options.duration))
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
        frame_count = max(2, round(max(1.0, self.options.duration) * fps))
        pin_count = len(scene.pins)
        positions = np.full(
            (frame_count, pin_count), scene.pin_rest_y, dtype=np.float32
        )
        y = np.full(pin_count, float(scene.pin_rest_y), dtype=np.float64)
        velocity_y = np.zeros(pin_count, dtype=np.float64)
        trigger_frames = [-1] * pin_count
        dt = 1.0 / fps
        # The cropped RGBA patch can extend a pixel beyond the ROI because of
        # antialiasing. Physics must use the true profile origin (roi.x1), not
        # the cropped patch origin, or the final pin/profile mapping is shifted.
        previous_left = scene.roi[0] + self._key_dx_at_time(0.0)

        for frame_index in range(frame_count):
            time_seconds = frame_index * dt
            current_left = scene.roi[0] + self._key_dx_at_time(time_seconds)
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
                        target_pin_y = surface_y - pin.contact_offset_y
                        surface_velocity_y = slope * (-key_velocity_x)
                        if y[pin_index] < target_pin_y:
                            relative_velocity = (
                                velocity_y[pin_index] - surface_velocity_y
                            )
                            y[pin_index] = target_pin_y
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

    def _audio_times(self) -> tuple[float, float, float]:
        """Return audible insertion, impact and reveal start times.

        The insertion loop starts on the first frame where the rightmost pin is
        visibly displaced, rather than when the still-offscreen key begins its
        travel.
        """
        entry_start, entry_end, _ = self._entry_times()
        fps = max(1, int(self.options.fps))
        rightmost_index = max(
            range(len(self.scene.pins)),
            key=lambda index: self.scene.pins[index].contact_x,
        )
        displacement = np.abs(
            self.pin_positions[:, rightmost_index] - self.scene.pin_rest_y
        )
        moving = np.flatnonzero(displacement >= 0.5)
        if moving.size:
            insertion_start = float(moving[0]) / fps
        else:
            trigger = self.pin_trigger_frames[rightmost_index]
            insertion_start = (
                float(trigger) / fps if trigger >= 0 else float(entry_start)
            )
        insertion_start = float(
            np.clip(insertion_start, entry_start, max(entry_start, entry_end - 1 / fps))
        )
        return insertion_start, entry_end, min(
            max(1.0, float(self.options.duration)),
            entry_end + 0.06,
        )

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
        """Show the complete final key and aligned pins for live size tuning."""
        scene = self.scene
        frame = np.zeros_like(scene.original)
        _alpha_over(frame, scene.rail.image, scene.rail.x, scene.rail.y)
        self._draw_pins(frame, 0.0, aligned=True)
        _alpha_over(
            frame,
            scene.key.image,
            scene.key.x,
            scene.key.y,
        )
        cv2.line(
            frame,
            (scene.roi[0], scene.pin_rest_y),
            (min(self.options.width - 1, scene.roi[2]), scene.pin_rest_y),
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

    def _mux_timeline_audio(
        self,
        silent_video: Path,
        output_video: Path,
    ) -> None:
        insert_audio = _resource_path("assets/audio/insert_loop.mp4")
        impact_audio = _resource_path("assets/audio/impact.mp4")
        reveal_audio = _resource_path("assets/audio/reveal.mp4")
        for audio_path in (insert_audio, impact_audio, reveal_audio):
            if not audio_path.is_file():
                raise RuntimeError(f"缺少内置音效：{audio_path.name}")

        duration = max(1.0, float(self.options.duration))
        insertion_start, impact_start, reveal_start = self._audio_times()
        insert_duration = max(0.1, impact_start - insertion_start)
        insert_delay = max(0, round(insertion_start * 1000))
        impact_delay = max(0, round(impact_start * 1000))
        reveal_delay = max(0, round(reveal_start * 1000))
        fade_out_start = max(0.0, insert_duration - 0.10)
        audio_filter = (
            f"[1:a]atrim=start=0:duration={insert_duration:.4f},"
            "asetpts=PTS-STARTPTS,"
            "afade=t=in:st=0:d=0.04,"
            f"afade=t=out:st={fade_out_start:.4f}:d=0.10,"
            f"adelay=delays={insert_delay}:all=1,volume=0.90[insert];"
            "[2:a]asetpts=PTS-STARTPTS,"
            f"adelay=delays={impact_delay}:all=1,volume=1.05[impact];"
            "[3:a]asetpts=PTS-STARTPTS,"
            f"adelay=delays={reveal_delay}:all=1,volume=0.95[reveal];"
            "[insert][impact][reveal]"
            "amix=inputs=3:duration=longest:normalize=0,"
            "alimiter=limit=0.95,"
            f"apad=pad_dur={duration:.4f},atrim=duration={duration:.4f}[mix]"
        )
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(silent_video),
            "-stream_loop",
            "-1",
            "-i",
            str(insert_audio),
            "-i",
            str(impact_audio),
            "-i",
            str(reveal_audio),
            "-filter_complex",
            audio_filter,
            "-map",
            "0:v:0",
            "-map",
            "[mix]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-t",
            f"{duration:.4f}",
            "-movflags",
            "+faststart",
            str(output_video),
        ]
        run_options: dict[str, object] = {
            "capture_output": True,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if sys.platform == "win32":
            run_options["creationflags"] = subprocess.CREATE_NO_WINDOW
        completed = subprocess.run(command, **run_options)
        if completed.returncode != 0:
            detail = completed.stderr.strip()[-1200:]
            raise RuntimeError(f"音效合成失败：{detail or 'FFmpeg 未返回详细信息'}")
        if not output_video.is_file() or output_video.stat().st_size < 1024:
            raise RuntimeError("音效合成失败，未生成有效 MP4")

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
        video_fd, video_name = tempfile.mkstemp(
            prefix="key_transition_silent_", suffix=".mp4"
        )
        os.close(video_fd)
        mux_fd, mux_name = tempfile.mkstemp(
            prefix="key_transition_audio_", suffix=".mp4"
        )
        os.close(mux_fd)
        silent_video = Path(video_name)
        muxed_video = Path(mux_name)
        muxed_video.unlink(missing_ok=True)
        writer = cv2.VideoWriter(
            str(silent_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(self.options.fps),
            (self.options.width, self.options.height),
        )
        if not writer.isOpened():
            silent_video.unlink(missing_ok=True)
            raise RuntimeError("无法启动 MP4 编码器")
        try:
            last_percent = -1
            for frame_index in range(total_frames):
                time_seconds = frame_index / float(self.options.fps)
                rgb = self.render_frame(time_seconds)
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                percent = round((frame_index + 1) / total_frames * 90)
                if progress is not None and percent != last_percent:
                    progress(percent)
                    last_percent = percent
        finally:
            writer.release()
        if not silent_video.is_file() or silent_video.stat().st_size < 1024:
            silent_video.unlink(missing_ok=True)
            raise RuntimeError("MP4 编码失败，未生成有效文件")
        try:
            if progress is not None:
                progress(94)
            self._mux_timeline_audio(silent_video, muxed_video)
            if progress is not None:
                progress(98)
            if output.exists():
                output.unlink()
            shutil.move(str(muxed_video), str(output))
            if progress is not None:
                progress(100)
            return output
        finally:
            silent_video.unlink(missing_ok=True)
            muxed_video.unlink(missing_ok=True)
