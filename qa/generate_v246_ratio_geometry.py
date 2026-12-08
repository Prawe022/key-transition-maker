from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


INPUT_PATH = "qa/input_reference/input.png"
ALPHA_PATH = "qa/generated/v240_automatic_alpha.png"
SHORT_SELECTION = (180, 390, 520, 620)
LONG_SELECTION = (180, 390, 1250, 620)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(ALPHA_PATH, cv2.IMREAD_GRAYSCALE)
source_h, source_w = rgb.shape[:2]


def make_current(
    selection: tuple[int, int, int, int],
    short_edge: int,
) -> LockKeyVideoEngine:
    width, height = _aspect_preserving_size(source_w, source_h, short_edge)
    return LockKeyVideoEngine(
        rgb,
        alpha,
        selection,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=width,
            height=height,
            handle_style="photo_4",
        ),
    )


old_module_path = Path(
    "release_source_clean_v2.4.5_package/skycut/video_engine.py"
).resolve()
old_spec = importlib.util.spec_from_file_location(
    "v245_video_engine",
    old_module_path,
)
assert old_spec is not None and old_spec.loader is not None
old_module = importlib.util.module_from_spec(old_spec)
sys.modules[old_spec.name] = old_module
old_spec.loader.exec_module(old_module)


def make_old(
    selection: tuple[int, int, int, int],
    short_edge: int,
):
    width, height = _aspect_preserving_size(source_w, source_h, short_edge)
    return old_module.LockKeyVideoEngine(
        rgb,
        alpha,
        selection,
        old_module.VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=width,
            height=height,
            handle_style="photo_4",
        ),
    )


def handle_size(engine) -> tuple[int, int]:
    _, _, x2, _ = engine.scene.roi
    mask = engine._handle_mask(
        (engine.options.height, engine.options.width),
        x2,
        round(float(engine.scene.key_upper_profile_y[-1])),
        round(float(engine.scene.key_profile_y[-1])),
        "photo_4",
    )
    yy, xx = np.where(mask > 96)
    return int(np.ptp(xx) + 1), int(np.ptp(yy) + 1)


def panel(engine, label: str) -> np.ndarray:
    proof_time = engine._entry_times()[1] - 1 / engine.options.fps
    frame = cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)
    panel_image = cv2.resize(frame, (800, 450), interpolation=cv2.INTER_AREA)
    cv2.rectangle(panel_image, (0, 0), (800, 52), (7, 11, 19), thickness=-1)
    cv2.putText(
        panel_image,
        label,
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.67,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return panel_image


def join_panel(engine, label: str) -> np.ndarray:
    proof_time = engine._entry_times()[1] - 1 / engine.options.fps
    frame = cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)
    _, _, x2, _ = engine.scene.roi
    join_upper = round(float(engine.scene.key_upper_profile_y[-1]))
    handle = engine._handle_mask(
        (engine.options.height, engine.options.width),
        x2,
        join_upper,
        round(float(engine.scene.key_profile_y[-1])),
        "photo_4",
    )
    transition_candidates: list[int] = []
    search_start = max(0, x2 - round(engine.options.width * 0.36))
    for column in range(search_start, engine.options.width):
        yy = np.flatnonzero(handle[:, column] > 96)
        if yy.size and abs(int(yy[0]) - join_upper) >= 3:
            transition_candidates.append(column)
    transition_x = transition_candidates[0] if transition_candidates else x2
    center_x = transition_x + round(engine.options.width * 0.07)
    center_y = round(
        (
            float(engine.scene.key_upper_profile_y[-1])
            + float(engine.scene.key_profile_y[-1])
        )
        * 0.5
    )
    half_w = round(engine.options.width * 0.13)
    half_h = round(engine.options.height * 0.22)
    crop = frame[
        max(0, center_y - half_h) : min(engine.options.height, center_y + half_h),
        max(0, center_x - half_w)
        : min(engine.options.width, center_x + half_w),
    ]
    result = cv2.resize(crop, (720, 360), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(result, (0, 0), (720, 48), (7, 11, 19), thickness=-1)
    cv2.putText(
        result,
        label,
        (16, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return result


old_short = make_old(SHORT_SELECTION, 540)
old_long = make_old(LONG_SELECTION, 540)
new_short = make_current(SHORT_SELECTION, 540)
new_long = make_current(LONG_SELECTION, 540)

short_ratio = (SHORT_SELECTION[2] - SHORT_SELECTION[0]) / source_w
long_ratio = (LONG_SELECTION[2] - LONG_SELECTION[0]) / source_w
old_short_handle = handle_size(old_short)
old_long_handle = handle_size(old_long)
new_short_handle = handle_size(new_short)
new_long_handle = handle_size(new_long)

comparison = np.vstack(
    (
        np.hstack(
            (
                panel(
                    old_short,
                    f"v2.4.5 SHORT r={short_ratio:.3f}  HANDLE {old_short_handle}",
                ),
                panel(
                    old_long,
                    f"v2.4.5 LONG r={long_ratio:.3f}  HANDLE {old_long_handle}",
                ),
            )
        ),
        np.hstack(
            (
                panel(
                    new_short,
                    f"v2.4.6 SHORT r={short_ratio:.3f}  HANDLE {new_short_handle}",
                ),
                panel(
                    new_long,
                    f"v2.4.6 LONG r={long_ratio:.3f}  HANDLE {new_long_handle}",
                ),
            )
        ),
    )
)
cv2.imwrite(
    "qa/generated/v246_lock_ratio_short_long_comparison.png",
    comparison,
)
cv2.imwrite(
    "qa/generated/v246_smooth_handle_connections.png",
    np.hstack(
        (
            join_panel(new_short, "SHORT LOCK - SMOOTH JOIN"),
            join_panel(new_long, "LONG LOCK - SMOOTH JOIN"),
        )
    ),
)

print("source_size", (source_w, source_h))
print("short_lock_ratio", short_ratio)
print("long_lock_ratio", long_ratio)
print("old_short_handle", old_short_handle)
print("old_long_handle", old_long_handle)
print("new_short_handle", new_short_handle)
print("new_long_handle", new_long_handle)
print("old_short_key_margin", old_short.scene.key_top_margin)
print("old_long_key_margin", old_long.scene.key_top_margin)
print("new_short_key_margin", new_short.scene.key_top_margin)
print("new_long_key_margin", new_long.scene.key_top_margin)

for name, engine in (("short", new_short), ("long", new_long)):
    x1, _, x2, _ = engine.scene.roi
    error = engine.scene.key_profile_y - engine.scene.skyline[x1:x2]
    print(name, "profile_max_error_px", float(np.max(np.abs(error))))

release_engine = make_current(LONG_SELECTION, 1080)
print(
    "release_size",
    (release_engine.options.width, release_engine.options.height),
)
print("release_lock_ratio", release_engine.scene.lock_width_ratio)
print("release_handle_size", handle_size(release_engine))
print("release_key_margin", release_engine.scene.key_top_margin)
release_engine.write_video(
    "qa/generated/v246_release_sample_lock_ratio_geometry_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
