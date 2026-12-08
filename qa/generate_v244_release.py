from __future__ import annotations

import cv2
import importlib.util
import numpy as np
import sys
from pathlib import Path

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


INPUT_PATH = "qa/input_reference/input.png"
ALPHA_PATH = "qa/generated/v240_automatic_alpha.png"
LONG_SELECTION = (180, 390, 1250, 620)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(ALPHA_PATH, cv2.IMREAD_GRAYSCALE)
source_h, source_w = rgb.shape[:2]


def make_engine(
    source_rgb: np.ndarray,
    source_alpha: np.ndarray,
    selection: tuple[int, int, int, int],
    short_edge: int,
) -> LockKeyVideoEngine:
    height, width = source_rgb.shape[:2]
    output_width, output_height = _aspect_preserving_size(
        width,
        height,
        short_edge,
    )
    return LockKeyVideoEngine(
        source_rgb,
        source_alpha,
        selection,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=output_width,
            height=output_height,
            handle_style="photo_4",
        ),
    )


def final_panel(engine: LockKeyVideoEngine, label: str) -> np.ndarray:
    proof_time = engine._entry_times()[1] - 1 / engine.options.fps
    frame = cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)
    _, _, _, y2 = engine.scene.roi
    crop = frame[
        max(0, engine.scene.rail.y - 55) : min(engine.options.height, y2 + 70),
        :,
    ]
    panel = cv2.resize(crop, (1200, 360), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(panel, (0, 0), (1200, 58), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        label,
        (22, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.76,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return panel


engine = make_engine(rgb, alpha, LONG_SELECTION, 540)
old_module_path = Path(
    "release_source_clean_v2.4.3/skycut/video_engine.py"
).resolve()
old_spec = importlib.util.spec_from_file_location(
    "v243_video_engine",
    old_module_path,
)
assert old_spec is not None and old_spec.loader is not None
old_module = importlib.util.module_from_spec(old_spec)
sys.modules[old_spec.name] = old_module
old_spec.loader.exec_module(old_module)
old_width, old_height = _aspect_preserving_size(source_w, source_h, 540)
old_engine = old_module.LockKeyVideoEngine(
    rgb,
    alpha,
    LONG_SELECTION,
    old_module.VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=old_width,
        height=old_height,
        handle_style="photo_4",
    ),
)
old_panel = final_panel(
    old_engine,
    "v2.4.3  HANDLE LIMITED BY LOCAL JOIN HEIGHT",
)
new_panel = final_panel(
    engine,
    "v2.4.4  PHOTO-RATIO HANDLE  |  KEY WIDTH UNCHANGED",
)
cv2.imwrite(
    "qa/generated/v244_photo_ratio_handle_comparison.png",
    np.vstack((old_panel, new_panel)),
)

# The same photo at half of its original pixel dimensions must produce the
# same output-space handle size when exported to the same visual short edge.
low_rgb = cv2.resize(
    rgb,
    (source_w // 2, source_h // 2),
    interpolation=cv2.INTER_AREA,
)
low_alpha = cv2.resize(
    alpha,
    (source_w // 2, source_h // 2),
    interpolation=cv2.INTER_AREA,
)
low_selection = tuple(round(value / 2) for value in LONG_SELECTION)
low_engine = make_engine(low_rgb, low_alpha, low_selection, 540)


def handle_bbox(engine: LockKeyVideoEngine) -> tuple[int, int]:
    _, _, x2, _ = engine.scene.roi
    mask = engine._handle_mask(
        (engine.options.height, engine.options.width),
        x2,
        round(float(engine.scene.key_upper_profile_y[-1])),
        round(float(engine.scene.key_profile_y[-1])),
        "photo_4",
    )
    yy, xx = np.where(mask > 96)
    return int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)


print("full_source_pixels", (source_w, source_h))
print("low_source_pixels", (low_rgb.shape[1], low_rgb.shape[0]))
print("output_size", (engine.options.width, engine.options.height))
print("full_handle_bbox", handle_bbox(engine))
print("low_handle_bbox", handle_bbox(low_engine))
print("full_key_width", engine.scene.key_top_margin)
print("low_key_width", low_engine.scene.key_top_margin)

release_engine = make_engine(rgb, alpha, LONG_SELECTION, 1080)
print(
    "release_size",
    (release_engine.options.width, release_engine.options.height),
)
release_engine.write_video(
    "qa/generated/v244_release_sample_photo_ratio_handle_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
