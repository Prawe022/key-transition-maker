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
THIN_JOIN_SELECTION = (180, 390, 1250, 620)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(ALPHA_PATH, cv2.IMREAD_GRAYSCALE)
source_h, source_w = rgb.shape[:2]


def make_current(short_edge: int) -> LockKeyVideoEngine:
    width, height = _aspect_preserving_size(source_w, source_h, short_edge)
    return LockKeyVideoEngine(
        rgb,
        alpha,
        THIN_JOIN_SELECTION,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=width,
            height=height,
            handle_style="photo_4",
        ),
    )


def final_panel(engine, label: str) -> np.ndarray:
    proof_time = engine._entry_times()[1] - 1 / engine.options.fps
    frame = cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)
    _, _, x2, y2 = engine.scene.roi
    crop = frame[
        max(0, engine.scene.key.y - 25) : min(engine.options.height, y2 + 75),
        max(0, x2 - 250) :,
    ]
    panel = cv2.resize(crop, (1000, 430), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(panel, (0, 0), (1000, 58), (6, 10, 18), thickness=-1)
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


old_module_path = Path(
    "release_source_clean_v2.4.4_package/skycut/video_engine.py"
).resolve()
old_spec = importlib.util.spec_from_file_location(
    "v244_video_engine",
    old_module_path,
)
assert old_spec is not None and old_spec.loader is not None
old_module = importlib.util.module_from_spec(old_spec)
sys.modules[old_spec.name] = old_module
old_spec.loader.exec_module(old_module)
proof_width, proof_height = _aspect_preserving_size(source_w, source_h, 540)
old_engine = old_module.LockKeyVideoEngine(
    rgb,
    alpha,
    THIN_JOIN_SELECTION,
    old_module.VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=proof_width,
        height=proof_height,
        handle_style="photo_4",
    ),
)
new_engine = make_current(540)

old_panel = final_panel(
    old_engine,
    f"v2.4.4  KEY WIDTH {old_engine.scene.key_top_margin}px",
)
new_panel = final_panel(
    new_engine,
    f"v2.4.5  PROPORTIONAL KEY WIDTH {new_engine.scene.key_top_margin}px",
)
cv2.imwrite(
    "qa/generated/v245_proportional_key_width_comparison.png",
    np.vstack((old_panel, new_panel)),
)

x1, _, x2, _ = new_engine.scene.roi
profile_error = (
    new_engine.scene.key_profile_y
    - new_engine.scene.skyline[x1:x2]
)
print("old_key_width", old_engine.scene.key_top_margin)
print("new_key_width", new_engine.scene.key_top_margin)
print(
    "new_key_width_ratio",
    new_engine.scene.key_top_margin / new_engine.options.height,
)
print("profile_max_error_px", float(np.max(np.abs(profile_error))))

release_engine = make_current(1080)
print(
    "release_size",
    (release_engine.options.width, release_engine.options.height),
)
print("release_key_width", release_engine.scene.key_top_margin)
release_engine.write_video(
    "qa/generated/v245_release_sample_proportional_key_width_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
