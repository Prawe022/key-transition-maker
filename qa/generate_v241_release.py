from __future__ import annotations

import cv2
import numpy as np

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


INPUT_PATH = "qa/input_reference/input.png"
ALPHA_PATH = "qa/generated/v240_automatic_alpha.png"
SELECTION = (380, 390, 1120, 620)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(ALPHA_PATH, cv2.IMREAD_GRAYSCALE)
source_h, source_w = rgb.shape[:2]


def make_engine(short_edge: int) -> LockKeyVideoEngine:
    width, height = _aspect_preserving_size(source_w, source_h, short_edge)
    return LockKeyVideoEngine(
        rgb,
        alpha,
        SELECTION,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=width,
            height=height,
            handle_style="photo_4",
        ),
    )


proof_engine = make_engine(540)
entry_start, entry_end, _ = proof_engine._entry_times()
proof_time = entry_end - 1 / proof_engine.options.fps
inserted = cv2.cvtColor(
    proof_engine.render_frame(proof_time),
    cv2.COLOR_RGB2BGR,
)

x1, _, x2, y2 = proof_engine.scene.roi
key_top = round(float(proof_engine.scene.key_upper_profile_y[0]))
tip_length = round(
    proof_engine.options.width * proof_engine.KEY_TIP_LENGTH_RATIO
)
tip_x = x1 - tip_length
crop = inserted[
    max(0, key_top - 45) : min(proof_engine.options.height, y2 + 35),
    max(0, tip_x - 50) : min(proof_engine.options.width, x1 + 310),
].copy()
crop = cv2.resize(crop, (1050, 520), interpolation=cv2.INTER_CUBIC)
cv2.rectangle(crop, (0, 0), (1050, 62), (6, 10, 18), thickness=-1)
cv2.putText(
    crop,
    "PROPORTIONAL BEVELED KEY TIP",
    (24, 42),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.92,
    (255, 255, 255),
    2,
    cv2.LINE_AA,
)
cv2.imwrite("qa/generated/v241_beveled_key_tip_proof.png", crop)

rail_bottom = (
    proof_engine.scene.rail.y + proof_engine.scene.rail.image.shape[0]
)
profile_error = (
    proof_engine.scene.key_profile_y
    - proof_engine.scene.skyline[x1:x2]
)
print("source_size", (source_w, source_h))
print(
    "proof_size",
    (proof_engine.options.width, proof_engine.options.height),
)
print("tip_length_px", tip_length)
print(
    "tip_length_ratio",
    tip_length / proof_engine.options.width,
)
print("rail_to_key_gap_px", key_top - rail_bottom)
print(
    "key_upper_edge_range_px",
    float(np.ptp(proof_engine.scene.key_upper_profile_y)),
)
print(
    "profile_max_error_px",
    float(np.max(np.abs(profile_error))),
)

release_engine = make_engine(1080)
print(
    "release_size",
    (release_engine.options.width, release_engine.options.height),
)
release_engine.write_video(
    "qa/generated/v241_release_sample_beveled_tip_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
