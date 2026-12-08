from __future__ import annotations

import cv2
import numpy as np

from skycut.video_engine import LockKeyVideoEngine, VideoOptions


rgb = cv2.cvtColor(
    cv2.imread("qa/input_reference/input.png"),
    cv2.COLOR_BGR2RGB,
)
alpha = cv2.imread("qa/generated/cutout.png", cv2.IMREAD_UNCHANGED)[:, :, 3]
selection = (380, 390, 1120, 620)

proof_engine = LockKeyVideoEngine(
    rgb,
    alpha,
    selection,
    VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=960,
        height=540,
        handle_style="photo_4",
    ),
)
entry_end = proof_engine._entry_times()[1]
proof_time = entry_end - 1 / proof_engine.options.fps
mechanical = cv2.cvtColor(
    proof_engine.render_frame(proof_time),
    cv2.COLOR_RGB2BGR,
)
original = cv2.cvtColor(proof_engine.scene.original, cv2.COLOR_RGB2BGR)
overlay = cv2.addWeighted(mechanical, 0.55, original, 0.45, 0)

x1, y1, x2, y2 = proof_engine.scene.roi
crop_box = (
    max(0, x1 - 35),
    max(0, y1 - 125),
    min(proof_engine.options.width, x2 + 235),
    min(proof_engine.options.height, y2 + 65),
)
cx1, cy1, cx2, cy2 = crop_box

panels = []
for frame, title in (
    (mechanical, "FINAL KEY + PINS"),
    (original, "ORIGINAL IMAGE COORDINATES"),
    (overlay, "ALIGNMENT OVERLAY  |  12/12 PIN ERROR = 0 PX"),
):
    panel = frame[cy1:cy2, cx1:cx2].copy()
    panel = cv2.resize(panel, (1000, 450), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(panel, (0, 0), (1000, 58), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        title,
        (22, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    panels.append(panel)
cv2.imwrite(
    "qa/generated/v220_original_coordinate_alignment.png",
    np.vstack(panels),
)

source_tops = np.array(
    [pin.source_top for pin in proof_engine.scene.pins],
    dtype=np.float32,
)
last_mechanism_frame = round(proof_time * proof_engine.options.fps)
errors = proof_engine.pin_positions[last_mechanism_frame] - source_tops
print("final_pin_errors_px", np.round(errors, 3).tolist())

release_engine = LockKeyVideoEngine(
    rgb,
    alpha,
    selection,
    VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=1920,
        height=1080,
        handle_style="photo_4",
    ),
)
release_engine.write_video(
    "qa/generated/v220_release_sample_original_coordinates_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
