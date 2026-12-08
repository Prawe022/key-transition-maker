from __future__ import annotations

import cv2
import numpy as np

from skycut.video_engine import LockKeyVideoEngine, VideoOptions


INPUT_PATH = "qa/input_reference/input.png"
CUTOUT_PATH = "qa/generated/cutout.png"
SELECTION = (380, 390, 1120, 620)


def make_engine(width: int, height: int) -> LockKeyVideoEngine:
    rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
    alpha = cv2.imread(CUTOUT_PATH, cv2.IMREAD_UNCHANGED)[:, :, 3]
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


proof_engine = make_engine(960, 540)
entry_end = proof_engine._entry_times()[1]
proof_time = entry_end - 1 / proof_engine.options.fps
final_frame = cv2.cvtColor(
    proof_engine.render_frame(proof_time),
    cv2.COLOR_RGB2BGR,
)
original = cv2.cvtColor(proof_engine.scene.original, cv2.COLOR_RGB2BGR)

x1, y1, x2, y2 = proof_engine.scene.roi
crop_box = (
    max(0, x1 - 30),
    max(0, proof_engine.scene.rail.y - 40),
    min(proof_engine.options.width, proof_engine.scene.key.x + proof_engine.scene.key.image.shape[1] + 20),
    min(proof_engine.options.height, y2 + 35),
)
cx1, cy1, cx2, cy2 = crop_box
closeup = final_frame[cy1:cy2, cx1:cx2].copy()
closeup = cv2.resize(closeup, None, fx=1.7, fy=1.7, interpolation=cv2.INTER_NEAREST)
cv2.imwrite("qa/generated/v230_complementary_teeth_closeup.png", closeup)

overlay = cv2.addWeighted(final_frame, 0.55, original, 0.45, 0)
panels = []
for frame, title in (
    (final_frame, "FINAL INSERTION  |  COMPLEMENTARY EDGE"),
    (original, "ORIGINAL IMAGE COORDINATES"),
    (overlay, "ALIGNMENT OVERLAY"),
):
    panel = frame[cy1:cy2, cx1:cx2].copy()
    panel = cv2.resize(panel, (1100, 430), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(panel, (0, 0), (1100, 54), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        title,
        (22, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.86,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    panels.append(panel)
cv2.imwrite("qa/generated/v230_complementary_alignment.png", np.vstack(panels))

profile_error = (
    proof_engine.scene.key_profile_y
    - proof_engine.scene.skyline[x1:x2]
)
source_tops = np.array(
    [pin.source_top for pin in proof_engine.scene.pins],
    dtype=np.float32,
)
last_mechanism_frame = round(proof_time * proof_engine.options.fps)
pin_errors = (
    proof_engine.pin_positions[last_mechanism_frame]
    - source_tops
)
body_height = y1 - (
    proof_engine.scene.rail.y + proof_engine.scene.rail.image.shape[0]
)

print("profile_max_error_px", float(np.max(np.abs(profile_error))))
print("final_pin_errors_px", np.round(pin_errors, 3).tolist())
print(
    "rail_bottom_and_key_upper_y",
    proof_engine.scene.rail.y + proof_engine.scene.rail.image.shape[0],
    y1 - max(14, round(proof_engine.options.height * 0.024)),
)
print("key_body_height_px", body_height)

release_engine = make_engine(1920, 1080)
release_engine.write_video(
    "qa/generated/v230_release_sample_complementary_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
