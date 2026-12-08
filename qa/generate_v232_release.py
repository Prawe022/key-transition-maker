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


engine = make_engine(960, 540)
entry_end = engine._entry_times()[1]
proof_time = entry_end - 1 / engine.options.fps
initial = cv2.cvtColor(engine.render_lock_preview(), cv2.COLOR_RGB2BGR)
inserted = cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)
original = cv2.cvtColor(engine.scene.original, cv2.COLOR_RGB2BGR)

x1, _, _, y2 = engine.scene.roi
crop_box = (
    max(0, x1 - 35),
    max(0, engine.scene.rail.y - 35),
    min(engine.options.width, engine.scene.key.x + engine.scene.key.image.shape[1] + 20),
    min(engine.options.height, y2 + 35),
)
cx1, cy1, cx2, cy2 = crop_box

panels = []
for frame, title in (
    (initial, "PROPORTIONAL RAIL CLEARANCE  |  ALIGNED PINS"),
    (inserted, "FLAT KEY TOP  |  TEETH ONLY ON LOWER EDGE"),
    (original, "EXACT ORIGINAL-COORDINATE RETURN"),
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
cv2.imwrite(
    "qa/generated/v232_flat_top_proportional_spacing.png",
    np.vstack(panels),
)

closeup = inserted[cy1:cy2, cx1:cx2].copy()
closeup = cv2.resize(closeup, None, fx=1.7, fy=1.7, interpolation=cv2.INTER_NEAREST)
cv2.imwrite("qa/generated/v232_flat_top_key_closeup.png", closeup)

rail_bottom = engine.scene.rail.y + engine.scene.rail.image.shape[0]
x1, _, x2, _ = engine.scene.roi
profile_error = engine.scene.key_profile_y - engine.scene.skyline[x1:x2]
source_tops = np.array(
    [pin.source_top for pin in engine.scene.pins],
    dtype=np.float32,
)
last_mechanism_frame = round(proof_time * engine.options.fps)
pin_errors = engine.pin_positions[last_mechanism_frame] - source_tops

print("key_top_margin_px", engine.scene.key_top_margin)
print("key_top_margin_ratio", engine.scene.key_top_margin / engine.options.height)
print("rail_to_pin_clearance_px", engine.scene.pin_rest_y - rail_bottom)
print("rail_clearance_ratio", engine.scene.rail_clearance / engine.options.height)
print("key_upper_edge_range_px", float(np.ptp(engine.scene.key_upper_profile_y)))
print("profile_max_error_px", float(np.max(np.abs(profile_error))))
print("final_pin_errors_px", np.round(pin_errors, 3).tolist())

release_engine = make_engine(1920, 1080)
release_engine.write_video(
    "qa/generated/v232_release_sample_flat_top_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
