from __future__ import annotations

import cv2
import numpy as np

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


INPUT_PATH = "qa/input_reference/input.png"
CUTOUT_PATH = "qa/generated/cutout.png"
SELECTION = (380, 390, 1120, 620)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(CUTOUT_PATH, cv2.IMREAD_UNCHANGED)[:, :, 3]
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


engine = make_engine(540)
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
    (initial, "RAIL BOTTOM = FLAT KEY TOP  |  ZERO GAP"),
    (inserted, "LOWER TEETH REMAIN EXACTLY COMPLEMENTARY"),
    (original, "VIDEO CANVAS KEEPS SOURCE ASPECT RATIO"),
):
    panel = frame[cy1:cy2, cx1:cx2].copy()
    panel = cv2.resize(panel, (1100, 430), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(panel, (0, 0), (1100, 54), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        title,
        (22, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.84,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    panels.append(panel)
cv2.imwrite(
    "qa/generated/v233_zero_gap_original_aspect.png",
    np.vstack(panels),
)

rail_bottom = engine.scene.rail.y + engine.scene.rail.image.shape[0]
key_top = int(round(float(engine.scene.key_upper_profile_y[0])))
x1, _, x2, _ = engine.scene.roi
profile_error = engine.scene.key_profile_y - engine.scene.skyline[x1:x2]
source_tops = np.array(
    [pin.source_top for pin in engine.scene.pins],
    dtype=np.float32,
)
last_mechanism_frame = round(proof_time * engine.options.fps)
pin_errors = engine.pin_positions[last_mechanism_frame] - source_tops

print("source_size", (source_w, source_h))
print("preview_size", (engine.options.width, engine.options.height))
print("source_ratio", source_w / source_h)
print("preview_ratio", engine.options.width / engine.options.height)
print("rail_to_key_gap_px", key_top - rail_bottom)
print("key_upper_edge_range_px", float(np.ptp(engine.scene.key_upper_profile_y)))
print("profile_max_error_px", float(np.max(np.abs(profile_error))))
print("final_pin_errors_px", np.round(pin_errors, 3).tolist())

release_engine = make_engine(1080)
print("release_size", (release_engine.options.width, release_engine.options.height))
release_engine.write_video(
    "qa/generated/v233_release_sample_original_aspect_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
