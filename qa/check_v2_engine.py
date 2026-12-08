from __future__ import annotations

import cv2
import numpy as np

from skycut.video_engine import LockKeyVideoEngine, VideoOptions


rgb = cv2.cvtColor(
    cv2.imread("qa/input_reference/input.png"),
    cv2.COLOR_BGR2RGB,
)
alpha = cv2.imread("qa/generated/cutout.png", cv2.IMREAD_UNCHANGED)[:, :, 3]
engine = LockKeyVideoEngine(
    rgb,
    alpha,
    (380, 390, 1120, 620),
    VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=960,
        height=540,
        handle_style="classic",
    ),
)
preview = engine.render_lock_preview()
frames = [preview, *engine.storyboard()]
small = []
for index, frame in enumerate(frames):
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frame = cv2.resize(frame, (480, 270))
    cv2.putText(
        frame,
        "LOCK PREVIEW" if index == 0 else f"STAGE {index}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    small.append(frame)

blank = np.zeros_like(small[0])
while len(small) < 12:
    small.append(blank)
sheet = np.vstack(
    [
        np.hstack(small[0:3]),
        np.hstack(small[3:6]),
        np.hstack(small[6:9]),
        np.hstack(small[9:12]),
    ]
)
cv2.imwrite("qa/generated/v2_storyboard.png", sheet)
print("triggers", engine.pin_trigger_frames)
print("pin_y_range", float(np.ptp(engine.pin_positions, axis=0).max()))
