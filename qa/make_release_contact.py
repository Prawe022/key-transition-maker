from __future__ import annotations

import cv2
import numpy as np


capture = cv2.VideoCapture("qa/generated/release_sample_1080p.mp4")
times = [0.2, 1.1, 2.2, 3.6, 4.8, 5.8, 6.8, 8.6]
frames: list[np.ndarray] = []
for timestamp in times:
    capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    ok, frame = capture.read()
    assert ok
    frame = cv2.resize(frame, (640, 360))
    cv2.putText(
        frame,
        f"{timestamp:.1f}s",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    frames.append(frame)
capture.release()

sheet = np.vstack(
    [
        np.hstack(frames[:4]),
        np.hstack(frames[4:]),
    ]
)
cv2.imwrite("qa/generated/release_sample_contact.png", sheet)
print(f"frames={len(frames)} sheet={sheet.shape}")
