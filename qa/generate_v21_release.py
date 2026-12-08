from __future__ import annotations

import cv2
import numpy as np

from skycut.video_engine import KEY_TEMPLATES, LockKeyVideoEngine, VideoOptions


rgb = cv2.cvtColor(
    cv2.imread("qa/input_reference/input.png"),
    cv2.COLOR_BGR2RGB,
)
alpha = cv2.imread("qa/generated/cutout.png", cv2.IMREAD_UNCHANGED)[:, :, 3]
selection = (380, 390, 1120, 620)

handle_frames = []
for key, label, _ in KEY_TEMPLATES:
    preview_engine = LockKeyVideoEngine(
        rgb,
        alpha,
        selection,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=960,
            height=540,
            handle_style=key,
        ),
    )
    preview = preview_engine.render_frame(6.15)
    preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
    cv2.putText(
        preview,
        key.upper(),
        (18, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    handle_frames.append(preview)
cv2.imwrite(
    "qa/generated/v21_handle_styles_in_video.png",
    np.vstack(
        [
            np.hstack(handle_frames[:2]),
            np.hstack(handle_frames[2:]),
        ]
    ),
)

engine = LockKeyVideoEngine(
    rgb,
    alpha,
    selection,
    VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=1920,
        height=1080,
        handle_style="photo_1",
    ),
)
engine.write_video(
    "qa/generated/v21_release_sample_1080p_with_audio.mp4",
    lambda value: print(value, end=" ", flush=True) if value % 10 == 0 else None,
)
print()
