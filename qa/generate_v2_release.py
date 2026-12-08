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

preview_frames = []
for style in ("classic", "round", "rounded"):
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
            handle_style=style,
        ),
    )
    preview = preview_engine.render_lock_preview()
    preview = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)
    cv2.putText(
        preview,
        style.upper(),
        (18, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    preview_frames.append(preview)
cv2.imwrite(
    "qa/generated/v2_handle_styles.png",
    np.vstack(preview_frames),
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
        handle_style="classic",
    ),
)
engine.write_video(
    "qa/generated/v2_release_sample_1080p.mp4",
    lambda value: print(value, end=" ", flush=True) if value % 20 == 0 else None,
)
print()
