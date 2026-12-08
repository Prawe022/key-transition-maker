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

handle_frames: list[np.ndarray] = []
engines: dict[str, LockKeyVideoEngine] = {}
for key, _, _ in KEY_TEMPLATES:
    engine = LockKeyVideoEngine(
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
    engines[key] = engine
    frame = cv2.cvtColor(engine.render_frame(5.0), cv2.COLOR_RGB2BGR)
    cv2.putText(
        frame,
        key.upper(),
        (18, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    handle_frames.append(frame)

cv2.imwrite(
    "qa/generated/v212_connected_handle_styles.png",
    np.vstack(
        [
            np.hstack(handle_frames[:2]),
            np.hstack(handle_frames[2:]),
        ]
    ),
)

photo4 = engines["photo_4"]
photo4_frame = cv2.cvtColor(photo4.render_frame(5.0), cv2.COLOR_RGB2BGR)
key_dx = photo4._key_dx_at_time(5.0)
join_x = photo4.scene.roi[2] + key_dx
upper_y = photo4.scene.pin_rest_y - max(
    22,
    round(photo4.options.height * 0.043),
)
center_y = round((upper_y + photo4.scene.key_profile_y.max()) * 0.5)
crop = photo4_frame[
    max(0, center_y - 155) : min(photo4.options.height, center_y + 155),
    max(0, join_x - 135) : min(photo4.options.width, join_x + 310),
]
cv2.imwrite(
    "qa/generated/v212_connector_closeup.png",
    cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC),
)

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
    "qa/generated/v212_release_sample_1080p_with_audio.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
