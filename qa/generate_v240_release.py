from __future__ import annotations

import cv2
import numpy as np

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


rgb = cv2.cvtColor(
    cv2.imread("qa/input_reference/input.png"),
    cv2.COLOR_BGR2RGB,
)
automatic_alpha = cv2.imread(
    "qa/generated/v240_automatic_alpha.png",
    cv2.IMREAD_GRAYSCALE,
)
source_h, source_w = rgb.shape[:2]
width, height = _aspect_preserving_size(source_w, source_h, 1080)
engine = LockKeyVideoEngine(
    rgb,
    automatic_alpha,
    (380, 390, 1120, 620),
    VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=30,
        width=width,
        height=height,
        handle_style="photo_4",
    ),
)

x1, _, x2, _ = engine.scene.roi
profile_error = engine.scene.key_profile_y - engine.scene.skyline[x1:x2]
rail_bottom = engine.scene.rail.y + engine.scene.rail.image.shape[0]
key_top = round(float(engine.scene.key_upper_profile_y[0]))
print("video_size", (width, height))
print("rail_to_key_gap_px", key_top - rail_bottom)
print("key_upper_edge_range_px", float(np.ptp(engine.scene.key_upper_profile_y)))
print("profile_max_error_px", float(np.max(np.abs(profile_error))))

engine.write_video(
    "qa/generated/v240_release_sample_automatic_sky_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
