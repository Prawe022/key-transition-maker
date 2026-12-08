from __future__ import annotations

import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


rgb = cv2.cvtColor(
    cv2.imread("qa/input_reference/input.png"),
    cv2.COLOR_BGR2RGB,
)
alpha = cv2.imread(
    "qa/generated/v240_automatic_alpha.png",
    cv2.IMREAD_GRAYSCALE,
)
source_h, source_w = rgb.shape[:2]
width, height = _aspect_preserving_size(source_w, source_h, 1080)
engine = LockKeyVideoEngine(
    rgb,
    alpha,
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
insertion_start, impact_start, _ = engine._audio_times()

result = subprocess.run(
    [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-i",
        "qa/generated/v240_release_sample_automatic_sky_1080p.mp4",
        "-vn",
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        "48000",
        "pipe:1",
    ],
    check=True,
    capture_output=True,
)
samples = np.frombuffer(result.stdout, dtype=np.float32).reshape(-1, 2)


def rms(start: float, end: float) -> float:
    clip = samples[round(start * 48000) : round(end * 48000)]
    return float(np.sqrt(np.mean(np.square(clip), dtype=np.float64)))


windows = {
    "before_contact": rms(0.7, insertion_start - 0.25),
    "pin_motion_starts": rms(insertion_start + 0.05, insertion_start + 0.45),
    "impact_reveal": rms(impact_start, impact_start + 0.5),
    "after": rms(7.80, 8.80),
}
print(
    {
        "insertion_start": insertion_start,
        "impact_start": impact_start,
        **windows,
    }
)
assert windows["before_contact"] < 0.001
assert windows["pin_motion_starts"] > 0.005
assert windows["impact_reveal"] > 0.005
assert windows["after"] < 0.001
