from __future__ import annotations

import subprocess

import imageio_ffmpeg
import numpy as np


path = "qa/generated/v21_release_sample_1080p_with_audio.mp4"
result = subprocess.run(
    [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-i",
        path,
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
    "before": rms(0.05, 0.25),
    "insert_start": rms(0.45, 0.90),
    "insert_middle": rms(3.00, 4.00),
    "impact_reveal": rms(6.25, 6.80),
    "after": rms(7.80, 8.80),
}
print(windows)
assert windows["before"] < 0.001
assert windows["insert_start"] > 0.005
assert windows["insert_middle"] > 0.005
assert windows["impact_reveal"] > 0.005
assert windows["after"] < 0.001
