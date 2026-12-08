from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from skycut.video_engine import LockKeyVideoEngine, VideoOptions


def synthetic_city() -> tuple[np.ndarray, np.ndarray]:
    height, width = 360, 640
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        t = y / (height - 1)
        rgb[y] = (round(85 + 100 * t), round(155 + 40 * t), round(230 - 80 * t))
    alpha = np.zeros((height, width), dtype=np.uint8)
    buildings = [
        (90, 185, 145, 300),
        (145, 160, 215, 300),
        (215, 205, 275, 300),
        (275, 145, 340, 300),
        (340, 190, 410, 300),
        (410, 170, 475, 300),
    ]
    colors = [
        (185, 125, 72),
        (110, 95, 88),
        (210, 155, 85),
        (115, 105, 100),
        (190, 135, 75),
        (100, 90, 85),
    ]
    for (x1, y1, x2, y2), color in zip(buildings, colors, strict=True):
        rgb[y1:y2, x1:x2] = color
        alpha[y1:y2, x1:x2] = 255
    # Landmark retained for the key head.
    rgb[90:300, 510:525] = (120, 95, 65)
    alpha[90:300, 510:525] = 255
    return rgb, alpha


def test_storyboard_has_all_animation_stages() -> None:
    rgb, alpha = synthetic_city()
    engine = LockKeyVideoEngine(
        rgb,
        alpha,
        (90, 130, 480, 300),
        VideoOptions(
            strip_count=10,
            duration=9.0,
            fps=15,
            width=640,
            height=360,
            handle_style="photo_1",
        ),
    )
    frames = engine.storyboard()
    assert len(frames) == 8
    assert all(frame.shape == (360, 640, 3) for frame in frames)
    assert len(engine.scene.pins) >= 6
    assert np.mean(frames[0]) < np.mean(rgb)
    assert np.array_equal(frames[-1], rgb)
    assert not np.array_equal(frames[3], frames[4])
    assert engine.scene.key_profile_y[0] == engine.scene.pin_rest_y
    assert engine.scene.key.image.shape[0] < 0.30 * 360
    assert all(frame >= 0 for frame in engine.pin_trigger_frames)
    assert engine.pin_trigger_frames == sorted(
        engine.pin_trigger_frames, reverse=True
    )
    assert float(np.ptp(engine.pin_positions, axis=0).max()) > 10.0


def test_small_mp4_can_be_encoded(tmp_path: Path) -> None:
    rgb, alpha = synthetic_city()
    output = tmp_path / "lock-key.mp4"
    engine = LockKeyVideoEngine(
        rgb,
        alpha,
        (90, 130, 480, 300),
        VideoOptions(
            strip_count=8,
            duration=3.0,
            fps=10,
            width=320,
            height=180,
            handle_style="photo_2",
        ),
    )
    progress: list[int] = []
    engine.write_video(output, progress.append)
    assert output.stat().st_size > 10_000
    assert progress[-1] == 100
    capture = cv2.VideoCapture(str(output))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 30
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 320
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 180
    capture.release()
    probe = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(output),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert "Audio: aac" in probe.stderr


def test_handle_styles_differ_and_no_black_outline_is_added() -> None:
    rgb, alpha = synthetic_city()
    alpha_sums: list[int] = []
    for style in ("photo_1", "photo_2", "photo_3", "photo_4"):
        engine = LockKeyVideoEngine(
            rgb,
            alpha,
            (90, 130, 480, 300),
            VideoOptions(
                strip_count=8,
                duration=3.0,
                fps=10,
                width=640,
                height=360,
                handle_style=style,
            ),
        )
        key = engine.scene.key.image
        opaque = key[..., 3] > 160
        assert np.all(np.any(key[..., :3][opaque] > 0, axis=1))
        alpha_sums.append(int(key[..., 3].sum()))
    assert len(set(alpha_sums)) == 4
