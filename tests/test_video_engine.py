from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from skycut.video_engine import KEY_TEMPLATES, LockKeyVideoEngine, VideoOptions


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
    assert 0.20 * 360 < engine.scene.key.image.shape[0] < 0.52 * 360
    assert float(np.ptp(engine.scene.key_upper_profile_y)) == 0.0
    assert (
        engine.scene.pin_rest_y - engine.scene.key_upper_profile_y[0]
        == engine.scene.key_top_margin
    )
    assert engine.scene.key_top_margin == round(
        engine.options.height
        * engine._key_margin_ratio(engine.scene.lock_width_ratio)
    )
    rail_bottom = engine.scene.rail.y + engine.scene.rail.image.shape[0]
    assert engine.scene.pin_rest_y - rail_bottom == engine.scene.rail_clearance
    assert engine.scene.rail_clearance == engine.scene.key_top_margin
    assert rail_bottom == engine.scene.key_upper_profile_y[0]
    assert all(frame >= 0 for frame in engine.pin_trigger_frames)
    assert engine.pin_trigger_frames == sorted(
        engine.pin_trigger_frames, reverse=True
    )
    assert float(np.ptp(engine.pin_positions, axis=0).max()) > 10.0
    rightmost_index = max(
        range(len(engine.scene.pins)),
        key=lambda index: engine.scene.pins[index].contact_x,
    )
    visible_motion = np.flatnonzero(
        np.abs(
            engine.pin_positions[:, rightmost_index]
            - engine.scene.pin_rest_y
        )
        >= 0.5
    )
    assert visible_motion.size
    insertion_start, impact_start, reveal_start = engine._audio_times()
    assert insertion_start == visible_motion[0] / engine.options.fps
    assert insertion_start > engine._entry_times()[0]
    assert impact_start == engine._entry_times()[1]
    assert reveal_start > impact_start

    source_tops = np.array(
        [pin.source_top for pin in engine.scene.pins],
        dtype=np.float32,
    )
    profile_targets = np.array(
        [
            engine.scene.key_profile_y[
                pin.contact_x - engine.scene.roi[0]
            ]
            - pin.contact_offset_y
            for pin in engine.scene.pins
        ],
        dtype=np.float32,
    )
    assert np.array_equal(profile_targets, source_tops)

    last_mechanism_frame = round(
        (engine._entry_times()[1] - 1 / engine.options.fps)
        * engine.options.fps
    )
    assert np.max(
        np.abs(
            engine.pin_positions[last_mechanism_frame] - source_tops
        )
    ) < 0.51

    key = engine.scene.key
    original_key_pixels = engine.scene.original[
        key.y : key.y + key.image.shape[0],
        key.x : key.x + key.image.shape[1],
    ]
    assert np.array_equal(key.image[..., :3], original_key_pixels)
    for pin in engine.scene.pins:
        original_pin_pixels = engine.scene.original[
            pin.source_top : pin.source_top + pin.image.shape[0],
            pin.x : pin.x + pin.image.shape[1],
        ]
        assert np.array_equal(pin.image[..., :3], original_pin_pixels)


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

        _, _, roi_right, _ = engine.scene.roi
        join_upper_y = round(float(engine.scene.key_upper_profile_y[-1]))
        join_lower_y = round(float(engine.scene.key_profile_y[-1]))
        handle = engine._handle_mask(
            (engine.options.height, engine.options.width),
            roi_right,
            join_upper_y,
            join_lower_y,
            style,
        )
        yy = np.flatnonzero(np.any(handle > 96, axis=1))
        blade_height = join_lower_y - join_upper_y
        assert yy[-1] - yy[0] >= blade_height * 1.55

        join_x = roi_right - engine.scene.key.x
        join_y = (
            round((join_upper_y + join_lower_y) * 0.5)
            - engine.scene.key.y
        )
        overlap = max(12, round(engine.options.width * 0.012))
        neck = key[
            join_y - 2 : join_y + 3,
            join_x - overlap : join_x + overlap,
            3,
        ]
        assert neck.size
        assert np.all(neck > 200)
    assert len(set(alpha_sums)) == 4


def test_key_top_and_rail_spacing_scale_with_output_resolution() -> None:
    rgb, alpha = synthetic_city()
    engines = [
        LockKeyVideoEngine(
            rgb,
            alpha,
            (90, 130, 480, 300),
            VideoOptions(
                strip_count=8,
                duration=1.0,
                fps=5,
                width=width,
                height=height,
                handle_style="photo_1",
            ),
        )
        for width, height in ((320, 180), (640, 360))
    ]
    small, large = engines
    assert abs(large.scene.key_top_margin - 2 * small.scene.key_top_margin) <= 1
    assert abs(large.scene.rail_clearance - 2 * small.scene.rail_clearance) <= 1
    assert float(np.ptp(small.scene.key_upper_profile_y)) == 0.0
    assert float(np.ptp(large.scene.key_upper_profile_y)) == 0.0


def test_key_front_has_proportional_bevel_and_keeps_flat_upper_edge() -> None:
    rgb, alpha = synthetic_city()
    engines = [
        LockKeyVideoEngine(
            rgb,
            alpha,
            (90, 130, 480, 300),
            VideoOptions(
                strip_count=8,
                duration=1.0,
                fps=5,
                width=width,
                height=height,
                handle_style="photo_1",
            ),
        )
        for width, height in ((320, 180), (640, 360))
    ]

    measured_extensions: list[int] = []
    for engine in engines:
        key = engine.scene.key
        roi_left = engine.scene.roi[0]
        expected_tip_length = round(
            engine.options.width * engine.KEY_TIP_LENGTH_RATIO
        )
        measured_extension = roi_left - key.x
        measured_extensions.append(measured_extension)
        assert abs(measured_extension - expected_tip_length) <= 3

        upper_y = round(float(engine.scene.key_upper_profile_y[0]))
        profile_y = round(float(engine.scene.key_profile_y[0]))
        expected_tip_x = roi_left - expected_tip_length

        def alpha_at(global_x: int, global_y: int) -> int:
            local_x = global_x - key.x
            local_y = global_y - key.y
            if (
                local_x < 0
                or local_y < 0
                or local_x >= key.image.shape[1]
                or local_y >= key.image.shape[0]
            ):
                return 0
            return int(key.image[local_y, local_x, 3])

        # The old square front filled this top-left point.  The new bevel
        # leaves it transparent but keeps a solid short vertical face lower
        # down, while the shaft immediately behind it still has a flat top.
        assert alpha_at(expected_tip_x, upper_y) < 80
        assert alpha_at(
            expected_tip_x,
            round((upper_y + profile_y) * 0.5),
        ) > 160
        assert alpha_at(roi_left, upper_y + 1) > 160
        assert float(np.ptp(engine.scene.key_upper_profile_y)) == 0.0

    assert abs(measured_extensions[1] - 2 * measured_extensions[0]) <= 3


def test_handle_and_key_width_follow_selected_lock_to_photo_width_ratio() -> None:
    rgb, alpha = synthetic_city()
    selections = (
        (90, 130, 250, 300),
        (90, 130, 480, 300),
    )
    engines = [
        LockKeyVideoEngine(
            rgb,
            alpha,
            selection,
            VideoOptions(
                strip_count=8,
                duration=1.0,
                fps=5,
                width=640,
                height=360,
                handle_style="photo_4",
            ),
        )
        for selection in selections
    ]
    short_engine, long_engine = engines

    def opaque_size(mask: np.ndarray) -> tuple[int, int]:
        yy, xx = np.where(mask > 96)
        return int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)

    assert short_engine.scene.lock_width_ratio == (250 - 90) / rgb.shape[1]
    assert long_engine.scene.lock_width_ratio == (480 - 90) / rgb.shape[1]
    assert (
        short_engine.scene.key_top_margin
        == round(
            short_engine.options.height
            * short_engine._key_margin_ratio(
                short_engine.scene.lock_width_ratio
            )
        )
    )
    assert (
        long_engine.scene.key_top_margin
        == round(
            long_engine.options.height
            * long_engine._key_margin_ratio(
                long_engine.scene.lock_width_ratio
            )
        )
    )
    assert (
        long_engine.scene.key_top_margin
        > short_engine.scene.key_top_margin * 1.8
    )

    for style, _, _ in KEY_TEMPLATES:
        short_mask = short_engine._handle_mask(
            (short_engine.options.height, short_engine.options.width),
            short_engine.scene.roi[2],
            round(float(short_engine.scene.key_upper_profile_y[-1])),
            round(float(short_engine.scene.key_profile_y[-1])),
            style,
            lock_width_ratio=short_engine.scene.lock_width_ratio,
        )
        long_mask = long_engine._handle_mask(
            (long_engine.options.height, long_engine.options.width),
            long_engine.scene.roi[2],
            round(float(long_engine.scene.key_upper_profile_y[-1])),
            round(float(long_engine.scene.key_profile_y[-1])),
            style,
            lock_width_ratio=long_engine.scene.lock_width_ratio,
        )
        short_width, short_height = opaque_size(short_mask)
        long_width, long_height = opaque_size(long_mask)
        assert long_width > short_width * 1.45
        assert long_height > short_height * 1.45

        # The generated neck must change gradually around the blade/handle
        # junction instead of exposing the square step from the source photo.
        join_x = long_engine.scene.roi[2]
        band = long_mask[
            :,
            join_x - round(long_engine.options.width * 0.05)
            : join_x + round(long_engine.options.width * 0.05),
        ]
        tops: list[int] = []
        for column in range(band.shape[1]):
            yy = np.flatnonzero(band[:, column] > 96)
            if yy.size:
                tops.append(int(yy[0]))
        assert len(tops) >= 10
        assert np.max(np.abs(np.diff(tops))) <= 7

    assert float(np.ptp(long_engine.scene.key_upper_profile_y)) == 0.0
    x1, _, x2, _ = long_engine.scene.roi
    assert np.array_equal(
        long_engine.scene.key_profile_y,
        long_engine.scene.skyline[x1:x2],
    )

    # Pixel resolution alone must not change proportions when the selection
    # occupies the same percentage of the photo.
    masks: list[np.ndarray] = []
    for width, height in ((320, 180), (640, 360)):
        masks.append(
            long_engine._handle_mask(
                (height, width),
                round(width * 0.72),
                round(height * 0.34),
                round(height * 0.48),
                "photo_4",
                lock_width_ratio=0.30,
            )
        )
    small_width, small_height = opaque_size(masks[0])
    large_width, large_height = opaque_size(masks[1])
    relative_widths = (
        small_width / 320.0,
        large_width / 640.0,
    )
    relative_heights = (
        small_height / 180.0,
        large_height / 360.0,
    )
    assert abs(relative_widths[1] - relative_widths[0]) <= 0.025
    assert abs(relative_heights[1] - relative_heights[0]) <= 0.025
