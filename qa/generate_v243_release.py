from __future__ import annotations

import cv2

from skycut.app import _aspect_preserving_size
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


INPUT_PATH = "qa/input_reference/input.png"
ALPHA_PATH = "qa/generated/v240_automatic_alpha.png"
CASES = (
    ("SHORT LOCK", (650, 390, 1020, 620)),
    ("MEDIUM LOCK", (380, 390, 1120, 620)),
    ("LONG LOCK", (180, 390, 1320, 620)),
)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(ALPHA_PATH, cv2.IMREAD_GRAYSCALE)
source_h, source_w = rgb.shape[:2]


def make_engine(
    selection: tuple[int, int, int, int],
    short_edge: int,
) -> LockKeyVideoEngine:
    width, height = _aspect_preserving_size(source_w, source_h, short_edge)
    return LockKeyVideoEngine(
        rgb,
        alpha,
        selection,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=width,
            height=height,
            handle_style="photo_4",
        ),
    )


panels: list = []
for label, selection in CASES:
    engine = make_engine(selection, 540)
    proof_time = engine._entry_times()[1] - 1 / engine.options.fps
    frame = cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)
    _, _, _, y2 = engine.scene.roi
    crop = frame[
        max(0, engine.scene.rail.y - 55) : min(engine.options.height, y2 + 70),
        :,
    ]
    panel = cv2.resize(crop, (1200, 360), interpolation=cv2.INTER_CUBIC)
    lock_length = engine.scene.roi[2] - engine.scene.roi[0]
    handle_scale = engine._handle_scale(engine.options.width, lock_length)
    cv2.rectangle(panel, (0, 0), (1200, 58), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        (
            f"{label}  |  HANDLE {handle_scale * 100:.0f}%"
            f"  |  KEY WIDTH {engine.scene.key_top_margin}px"
        ),
        (22, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    panels.append(panel)
    print(
        label,
        {
            "lock_length": lock_length,
            "handle_scale": round(handle_scale, 4),
            "key_top_margin": engine.scene.key_top_margin,
        },
    )

cv2.imwrite(
    "qa/generated/v243_handle_follows_lock_length.png",
    cv2.vconcat(panels),
)

release_engine = make_engine(CASES[-1][1], 1080)
print(
    "release_size",
    (release_engine.options.width, release_engine.options.height),
)
print(
    "release_handle_scale",
    release_engine._handle_scale(
        release_engine.options.width,
        release_engine.scene.roi[2] - release_engine.scene.roi[0],
    ),
)
release_engine.write_video(
    "qa/generated/v243_release_sample_long_lock_larger_handle_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
