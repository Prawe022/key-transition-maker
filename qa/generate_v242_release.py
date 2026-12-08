from __future__ import annotations

import cv2
import numpy as np

from skycut.app import _aspect_preserving_size
from skycut.video_engine import (
    KEY_TEMPLATES,
    LockKeyVideoEngine,
    VideoOptions,
)


INPUT_PATH = "qa/input_reference/input.png"
ALPHA_PATH = "qa/generated/v240_automatic_alpha.png"
SELECTION = (380, 390, 1120, 620)

rgb = cv2.cvtColor(cv2.imread(INPUT_PATH), cv2.COLOR_BGR2RGB)
alpha = cv2.imread(ALPHA_PATH, cv2.IMREAD_GRAYSCALE)
source_h, source_w = rgb.shape[:2]


class PreviousHandleEngine(LockKeyVideoEngine):
    HANDLE_HEIGHT_RATIO = 2.05
    HANDLE_MAX_HEIGHT_RATIO = 0.44
    HANDLE_WIDTH_RATIO = 0.23


def make_engine(
    short_edge: int,
    style: str,
    engine_type: type[LockKeyVideoEngine] = LockKeyVideoEngine,
) -> LockKeyVideoEngine:
    width, height = _aspect_preserving_size(source_w, source_h, short_edge)
    return engine_type(
        rgb,
        alpha,
        SELECTION,
        VideoOptions(
            strip_count=12,
            duration=9.0,
            fps=30,
            width=width,
            height=height,
            handle_style=style,
        ),
    )


def inserted_frame(engine: LockKeyVideoEngine) -> np.ndarray:
    proof_time = engine._entry_times()[1] - 1 / engine.options.fps
    return cv2.cvtColor(engine.render_frame(proof_time), cv2.COLOR_RGB2BGR)


def crop_handle(
    engine: LockKeyVideoEngine,
    frame: np.ndarray,
) -> np.ndarray:
    _, _, x2, y2 = engine.scene.roi
    key_top = round(float(engine.scene.key_upper_profile_y[-1]))
    crop = frame[
        max(0, key_top - 75) : min(engine.options.height, y2 + 90),
        max(0, x2 - 130) : engine.options.width,
    ]
    return cv2.resize(crop, (960, 430), interpolation=cv2.INTER_CUBIC)


old_engine = make_engine(540, "photo_4", PreviousHandleEngine)
new_engine = make_engine(540, "photo_4")
comparison: list[np.ndarray] = []
for engine, label in (
    (old_engine, "v2.4.1  PREVIOUS HANDLE"),
    (new_engine, "v2.4.2  HANDLE +6%"),
):
    panel = crop_handle(engine, inserted_frame(engine))
    cv2.rectangle(panel, (0, 0), (960, 58), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        label,
        (22, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.86,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    comparison.append(panel)
cv2.imwrite(
    "qa/generated/v242_handle_size_comparison.png",
    np.vstack(comparison),
)

style_panels: list[np.ndarray] = []
for style, _, _ in KEY_TEMPLATES:
    engine = make_engine(540, style)
    panel = crop_handle(engine, inserted_frame(engine))
    cv2.rectangle(panel, (0, 0), (960, 58), (6, 10, 18), thickness=-1)
    cv2.putText(
        panel,
        f"{style.upper()}  ENLARGED PROPORTIONAL HANDLE",
        (22, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    style_panels.append(panel)

cv2.imwrite(
    "qa/generated/v242_larger_handle_styles.png",
    np.vstack(
        (
            np.hstack(style_panels[:2]),
            np.hstack(style_panels[2:]),
        )
    ),
)

for style, _, _ in KEY_TEMPLATES:
    engine = make_engine(540, style)
    _, _, x2, _ = engine.scene.roi
    join_upper_y = round(float(engine.scene.key_upper_profile_y[-1]))
    join_lower_y = round(float(engine.scene.key_profile_y[-1]))
    handle = engine._handle_mask(
        (engine.options.height, engine.options.width),
        x2,
        join_upper_y,
        join_lower_y,
        style,
    )
    yy, xx = np.where(handle > 96)
    print(
        style,
        "handle_bbox",
        (int(xx.max() - xx.min() + 1), int(yy.max() - yy.min() + 1)),
    )

release_engine = make_engine(1080, "photo_4")
print(
    "release_size",
    (release_engine.options.width, release_engine.options.height),
)
release_engine.write_video(
    "qa/generated/v242_release_sample_larger_handle_1080p.mp4",
    lambda value: print(value, end=" ", flush=True)
    if value % 10 == 0
    else None,
)
print()
