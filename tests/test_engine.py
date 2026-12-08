from __future__ import annotations

import cv2
import numpy as np

from skycut.engine import ProcessOptions, SkySegmentationEngine


def synthetic_landscape() -> np.ndarray:
    height, width = 360, 640
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(230):
        t = y / 229
        image[y, :, :] = (
            int(75 + 80 * t),
            int(155 + 45 * t),
            int(235 - 10 * t),
        )
    image[230:, :, :] = (48, 105, 47)
    cv2.ellipse(image, (205, 92), (92, 28), 0, 0, 360, (235, 239, 241), -1)
    cv2.rectangle(image, (455, 145), (520, 315), (92, 78, 68), -1)
    return image


def test_fallback_removes_selected_connected_sky() -> None:
    image = synthetic_landscape()
    engine = SkySegmentationEngine(model_path="definitely-missing.onnx")
    alpha, mask, info = engine.process(
        image,
        (40, 25, 380, 175),
        ProcessOptions(sensitivity=68, feather=0, mode="connected"),
    )
    assert alpha.shape == image.shape[:2]
    assert mask.shape == image.shape[:2]
    assert info["backend"] == "智能颜色回退"
    assert np.mean(alpha[:120]) < 100
    assert np.mean(alpha[280:]) > 220


def test_selection_mode_never_removes_outside_box() -> None:
    image = synthetic_landscape()
    engine = SkySegmentationEngine(model_path="definitely-missing.onnx")
    selection = (60, 30, 300, 150)
    alpha, _, _ = engine.process(
        image,
        selection,
        ProcessOptions(sensitivity=80, feather=0, mode="selection"),
    )
    x1, y1, x2, y2 = selection
    outside = np.ones(alpha.shape, dtype=bool)
    outside[y1:y2, x1:x2] = False
    assert np.all(alpha[outside] == 255)


def test_rejects_tiny_selection() -> None:
    image = synthetic_landscape()
    engine = SkySegmentationEngine(model_path="definitely-missing.onnx")
    try:
        engine.process(image, (1, 1, 2, 2), ProcessOptions())
    except ValueError as exc:
        assert "太小" in str(exc)
    else:
        raise AssertionError("tiny selection should fail")
