from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication

from skycut.app import (
    AUTO_SKY_FEATHER,
    AUTO_SKY_SENSITIVITY,
    MainWindow,
)


app = QApplication(sys.argv)
window = MainWindow()
window.resize(1440, 900)
window.show()
window.load_path(Path("qa/input_reference/input.png"))

deadline = time.monotonic() + 45.0
while window._thread is not None and time.monotonic() < deadline:
    app.processEvents()
    time.sleep(0.02)
app.processEvents()

if window.result_alpha is None:
    raise RuntimeError("automatic sky removal did not produce a result")
if window.selection_role != "building":
    raise RuntimeError(f"unexpected selection role: {window.selection_role}")

window.canvas.set_selection((380, 390, 1120, 620))
app.processEvents()
window.grab().save("qa/generated/v240_auto_transition_ui.png")
cv2.imwrite(
    "qa/generated/v240_automatic_alpha.png",
    window.result_alpha,
)

removed_percent = float(window.result_mask.mean() / 255.0 * 100.0)
print("sensitivity", AUTO_SKY_SENSITIVITY)
print("feather", AUTO_SKY_FEATHER)
print("selection_role_after_processing", window.selection_role)
print("removed_percent", round(removed_percent, 3))
print(
    "removed_controls",
    all(
        not hasattr(window, name)
        for name in (
            "clear_selection_button",
            "sens_slider",
            "feather_slider",
            "process_button",
            "view_group",
            "undo_button",
            "reset_button",
            "export_button",
        )
    ),
)

window.close()
app.processEvents()
