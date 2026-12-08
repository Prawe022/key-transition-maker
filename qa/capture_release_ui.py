from __future__ import annotations

import sys
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication, QScrollArea

from skycut.app import MainWindow


app = QApplication(sys.argv)
window = MainWindow()
window.resize(1360, 860)
window.load_path(Path("qa/input_reference/input.png"))

cutout = cv2.imread("qa/generated/cutout.png", cv2.IMREAD_UNCHANGED)
alpha = cutout[:, :, 3]
window.result_alpha = alpha
window.result_mask = 255 - alpha
window.canvas.set_result(window.result_alpha, window.result_mask)
window._set_loaded_state(True)
window.select_building_region()
window.canvas.set_selection((380, 390, 1120, 620))

window.show()
app.processEvents()
scroll = window.findChild(QScrollArea, "sidebarScroll")
assert scroll is not None
scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
app.processEvents()
window.grab().save("qa/generated/release_ui.png")
window.close()
