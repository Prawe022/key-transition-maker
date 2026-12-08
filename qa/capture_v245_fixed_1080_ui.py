from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import Mock

from PySide6.QtWidgets import QApplication

from skycut.app import DEFAULT_VIDEO_SHORT_EDGE, MainWindow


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

window.canvas.set_selection((380, 390, 1120, 620))
app.processEvents()

before = window.handle_style_combo.currentIndex()
wheel_event = Mock()
window.handle_style_combo.wheelEvent(wheel_event)
after = window.handle_style_combo.currentIndex()
assert before == after
wheel_event.ignore.assert_called_once_with()
assert not hasattr(window, "resolution_combo")
assert DEFAULT_VIDEO_SHORT_EDGE == 1080

window.grab().save("qa/generated/v245_fixed_1080_click_only_ui.png")
print("resolution_control_removed", not hasattr(window, "resolution_combo"))
print("default_short_edge", DEFAULT_VIDEO_SHORT_EDGE)
print("handle_index_before_wheel", before)
print("handle_index_after_wheel", after)

window.close()
app.processEvents()
