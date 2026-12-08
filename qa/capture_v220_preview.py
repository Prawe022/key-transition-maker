from __future__ import annotations

import sys
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication

from skycut.app import MainWindow, VideoPreviewDialog
from skycut.video_engine import LockKeyVideoEngine, VideoOptions


app = QApplication(sys.argv)
window = MainWindow()
window.resize(1440, 900)
window.load_path(Path("qa/input_reference/input.png"))
cutout = cv2.imread("qa/generated/cutout.png", cv2.IMREAD_UNCHANGED)
window.result_alpha = cutout[:, :, 3]
window.result_mask = 255 - window.result_alpha
window.canvas.set_result(window.result_alpha, window.result_mask)
window._set_loaded_state(True)
window.select_building_region()
window.canvas.set_selection((380, 390, 1120, 620))
window.show()
app.processEvents()

engine = LockKeyVideoEngine(
    window.rgb,
    window.result_alpha,
    window.canvas.selection,
    VideoOptions(
        strip_count=12,
        duration=9.0,
        fps=24,
        width=960,
        height=540,
        handle_style="photo_4",
    ),
)
dialog = VideoPreviewDialog(engine, window)
dialog.timer.stop()
dialog.play_button.setText("继续")
dialog.resize(980, 640)
dialog.show()
app.processEvents()
dialog._show_frame(round(4.8 * dialog.fps))
app.processEvents()
dialog.grab().save("qa/generated/v220_no_export_preview.png")
dialog.close()
window.close()
