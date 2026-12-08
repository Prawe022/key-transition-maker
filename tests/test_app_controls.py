from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from skycut.app import MainWindow, _aspect_preserving_size


def test_v2_controls_are_present_and_obsolete_controls_are_removed() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.windowTitle().startswith("钥匙转场制作")
    assert not hasattr(window, "mode_combo")
    assert not hasattr(window, "border_spin")
    assert window.reset_button.text() == "撤回抠图 · 恢复原图"
    assert window.handle_style_combo.count() == 4
    assert window.key_shape_preview_label.pixmap() is not None
    assert "锁芯示意图" in window.lock_preview_label.text()
    assert window.preview_video_button.text() == "预览转场效果（不导出）"
    assert window.resolution_combo.currentData() == 1080
    assert "保持原图比例" in window.resolution_combo.currentText()
    assert window.video_progress_panel.parentWidget() is window.canvas.parentWidget()
    assert window.video_progress_panel.isHidden()
    with patch(
        "skycut.app.QProcess.startDetached",
        return_value=(True, 123),
    ) as start_detached:
        window._open_output_location("C:\\Temp\\钥匙转场.mp4")
    start_detached.assert_called_once()
    assert start_detached.call_args.args[0] == "explorer.exe"
    assert start_detached.call_args.args[1][0] == "/select,"
    window.close()
    app.processEvents()


def test_video_size_preserves_landscape_portrait_and_square_ratio() -> None:
    landscape = _aspect_preserving_size(1516, 850, 1080)
    portrait = _aspect_preserving_size(850, 1516, 1080)
    square = _aspect_preserving_size(2048, 2048, 1080)
    assert landscape == (1926, 1080)
    assert portrait == (1080, 1926)
    assert square == (1080, 1080)
    assert abs(landscape[0] / landscape[1] - 1516 / 850) < 0.001
    assert abs(portrait[0] / portrait[1] - 850 / 1516) < 0.001
