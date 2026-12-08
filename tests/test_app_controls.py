from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from skycut.app import MainWindow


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
