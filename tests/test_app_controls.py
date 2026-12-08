from __future__ import annotations

import os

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
    window.close()
    app.processEvents()
