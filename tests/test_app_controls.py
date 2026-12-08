from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from skycut.app import (
    AUTO_SKY_FEATHER,
    AUTO_SKY_SENSITIVITY,
    DEFAULT_VIDEO_SHORT_EDGE,
    MainWindow,
    _aspect_preserving_size,
    _automatic_sky_request,
)


def test_v2_controls_are_present_and_obsolete_controls_are_removed() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.windowTitle().startswith("钥匙转场制作")
    assert not hasattr(window, "mode_combo")
    assert not hasattr(window, "border_spin")
    assert not hasattr(window, "clear_selection_button")
    assert not hasattr(window, "sens_slider")
    assert not hasattr(window, "feather_slider")
    assert not hasattr(window, "process_button")
    assert not hasattr(window, "view_group")
    assert not hasattr(window, "undo_button")
    assert not hasattr(window, "reset_button")
    assert not hasattr(window, "export_button")
    assert AUTO_SKY_SENSITIVITY == 100
    assert AUTO_SKY_FEATHER == 0
    assert window.handle_style_combo.count() == 4
    assert window.key_width_scale_spin.value() == 100.0
    assert window.handle_size_scale_spin.value() == 100.0
    assert window.key_shape_preview_label.pixmap() is not None
    assert "锁芯示意图" in window.lock_preview_label.text()
    assert window.preview_video_button.text() == "预览转场效果（不导出）"
    assert not hasattr(window, "resolution_combo")
    assert DEFAULT_VIDEO_SHORT_EDGE == 1080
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


def test_handle_style_ignores_mouse_wheel() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.handle_style_combo.setCurrentIndex(0)
    wheel_event = Mock()
    window.handle_style_combo.wheelEvent(wheel_event)
    assert window.handle_style_combo.currentIndex() == 0
    wheel_event.ignore.assert_called_once_with()
    window.close()
    app.processEvents()


def test_key_size_controls_ignore_wheel_and_refresh_preview() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    key_event = Mock()
    handle_event = Mock()
    window.key_width_scale_spin.wheelEvent(key_event)
    window.handle_size_scale_spin.wheelEvent(handle_event)
    assert window.key_width_scale_spin.value() == 100.0
    assert window.handle_size_scale_spin.value() == 100.0
    key_event.ignore.assert_called_once_with()
    handle_event.ignore.assert_called_once_with()
    window.close()
    app.processEvents()


def test_loading_a_photo_starts_automatic_sky_removal(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    image_path = tmp_path / "city.png"
    Image.new("RGB", (320, 180), (120, 180, 230)).save(image_path)
    window = MainWindow()
    with patch.object(window, "process_image") as process_image:
        window.load_path(image_path)
    process_image.assert_called_once_with()
    assert window.selection_role == "processing"
    assert window.canvas.selection is None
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


def test_automatic_sky_request_uses_fixed_parameters_and_top_band() -> None:
    selection, options = _automatic_sky_request(1000, 500)
    assert selection == (0, 0, 1000, 140)
    assert options.sensitivity == 100
    assert options.feather == 0
    assert options.mode == "connected"
