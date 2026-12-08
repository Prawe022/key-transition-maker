from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .canvas import ImageCanvas
from .engine import ProcessOptions, SkySegmentationEngine, resource_path


IMAGE_FILTER = "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)"


class ProcessWorker(QObject):
    finished = Signal(object, object, object)
    failed = Signal(str)

    def __init__(
        self,
        engine: SkySegmentationEngine,
        rgb: np.ndarray,
        selection: tuple[int, int, int, int],
        options: ProcessOptions,
    ) -> None:
        super().__init__()
        self.engine = engine
        self.rgb = rgb
        self.selection = selection
        self.options = options

    @Slot()
    def run(self) -> None:
        try:
            alpha, mask, info = self.engine.process(
                self.rgb, self.selection, self.options
            )
            self.finished.emit(alpha, mask, info)
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=2)}")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"天空橡皮擦  {__version__}")
        self.resize(1280, 820)
        self.setMinimumSize(980, 650)
        self.setAcceptDrops(True)

        self.engine = SkySegmentationEngine()
        self.current_path: Path | None = None
        self.rgb: np.ndarray | None = None
        self.original_alpha: np.ndarray | None = None
        self.result_alpha: np.ndarray | None = None
        self.result_mask: np.ndarray | None = None
        self.history: list[tuple[np.ndarray, np.ndarray]] = []
        self._thread: QThread | None = None
        self._worker: ProcessWorker | None = None

        self.canvas = ImageCanvas()
        self.canvas.selection_changed.connect(self._selection_changed)
        sidebar = self._build_sidebar()

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sidebar)
        layout.addWidget(self.canvas, 1)
        self.setCentralWidget(root)

        status = QStatusBar()
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)
        self.statusBar().showMessage("就绪 · 请打开或拖入一张照片")
        self._setup_actions()
        self._set_loaded_state(False)
        self._apply_style()

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(24, 18, 24, 14)
        layout.setSpacing(8)

        title = QLabel("天空橡皮擦")
        title.setObjectName("title")
        subtitle = QLabel("框一下，天空就消失")
        subtitle.setObjectName("subtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(10)

        self.open_button = QPushButton("打开照片")
        self.open_button.setObjectName("primary")
        self.open_button.clicked.connect(self.open_image)
        layout.addWidget(self.open_button)

        self.file_label = QLabel("尚未载入图片")
        self.file_label.setObjectName("fileLabel")
        self.file_label.setWordWrap(True)
        layout.addWidget(self.file_label)
        layout.addSpacing(10)

        step1 = QLabel("1  用鼠标框选一块天空")
        step1.setObjectName("sectionTitle")
        layout.addWidget(step1)
        hint = QLabel("框内可以带少量建筑或树枝，AI 会沿天际线自动识别。")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.clear_selection_button = QPushButton("清除框选")
        self.clear_selection_button.clicked.connect(self.canvas.clear_selection)
        layout.addWidget(self.clear_selection_button)

        step2 = QLabel("2  调整抠除效果")
        step2.setObjectName("sectionTitle")
        layout.addWidget(step2)

        mode_label = QLabel("处理范围")
        mode_label.setObjectName("controlLabel")
        layout.addWidget(mode_label)
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("扩展至相连天空（推荐）", "connected")
        self.mode_combo.addItem("仅处理框选范围", "selection")
        layout.addWidget(self.mode_combo)

        sens_row = QHBoxLayout()
        sens_label = QLabel("识别灵敏度")
        sens_label.setObjectName("controlLabel")
        self.sens_value = QLabel("55")
        self.sens_value.setObjectName("valuePill")
        sens_row.addWidget(sens_label)
        sens_row.addStretch()
        sens_row.addWidget(self.sens_value)
        layout.addLayout(sens_row)
        self.sens_slider = QSlider(Qt.Orientation.Horizontal)
        self.sens_slider.setRange(0, 100)
        self.sens_slider.setValue(55)
        self.sens_slider.valueChanged.connect(
            lambda value: self.sens_value.setText(str(value))
        )
        layout.addWidget(self.sens_slider)

        feather_row = QHBoxLayout()
        feather_label = QLabel("边缘羽化")
        feather_label.setObjectName("controlLabel")
        self.feather_value = QLabel("3 px")
        self.feather_value.setObjectName("valuePill")
        feather_row.addWidget(feather_label)
        feather_row.addStretch()
        feather_row.addWidget(self.feather_value)
        layout.addLayout(feather_row)
        self.feather_slider = QSlider(Qt.Orientation.Horizontal)
        self.feather_slider.setRange(0, 20)
        self.feather_slider.setValue(3)
        self.feather_slider.valueChanged.connect(
            lambda value: self.feather_value.setText(f"{value} px")
        )
        layout.addWidget(self.feather_slider)

        self.process_button = QPushButton("开始抠除天空")
        self.process_button.setObjectName("accent")
        self.process_button.clicked.connect(self.process_image)
        layout.addWidget(self.process_button)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.hide()
        layout.addWidget(self.progress)

        view_label = QLabel("预览")
        view_label.setObjectName("sectionTitle")
        layout.addWidget(view_label)
        view_row = QHBoxLayout()
        view_row.setSpacing(6)
        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        for text, mode in (("结果", "result"), ("原图", "original"), ("蒙版", "mask")):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setProperty("viewMode", True)
            if mode == "result":
                button.setChecked(True)
            button.clicked.connect(lambda checked=False, m=mode: self.canvas.set_view_mode(m))
            self.view_group.addButton(button)
            view_row.addWidget(button)
        layout.addLayout(view_row)

        action_row = QHBoxLayout()
        self.undo_button = QPushButton("撤销")
        self.undo_button.clicked.connect(self.undo)
        self.reset_button = QPushButton("重置")
        self.reset_button.clicked.connect(self.reset_result)
        action_row.addWidget(self.undo_button)
        action_row.addWidget(self.reset_button)
        layout.addLayout(action_row)

        layout.addStretch(1)

        self.backend_label = QLabel(
            "● AI 离线运行" if self.engine.model_available else "● 智能颜色模式"
        )
        self.backend_label.setObjectName("backend")
        layout.addWidget(self.backend_label)
        self.export_button = QPushButton("导出透明 PNG")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self.export_image)
        layout.addWidget(self.export_button)

        scroll = QScrollArea()
        scroll.setObjectName("sidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(310)
        scroll.setWidget(sidebar)
        return scroll

    def _setup_actions(self) -> None:
        actions = [
            ("open", QKeySequence.StandardKey.Open, self.open_image),
            ("save", QKeySequence.StandardKey.Save, self.export_image),
            ("undo", QKeySequence.StandardKey.Undo, self.undo),
        ]
        for name, shortcut, callback in actions:
            action = QAction(name, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            self.addAction(action)
        reset_action = QAction("reset", self)
        reset_action.setShortcut(QKeySequence("Ctrl+R"))
        reset_action.triggered.connect(self.reset_result)
        self.addAction(reset_action)

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #111827; color: #e5e7eb; font-family: "Microsoft YaHei UI"; font-size: 13px; }
            QFrame#sidebar { background: #0b1220; }
            QScrollArea#sidebarScroll { background: #0b1220; border: none; border-right: 1px solid #243044; }
            QScrollBar:vertical { background: #0b1220; width: 8px; margin: 0; }
            QScrollBar::handle:vertical { background: #334155; min-height: 24px; border-radius: 4px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QLabel#title { font-size: 25px; font-weight: 700; color: #f8fafc; }
            QLabel#subtitle { color: #7dd3fc; font-size: 13px; }
            QLabel#fileLabel { color: #94a3b8; padding: 4px 2px; }
            QLabel#sectionTitle { color: #f1f5f9; font-weight: 650; margin-top: 8px; }
            QLabel#controlLabel { color: #cbd5e1; font-size: 12px; }
            QLabel#hint { color: #8291a8; font-size: 11px; line-height: 1.5; }
            QLabel#valuePill { color: #7dd3fc; background: #132c3d; border-radius: 9px; padding: 2px 8px; font-size: 11px; }
            QLabel#backend { color: #86efac; font-size: 11px; padding: 4px; }
            QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 9px 12px; color: #e2e8f0; }
            QPushButton:hover { background: #27364c; border-color: #475569; }
            QPushButton:pressed { background: #172033; }
            QPushButton:disabled { color: #526075; background: #151e2c; border-color: #263144; }
            QPushButton#primary { background: #e2e8f0; color: #0f172a; border: none; font-weight: 650; padding: 11px; }
            QPushButton#primary:hover { background: #f8fafc; }
            QPushButton#accent { background: #0284c7; color: white; border: 1px solid #0ea5e9; font-weight: 700; padding: 9px 12px; }
            QPushButton#accent:hover { background: #0395df; }
            QPushButton[viewMode="true"] { padding: 7px 8px; }
            QPushButton[viewMode="true"]:checked { background: #0c4a6e; border-color: #38bdf8; color: #e0f2fe; }
            QComboBox { background: #172033; border: 1px solid #334155; border-radius: 7px; padding: 8px; color: #e2e8f0; }
            QComboBox::drop-down { border: none; width: 24px; }
            QComboBox QAbstractItemView { background: #172033; selection-background-color: #075985; color: #e2e8f0; }
            QSlider::groove:horizontal { height: 5px; background: #263449; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #0ea5e9; border-radius: 2px; }
            QSlider::handle:horizontal { background: #f0f9ff; border: 2px solid #0ea5e9; width: 15px; margin: -6px 0; border-radius: 8px; }
            QProgressBar { border: none; background: #1e293b; }
            QProgressBar::chunk { background: #38bdf8; }
            QStatusBar { background: #0b1220; color: #94a3b8; border-top: 1px solid #243044; }
            """
        )

    def _set_loaded_state(self, loaded: bool) -> None:
        for widget in (
            self.clear_selection_button,
            self.process_button,
            self.mode_combo,
            self.sens_slider,
            self.feather_slider,
            self.reset_button,
        ):
            widget.setEnabled(loaded)
        self.export_button.setEnabled(loaded and self.result_alpha is not None)
        self.undo_button.setEnabled(bool(self.history))

    @Slot()
    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开照片", "", IMAGE_FILTER)
        if path:
            self.load_path(Path(path))

    def load_path(self, path: Path) -> None:
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
            self.rgb = np.ascontiguousarray(rgba[..., :3])
            self.original_alpha = np.ascontiguousarray(rgba[..., 3])
            self.current_path = path
            self.result_alpha = None
            self.result_mask = None
            self.history.clear()
            self.canvas.set_image(self.rgb)
            self.file_label.setText(f"{path.name}\n{self.rgb.shape[1]} × {self.rgb.shape[0]} px")
            self.statusBar().showMessage("请在图片上拖动鼠标，框选一块天空")
            self._set_loaded_state(True)
        except Exception as exc:
            QMessageBox.critical(self, "无法打开图片", f"{path}\n\n{exc}")

    @Slot(object)
    def _selection_changed(self, selection) -> None:
        if selection is None:
            self.statusBar().showMessage("框选已清除，请重新框选天空")
            return
        x1, y1, x2, y2 = selection
        self.statusBar().showMessage(
            f"已框选 {x2 - x1} × {y2 - y1} px · 可以开始抠除"
        )

    @Slot()
    def process_image(self) -> None:
        if self.rgb is None:
            return
        if self.canvas.selection is None:
            QMessageBox.information(self, "先框选天空", "请在照片上拖动鼠标，框选一块天空。")
            return
        if self._thread is not None:
            return

        if self.result_alpha is not None and self.result_mask is not None:
            self.history.append((self.result_alpha.copy(), self.result_mask.copy()))
            self.history = self.history[-10:]

        options = ProcessOptions(
            sensitivity=self.sens_slider.value(),
            feather=self.feather_slider.value(),
            mode=str(self.mode_combo.currentData()),
        )
        self._thread = QThread(self)
        self._worker = ProcessWorker(
            self.engine, self.rgb.copy(), self.canvas.selection, options
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._process_finished)
        self._worker.failed.connect(self._process_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self.process_button.setEnabled(False)
        self.progress.show()
        self.statusBar().showMessage("正在识别天空，首次运行可能需要几秒…")
        self._thread.start()

    @Slot(object, object, object)
    def _process_finished(self, alpha, mask, info) -> None:
        if self.original_alpha is not None:
            alpha = np.minimum(alpha, self.original_alpha)
        self.result_alpha = np.ascontiguousarray(alpha)
        self.result_mask = np.ascontiguousarray(mask)
        self.canvas.set_result(self.result_alpha, self.result_mask)
        self.canvas.set_view_mode("result")
        buttons = self.view_group.buttons()
        if buttons:
            buttons[0].setChecked(True)
        self.backend_label.setText(f"● {info['backend']}")
        self.statusBar().showMessage(
            f"完成 · 已抠除约 {info['removed_percent']:.1f}% 画面，可调整参数后再次处理"
        )
        self.export_button.setEnabled(True)
        self.undo_button.setEnabled(bool(self.history))

    @Slot(str)
    def _process_failed(self, message: str) -> None:
        if self.history and self.result_alpha is not None:
            self.history.pop()
        QMessageBox.critical(self, "处理失败", message)
        self.statusBar().showMessage("处理失败，请调整框选后重试")

    @Slot()
    def _cleanup_thread(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
        if self._thread is not None:
            self._thread.deleteLater()
        self._worker = None
        self._thread = None
        self.progress.hide()
        self.process_button.setEnabled(self.rgb is not None)

    @Slot()
    def undo(self) -> None:
        if not self.history:
            return
        self.result_alpha, self.result_mask = self.history.pop()
        self.canvas.set_result(self.result_alpha, self.result_mask)
        self.export_button.setEnabled(True)
        self.undo_button.setEnabled(bool(self.history))
        self.statusBar().showMessage("已撤销上一次处理")

    @Slot()
    def reset_result(self) -> None:
        if self.rgb is None:
            return
        if self.result_alpha is not None and self.result_mask is not None:
            self.history.append((self.result_alpha.copy(), self.result_mask.copy()))
        self.result_alpha = None
        self.result_mask = None
        self.canvas.clear_result()
        self.canvas.set_view_mode("result")
        self.export_button.setEnabled(False)
        self.undo_button.setEnabled(bool(self.history))
        self.statusBar().showMessage("结果已重置，原图未受影响")

    @Slot()
    def export_image(self) -> None:
        if self.rgb is None or self.result_alpha is None:
            return
        if self.current_path:
            suggested = self.current_path.with_name(
                f"{self.current_path.stem}_无天空.png"
            )
        else:
            suggested = Path("无天空.png")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出透明 PNG", str(suggested), "PNG 图片 (*.png)"
        )
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            rgba = np.dstack((self.rgb, self.result_alpha))
            Image.fromarray(rgba, "RGBA").save(path, format="PNG", compress_level=6)
            self.statusBar().showMessage(f"已导出：{path}")
            QMessageBox.information(self, "导出完成", f"透明 PNG 已保存到：\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            suffixes = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
            if any(Path(url.toLocalFile()).suffix.lower() in suffixes for url in event.mimeData().urls()):
                event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = Path(url.toLocalFile())
            if path.is_file():
                self.load_path(path)
                event.acceptProposedAction()
                break

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._thread is not None and self._thread.isRunning():
            QMessageBox.information(self, "正在处理", "请等待当前天空识别完成后再关闭。")
            event.ignore()
            return
        event.accept()


def run() -> int:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "OpenAI.SkyCutout.1"
            )
        except Exception:
            pass
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication(sys.argv)
    app.setApplicationName("天空橡皮擦")
    app.setOrganizationName("SkyCutout")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    icon_path = resource_path("assets/app.ico")
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.show()
    return app.exec()
