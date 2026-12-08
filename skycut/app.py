from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QObject,
    QProcess,
    QThread,
    QTimer,
    Qt,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QDialog,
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
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .canvas import ImageCanvas
from .engine import ProcessOptions, SkySegmentationEngine, resource_path
from .video_engine import (
    KEY_TEMPLATES,
    LockKeyVideoEngine,
    VideoOptions,
    key_shape_thumbnail,
)


IMAGE_FILTER = "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff)"


def _aspect_preserving_size(
    image_width: int,
    image_height: int,
    short_edge: int,
) -> tuple[int, int]:
    """Return an even video size with the source aspect ratio.

    The selected quality controls the shorter side. Landscape images therefore
    use e.g. 1920-ish x 1080, while portrait images use 1080 x 1920-ish.
    Even dimensions keep the result compatible with yuv420p MP4 encoding.
    """

    if image_width <= 0 or image_height <= 0:
        raise ValueError("原图尺寸无效")
    short_edge = max(2, int(short_edge))
    if short_edge % 2:
        short_edge += 1

    def even(value: float) -> int:
        rounded = max(2, round(value))
        return rounded if rounded % 2 == 0 else rounded + 1

    if image_width >= image_height:
        return even(short_edge * image_width / image_height), short_edge
    return short_edge, even(short_edge * image_height / image_width)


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


class VideoWorker(QObject):
    progress = Signal(int)
    finished = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        rgb: np.ndarray,
        keep_alpha: np.ndarray,
        selection: tuple[int, int, int, int],
        options: VideoOptions,
        output_path: str,
    ) -> None:
        super().__init__()
        self.rgb = rgb
        self.keep_alpha = keep_alpha
        self.selection = selection
        self.options = options
        self.output_path = output_path

    @Slot()
    def run(self) -> None:
        try:
            engine = LockKeyVideoEngine(
                self.rgb, self.keep_alpha, self.selection, self.options
            )
            output = engine.write_video(
                self.output_path, lambda value: self.progress.emit(value)
            )
            self.finished.emit(str(output))
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=3)}")


class VideoPreviewDialog(QDialog):
    """Play the transition directly from rendered frames without exporting."""

    def __init__(
        self,
        engine: LockKeyVideoEngine,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.fps = max(1, int(engine.options.fps))
        self.frame_count = max(
            2,
            round(engine.options.duration * self.fps),
        )
        self.frame_index = 0
        self.setWindowTitle("预览转场效果 · 不会导出文件")
        self.resize(980, 640)
        self.setMinimumSize(720, 480)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.preview_label = QLabel()
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(640, 360)
        self.preview_label.setStyleSheet(
            "background:#000; border:1px solid #334155; border-radius:8px;"
        )
        layout.addWidget(self.preview_label, 1)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.play_button = QPushButton("暂停")
        self.play_button.setFixedWidth(88)
        self.play_button.clicked.connect(self._toggle_playback)
        controls.addWidget(self.play_button)

        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setRange(0, self.frame_count - 1)
        self.timeline.valueChanged.connect(self._seek)
        controls.addWidget(self.timeline, 1)

        self.time_label = QLabel()
        self.time_label.setFixedWidth(105)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        controls.addWidget(self.time_label)

        close_button = QPushButton("关闭预览")
        close_button.clicked.connect(self.accept)
        controls.addWidget(close_button)
        layout.addLayout(controls)

        self.timer = QTimer(self)
        self.timer.setInterval(max(16, round(1000 / self.fps)))
        self.timer.timeout.connect(self._next_frame)
        self._show_frame(0)
        self.timer.start()

    def _show_frame(self, frame_index: int) -> None:
        self.frame_index = int(np.clip(frame_index, 0, self.frame_count - 1))
        timestamp = self.frame_index / self.fps
        rgb = self.engine.render_frame(timestamp)
        image = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(pixmap)
        self.timeline.blockSignals(True)
        self.timeline.setValue(self.frame_index)
        self.timeline.blockSignals(False)
        self.time_label.setText(
            f"{timestamp:.1f} / {self.engine.options.duration:.1f} 秒"
        )

    @Slot()
    def _next_frame(self) -> None:
        if self.frame_index >= self.frame_count - 1:
            self.timer.stop()
            self.play_button.setText("重新播放")
            return
        self._show_frame(self.frame_index + 1)

    @Slot()
    def _toggle_playback(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("继续")
            return
        if self.frame_index >= self.frame_count - 1:
            self._show_frame(0)
        self.timer.start()
        self.play_button.setText("暂停")

    @Slot(int)
    def _seek(self, frame_index: int) -> None:
        self.timer.stop()
        self.play_button.setText("继续")
        self._show_frame(frame_index)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "preview_label") and hasattr(self, "frame_index"):
            self._show_frame(self.frame_index)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        super().closeEvent(event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"钥匙转场制作  {__version__}")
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
        self.selection_role = "sky"
        self._thread: QThread | None = None
        self._worker: ProcessWorker | None = None
        self._video_thread: QThread | None = None
        self._video_worker: VideoWorker | None = None

        self.canvas = ImageCanvas()
        self.canvas.selection_changed.connect(self._selection_changed)
        sidebar = self._build_sidebar()
        preview_area = self._build_preview_area()

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sidebar)
        layout.addWidget(preview_area, 1)
        self.setCentralWidget(root)

        status = QStatusBar()
        status.setSizeGripEnabled(False)
        self.setStatusBar(status)
        self.statusBar().showMessage("就绪 · 请打开或拖入一张照片")
        self._setup_actions()
        self._set_loaded_state(False)
        self._apply_style()

    def _build_preview_area(self) -> QWidget:
        preview_area = QWidget()
        preview_layout = QVBoxLayout(preview_area)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(0)
        preview_layout.addWidget(self.canvas, 1)

        self.video_progress_panel = QFrame()
        self.video_progress_panel.setObjectName("videoProgressPanel")
        self.video_progress_panel.setFixedHeight(58)
        progress_layout = QHBoxLayout(self.video_progress_panel)
        progress_layout.setContentsMargins(22, 10, 22, 10)
        progress_layout.setSpacing(14)

        self.video_progress_label = QLabel("正在保存视频 · 0%")
        self.video_progress_label.setObjectName("videoProgressLabel")
        self.video_progress_label.setFixedWidth(150)
        progress_layout.addWidget(self.video_progress_label)

        self.video_progress = QProgressBar()
        self.video_progress.setObjectName("videoProgressBar")
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress.setFormat("%p%")
        self.video_progress.setTextVisible(True)
        self.video_progress.setFixedHeight(18)
        progress_layout.addWidget(self.video_progress, 1)
        self.video_progress_panel.hide()
        preview_layout.addWidget(self.video_progress_panel)
        return preview_area

    @staticmethod
    def _letter_icon(letter: str, color: str) -> QIcon:
        pixmap = QPixmap(28, 28)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(color))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(1, 1, 26, 26)
        painter.setPen(QColor("white"))
        font = QFont("Microsoft YaHei UI", 10)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, letter)
        painter.end()
        return QIcon(pixmap)

    def _open_social(self, url: str, copy_value: str, label: str) -> None:
        QApplication.clipboard().setText(copy_value)
        QDesktopServices.openUrl(QUrl(url))
        self.statusBar().showMessage(f"已复制：{copy_value} · 正在打开 {label}")

    @staticmethod
    def _open_output_location(path: str) -> None:
        output = Path(path).resolve()
        if sys.platform == "win32":
            result = QProcess.startDetached(
                "explorer.exe",
                ["/select,", os.path.normpath(str(output))],
            )
            started = result[0] if isinstance(result, tuple) else bool(result)
            if started:
                return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(output.parent)))

    @staticmethod
    def _rgb_pixmap(rgb: np.ndarray) -> QPixmap:
        height, width = rgb.shape[:2]
        image = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(image)

    def _update_key_shape_thumbnail(self) -> None:
        style = str(self.handle_style_combo.currentData())
        thumbnail = key_shape_thumbnail(style, 286, 82)
        self.key_shape_preview_label.setPixmap(self._rgb_pixmap(thumbnail))
        self.key_shape_preview_label.setToolTip(
            "该钥匙柄轮廓来自你提供的参考图片；左右按钮可以浏览"
        )

    def _browse_key_shape(self, direction: int) -> None:
        count = self.handle_style_combo.count()
        if count:
            index = (self.handle_style_combo.currentIndex() + direction) % count
            self.handle_style_combo.setCurrentIndex(index)

    @Slot(int)
    def _key_style_changed(self, _index: int) -> None:
        self._update_key_shape_thumbnail()
        self._refresh_lock_preview()

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(24, 18, 24, 14)
        layout.setSpacing(8)

        title = QLabel("钥匙转场制作")
        title.setObjectName("title")
        subtitle = QLabel("把一张城市照片变成钥匙锁芯转场")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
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

        self.undo_button = QPushButton("撤销上次调整")
        self.undo_button.clicked.connect(self.undo)
        layout.addWidget(self.undo_button)
        self.reset_button = QPushButton("撤回抠图 · 恢复原图")
        self.reset_button.setObjectName("restore")
        self.reset_button.clicked.connect(self.reset_result)
        layout.addWidget(self.reset_button)

        video_title = QLabel("3  生成钥匙锁芯视频")
        video_title.setObjectName("sectionTitle")
        layout.addWidget(video_title)
        video_hint = QLabel(
            "完成天空抠除后，框住要切成锁芯的建筑带。建议保留大楼屋顶到建筑底部，右侧留出地标作为钥匙头。"
        )
        video_hint.setObjectName("hint")
        video_hint.setWordWrap(True)
        layout.addWidget(video_hint)

        self.select_building_button = QPushButton("框选锁芯建筑区域")
        self.select_building_button.clicked.connect(self.select_building_region)
        layout.addWidget(self.select_building_button)

        self.lock_preview_label = QLabel("框选后将在这里显示锁芯示意图")
        self.lock_preview_label.setObjectName("lockPreview")
        self.lock_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lock_preview_label.setFixedSize(286, 161)
        self.lock_preview_label.setWordWrap(True)
        layout.addWidget(self.lock_preview_label, alignment=Qt.AlignmentFlag.AlignHCenter)

        video_row_1 = QHBoxLayout()
        strips_label = QLabel("锁芯分条")
        strips_label.setObjectName("controlLabel")
        self.strip_count_spin = QSpinBox()
        self.strip_count_spin.setRange(4, 32)
        self.strip_count_spin.setValue(12)
        self.strip_count_spin.setSuffix(" 条")
        self.strip_count_spin.valueChanged.connect(self._refresh_lock_preview)
        duration_label = QLabel("时长")
        duration_label.setObjectName("controlLabel")
        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(3.0, 20.0)
        self.duration_spin.setSingleStep(0.5)
        self.duration_spin.setValue(9.0)
        self.duration_spin.setSuffix(" 秒")
        video_row_1.addWidget(strips_label)
        video_row_1.addWidget(self.strip_count_spin)
        video_row_1.addWidget(duration_label)
        video_row_1.addWidget(self.duration_spin)
        layout.addLayout(video_row_1)

        video_row_2 = QHBoxLayout()
        resolution_label = QLabel("清晰度")
        resolution_label.setObjectName("controlLabel")
        self.resolution_combo = QComboBox()
        self.resolution_combo.addItem("1080p（保持原图比例）", 1080)
        self.resolution_combo.addItem("720p（保持原图比例）", 720)
        video_row_2.addWidget(resolution_label)
        video_row_2.addWidget(self.resolution_combo, 1)
        layout.addLayout(video_row_2)

        handle_row = QHBoxLayout()
        handle_row.setContentsMargins(0, 0, 0, 0)
        handle_row.setSpacing(6)
        handle_label = QLabel("钥匙柄")
        handle_label.setObjectName("controlLabel")
        handle_label.setFixedWidth(48)
        self.previous_key_button = QPushButton("‹")
        self.previous_key_button.setObjectName("browserArrow")
        self.previous_key_button.setFixedWidth(34)
        self.previous_key_button.clicked.connect(
            lambda: self._browse_key_shape(-1)
        )
        self.handle_style_combo = QComboBox()
        for key, label, _ in KEY_TEMPLATES:
            self.handle_style_combo.addItem(label, key)
        self.handle_style_combo.setFixedWidth(150)
        self.handle_style_combo.currentIndexChanged.connect(
            self._key_style_changed
        )
        self.next_key_button = QPushButton("›")
        self.next_key_button.setObjectName("browserArrow")
        self.next_key_button.setFixedWidth(34)
        self.next_key_button.clicked.connect(lambda: self._browse_key_shape(1))
        handle_row.addWidget(handle_label)
        handle_row.addWidget(self.previous_key_button)
        handle_row.addWidget(self.handle_style_combo)
        handle_row.addWidget(self.next_key_button)
        handle_row.addStretch(1)
        layout.addLayout(handle_row)

        self.key_shape_preview_label = QLabel()
        self.key_shape_preview_label.setObjectName("keyShapePreview")
        self.key_shape_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.key_shape_preview_label.setFixedSize(286, 82)
        layout.addWidget(
            self.key_shape_preview_label,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        self._update_key_shape_thumbnail()

        self.preview_video_button = QPushButton("预览转场效果（不导出）")
        self.preview_video_button.setObjectName("previewAccent")
        self.preview_video_button.clicked.connect(self.preview_video)
        layout.addWidget(self.preview_video_button)

        self.generate_video_button = QPushButton("生成 MP4 视频")
        self.generate_video_button.setObjectName("videoAccent")
        self.generate_video_button.clicked.connect(self.generate_video)
        layout.addWidget(self.generate_video_button)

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

        author_title = QLabel("作者信息")
        author_title.setObjectName("sectionTitle")
        layout.addWidget(author_title)
        credit = QLabel("创意来源：@the.daily.splice")
        credit.setObjectName("credit")
        layout.addWidget(credit)

        social_items = (
            (
                "抖",
                "#111827",
                "抖音  58269795880",
                "58269795880",
                "https://www.douyin.com/user/MS4wLjABAAAAffomUraau_LhOg1kYt4dLvC6yK6BFeQrm6iFL-rH5mFk5kno3VEgSqzGpUa0tjFy?from_tab_name=main",
            ),
            (
                "红",
                "#ef4444",
                "小红书  4238181759",
                "4238181759",
                "https://www.xiaohongshu.com/user/profile/614d91eb000000000202237a?xsec_token=ABNxCldSl2CDvJNBnyJfvaJCiWoxgL3eOJlgFqDzJEa6U%3D&xsec_source=pc_search",
            ),
            (
                "邮",
                "#0ea5e9",
                "商务合作  1@yanan.sbs",
                "1@yanan.sbs",
                "mailto:1@yanan.sbs",
            ),
        )
        for letter, color, text, copy_value, url in social_items:
            button = QPushButton(text)
            button.setObjectName("social")
            button.setIcon(self._letter_icon(letter, color))
            button.setToolTip("点击后复制账号，并打开对应链接")
            button.clicked.connect(
                lambda checked=False, u=url, value=copy_value, label=text: self._open_social(
                    u, value, label
                )
            )
            layout.addWidget(button)

        scroll = QScrollArea()
        scroll.setObjectName("sidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(340)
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
            QLabel#credit { color: #c4b5fd; background: #1e1b4b; border: 1px solid #4338ca; border-radius: 7px; padding: 8px; }
            QLabel#lockPreview { color: #64748b; background: #05080e; border: 1px dashed #334155; border-radius: 8px; }
            QLabel#keyShapePreview { background: #f1f5f9; border: 1px solid #475569; border-radius: 8px; }
            QFrame#videoProgressPanel { background: #111827; border-top: 1px solid #334155; }
            QLabel#videoProgressLabel { color: #e0f2fe; font-weight: 650; }
            QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 9px 12px; color: #e2e8f0; }
            QPushButton:hover { background: #27364c; border-color: #475569; }
            QPushButton:pressed { background: #172033; }
            QPushButton:disabled { color: #526075; background: #151e2c; border-color: #263144; }
            QPushButton#primary { background: #e2e8f0; color: #0f172a; border: none; font-weight: 650; padding: 11px; }
            QPushButton#primary:hover { background: #f8fafc; }
            QPushButton#accent { background: #0284c7; color: white; border: 1px solid #0ea5e9; font-weight: 700; padding: 9px 12px; }
            QPushButton#accent:hover { background: #0395df; }
            QPushButton#videoAccent { background: #7c3aed; color: white; border: 1px solid #a78bfa; font-weight: 700; padding: 10px 12px; }
            QPushButton#videoAccent:hover { background: #8b5cf6; }
            QPushButton#previewAccent { background: #0f3b4f; color: #bae6fd; border: 1px solid #0ea5e9; font-weight: 650; padding: 9px 12px; }
            QPushButton#previewAccent:hover { background: #164e63; }
            QPushButton#restore { background: #3a1f27; color: #fecdd3; border-color: #7f1d1d; }
            QPushButton#restore:hover { background: #4c2029; border-color: #be123c; }
            QPushButton#social { text-align: left; color: #cbd5e1; padding: 7px 10px; }
            QPushButton#browserArrow { font-size: 22px; font-weight: 700; padding: 3px; }
            QPushButton[viewMode="true"] { padding: 7px 8px; }
            QPushButton[viewMode="true"]:checked { background: #0c4a6e; border-color: #38bdf8; color: #e0f2fe; }
            QComboBox, QSpinBox, QDoubleSpinBox { background: #172033; border: 1px solid #334155; border-radius: 7px; padding: 7px; color: #e2e8f0; }
            QComboBox::drop-down { border: none; width: 24px; }
            QComboBox QAbstractItemView { background: #172033; selection-background-color: #075985; color: #e2e8f0; }
            QSlider::groove:horizontal { height: 5px; background: #263449; border-radius: 2px; }
            QSlider::sub-page:horizontal { background: #0ea5e9; border-radius: 2px; }
            QSlider::handle:horizontal { background: #f0f9ff; border: 2px solid #0ea5e9; width: 15px; margin: -6px 0; border-radius: 8px; }
            QProgressBar { border: none; background: #1e293b; }
            QProgressBar::chunk { background: #38bdf8; }
            QProgressBar#videoProgressBar { border: 1px solid #334155; border-radius: 8px; background: #0b1220; color: #f8fafc; text-align: center; font-weight: 650; }
            QProgressBar#videoProgressBar::chunk { background: #7c3aed; border-radius: 7px; }
            QStatusBar { background: #0b1220; color: #94a3b8; border-top: 1px solid #243044; }
            """
        )

    def _set_loaded_state(self, loaded: bool) -> None:
        for widget in (
            self.clear_selection_button,
            self.process_button,
            self.sens_slider,
            self.feather_slider,
            self.strip_count_spin,
            self.duration_spin,
            self.resolution_combo,
            self.handle_style_combo,
        ):
            widget.setEnabled(loaded)
        self.reset_button.setEnabled(loaded and self.result_alpha is not None)
        self.export_button.setEnabled(loaded and self.result_alpha is not None)
        self.undo_button.setEnabled(bool(self.history))
        self.select_building_button.setEnabled(
            loaded and self.result_alpha is not None
        )
        can_make_video = (
            loaded
            and self.result_alpha is not None
            and self.selection_role == "building"
            and self.canvas.selection is not None
        )
        self.preview_video_button.setEnabled(can_make_video)
        self.generate_video_button.setEnabled(can_make_video)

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
            self.selection_role = "sky"
            self.canvas.set_image(self.rgb)
            self.canvas.set_selection_label("天空提示区")
            self.lock_preview_label.clear()
            self.lock_preview_label.setText("框选后将在这里显示锁芯示意图")
            self.file_label.setText(f"{path.name}\n{self.rgb.shape[1]} × {self.rgb.shape[0]} px")
            self.statusBar().showMessage("请在图片上拖动鼠标，框选一块天空")
            self._set_loaded_state(True)
        except Exception as exc:
            QMessageBox.critical(self, "无法打开图片", f"{path}\n\n{exc}")

    @Slot(object)
    def _selection_changed(self, selection) -> None:
        if selection is None:
            if self.selection_role == "building":
                self.statusBar().showMessage("请框住要切成锁芯的建筑天际线区域")
                self.lock_preview_label.clear()
                self.lock_preview_label.setText("框选后将在这里显示锁芯示意图")
            else:
                self.statusBar().showMessage("框选已清除，请重新框选天空")
            self.preview_video_button.setEnabled(False)
            self.generate_video_button.setEnabled(False)
            return
        x1, y1, x2, y2 = selection
        if self.selection_role == "building":
            self.statusBar().showMessage(
                f"锁芯区域 {x2 - x1} × {y2 - y1} px · 可以生成视频"
            )
            has_result = self.result_alpha is not None
            self.preview_video_button.setEnabled(has_result)
            self.generate_video_button.setEnabled(has_result)
            self._refresh_lock_preview()
        else:
            self.statusBar().showMessage(
                f"已框选 {x2 - x1} × {y2 - y1} px · 可以开始抠除"
            )
            self.preview_video_button.setEnabled(False)
            self.generate_video_button.setEnabled(False)

    @Slot()
    def _refresh_lock_preview(self, *_args) -> None:
        if (
            self.rgb is None
            or self.result_alpha is None
            or self.selection_role != "building"
            or self.canvas.selection is None
        ):
            return
        x1, y1, x2, y2 = self.canvas.selection
        if x2 - x1 < 30 or y2 - y1 < 30:
            return
        try:
            source_h, source_w = self.rgb.shape[:2]
            preview_width, preview_height = _aspect_preserving_size(
                source_w,
                source_h,
                360,
            )
            options = VideoOptions(
                strip_count=self.strip_count_spin.value(),
                duration=self.duration_spin.value(),
                fps=30,
                width=preview_width,
                height=preview_height,
                handle_style=str(self.handle_style_combo.currentData()),
            )
            preview = LockKeyVideoEngine(
                self.rgb,
                self.result_alpha,
                self.canvas.selection,
                options,
            ).render_lock_preview()
            height, width = preview.shape[:2]
            image = QImage(
                preview.data,
                width,
                height,
                preview.strides[0],
                QImage.Format.Format_RGB888,
            ).copy()
            pixmap = QPixmap.fromImage(image).scaled(
                self.lock_preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lock_preview_label.setPixmap(pixmap)
            self.lock_preview_label.setToolTip(
                "蓝线表示锁芯初始顶端与钥匙前端的共同水平位置"
            )
        except Exception as exc:
            self.lock_preview_label.clear()
            self.lock_preview_label.setText(f"暂时无法生成示意图\n{exc}")

    @Slot()
    def process_image(self) -> None:
        if self.rgb is None:
            return
        if self.selection_role != "sky":
            self.selection_role = "sky"
            self.canvas.set_selection_label("天空提示区", clear=True)
            QMessageBox.information(
                self,
                "重新框选天空",
                "已切换回天空框选模式，请重新框选一块天空后再开始抠除。",
            )
            return
        if self.canvas.selection is None:
            QMessageBox.information(self, "先框选天空", "请在照片上拖动鼠标，框选一块天空。")
            return
        if self._thread is not None or self._video_thread is not None:
            return

        if self.result_alpha is not None and self.result_mask is not None:
            self.history.append((self.result_alpha.copy(), self.result_mask.copy()))
            self.history = self.history[-10:]

        options = ProcessOptions(
            sensitivity=self.sens_slider.value(),
            feather=self.feather_slider.value(),
            mode="connected",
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
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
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
        self.select_building_button.setEnabled(True)
        self.reset_button.setEnabled(True)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)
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
        self.select_building_button.setEnabled(True)
        self.reset_button.setEnabled(True)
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
        self.selection_role = "sky"
        self.canvas.set_selection_label("天空提示区", clear=True)
        self.canvas.set_view_mode("result")
        self.export_button.setEnabled(False)
        self.select_building_button.setEnabled(False)
        self.reset_button.setEnabled(False)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)
        self.lock_preview_label.clear()
        self.lock_preview_label.setText("框选后将在这里显示锁芯示意图")
        self.undo_button.setEnabled(bool(self.history))
        self.statusBar().showMessage("已撤回抠图，恢复到未处理的原图")

    @Slot()
    def select_building_region(self) -> None:
        if self.rgb is None or self.result_alpha is None:
            QMessageBox.information(
                self,
                "先完成天空抠除",
                "请先框选天空并完成抠除，得到只保留建筑的透明结果。",
            )
            return
        if self._thread is not None or self._video_thread is not None:
            return
        self.selection_role = "building"
        self.canvas.set_view_mode("result")
        self.canvas.set_selection_label("锁芯建筑区域", clear=True)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)
        self.statusBar().showMessage(
            "请框住一段建筑天际线：从大楼屋顶上方框到建筑底部"
        )

    @Slot()
    def preview_video(self) -> None:
        if self.rgb is None or self.result_alpha is None:
            QMessageBox.information(self, "缺少抠图结果", "请先完成天空抠除。")
            return
        if self.selection_role != "building" or self.canvas.selection is None:
            QMessageBox.information(
                self,
                "先框选锁芯区域",
                "点击“框选锁芯建筑区域”，然后框住一段要切成锁芯的建筑天际线。",
            )
            return
        if self._thread is not None or self._video_thread is not None:
            return

        x1, y1, x2, y2 = self.canvas.selection
        if x2 - x1 < 80 or y2 - y1 < 40:
            QMessageBox.information(
                self,
                "框选范围太小",
                "请框选更完整的一段建筑天际线。",
            )
            return

        self.statusBar().showMessage("正在准备预览，不会生成文件…")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            source_h, source_w = self.rgb.shape[:2]
            preview_width, preview_height = _aspect_preserving_size(
                source_w,
                source_h,
                540,
            )
            engine = LockKeyVideoEngine(
                self.rgb.copy(),
                self.result_alpha.copy(),
                self.canvas.selection,
                VideoOptions(
                    strip_count=self.strip_count_spin.value(),
                    duration=self.duration_spin.value(),
                    fps=24,
                    width=preview_width,
                    height=preview_height,
                    handle_style=str(self.handle_style_combo.currentData()),
                ),
            )
        except Exception as exc:
            QMessageBox.critical(self, "无法生成预览", str(exc))
            self.statusBar().showMessage("预览生成失败，请调整锁芯框选区域")
            return
        finally:
            QApplication.restoreOverrideCursor()

        dialog = VideoPreviewDialog(engine, self)
        dialog.exec()
        self.statusBar().showMessage("预览已关闭 · 可以继续调整或生成 MP4")

    @Slot()
    def generate_video(self) -> None:
        if self.rgb is None or self.result_alpha is None:
            QMessageBox.information(self, "缺少抠图结果", "请先完成天空抠除。")
            return
        if self.selection_role != "building" or self.canvas.selection is None:
            QMessageBox.information(
                self,
                "先框选锁芯区域",
                "点击“框选锁芯建筑区域”，然后框住一段要切成锁芯的建筑天际线。",
            )
            return
        if self._thread is not None or self._video_thread is not None:
            return

        x1, y1, x2, y2 = self.canvas.selection
        if x2 - x1 < 80 or y2 - y1 < 40:
            QMessageBox.information(
                self, "框选范围太小", "请框选更完整的一段建筑天际线。"
            )
            return

        suggested = (
            self.current_path.with_name(f"{self.current_path.stem}_钥匙转场.mp4")
            if self.current_path
            else Path("钥匙转场.mp4")
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "导出钥匙锁芯视频", str(suggested), "MP4 视频 (*.mp4)"
        )
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"

        source_h, source_w = self.rgb.shape[:2]
        short_edge = int(self.resolution_combo.currentData())
        width, height = _aspect_preserving_size(
            source_w,
            source_h,
            short_edge,
        )
        options = VideoOptions(
            strip_count=self.strip_count_spin.value(),
            duration=self.duration_spin.value(),
            fps=30,
            width=int(width),
            height=int(height),
            handle_style=str(self.handle_style_combo.currentData()),
        )
        self._video_thread = QThread(self)
        self._video_worker = VideoWorker(
            self.rgb.copy(),
            self.result_alpha.copy(),
            self.canvas.selection,
            options,
            path,
        )
        self._video_worker.moveToThread(self._video_thread)
        self._video_thread.started.connect(self._video_worker.run)
        self._video_worker.progress.connect(self._video_progress)
        self._video_worker.finished.connect(self._video_finished)
        self._video_worker.failed.connect(self._video_failed)
        self._video_worker.finished.connect(self._video_thread.quit)
        self._video_worker.failed.connect(self._video_thread.quit)
        self._video_thread.finished.connect(self._cleanup_video_thread)

        self.process_button.setEnabled(False)
        self.select_building_button.setEnabled(False)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress_label.setText("正在保存视频 · 0%")
        self.video_progress_panel.show()
        self.statusBar().showMessage(
            f"正在生成视频 0% · {width}×{height} · 保持原图比例"
        )
        self._video_thread.start()

    @Slot(int)
    def _video_progress(self, value: int) -> None:
        self.video_progress.setValue(value)
        if value >= 90:
            self.video_progress_label.setText(f"正在合成音效 · {value}%")
            self.statusBar().showMessage(f"正在合成三段音效 {value}%")
        else:
            self.video_progress_label.setText(f"正在保存视频 · {value}%")
            self.statusBar().showMessage(f"正在生成视频 {value}%")

    @Slot(str)
    def _video_finished(self, path: str) -> None:
        self.statusBar().showMessage(f"视频已生成：{path}")
        self.video_progress.setValue(100)
        self.video_progress_label.setText("视频保存完成 · 100%")
        self._open_output_location(path)
        QMessageBox.information(
            self,
            "视频生成完成",
            f"钥匙转场视频已保存到：\n{path}\n\n已自动打开保存位置。",
        )

    @Slot(str)
    def _video_failed(self, message: str) -> None:
        QMessageBox.critical(self, "视频生成失败", message)
        self.statusBar().showMessage("视频生成失败，请调整锁芯框选区域后重试")

    @Slot()
    def _cleanup_video_thread(self) -> None:
        if self._video_worker is not None:
            self._video_worker.deleteLater()
        if self._video_thread is not None:
            self._video_thread.deleteLater()
        self._video_worker = None
        self._video_thread = None
        self.video_progress_panel.hide()
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress_label.setText("正在保存视频 · 0%")
        loaded = self.rgb is not None
        has_result = self.result_alpha is not None
        self.process_button.setEnabled(loaded)
        self.select_building_button.setEnabled(loaded and has_result)
        can_make_video = (
            loaded
            and has_result
            and self.selection_role == "building"
            and self.canvas.selection is not None
        )
        self.preview_video_button.setEnabled(can_make_video)
        self.generate_video_button.setEnabled(can_make_video)
        self.export_button.setEnabled(loaded and has_result)
        self.reset_button.setEnabled(loaded and has_result)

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
        if self._video_thread is not None and self._video_thread.isRunning():
            QMessageBox.information(
                self, "正在生成视频", "请等待当前视频生成完成后再关闭。"
            )
            event.ignore()
            return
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
                "OpenAI.KeyTransitionMaker.2"
            )
        except Exception:
            pass
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication(sys.argv)
    app.setApplicationName("钥匙转场制作")
    app.setOrganizationName("KeyTransitionMaker")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    icon_path = resource_path("assets/app.ico")
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    window = MainWindow()
    window.show()
    return app.exec()
