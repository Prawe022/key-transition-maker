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
AUTO_SKY_SENSITIVITY = 100
AUTO_SKY_FEATHER = 0
AUTO_SKY_BAND_RATIO = 0.28
DEFAULT_VIDEO_SHORT_EDGE = 1080


def _automatic_sky_request(
    image_width: int,
    image_height: int,
) -> tuple[tuple[int, int, int, int], ProcessOptions]:
    band_height = max(3, round(image_height * AUTO_SKY_BAND_RATIO))
    return (
        (0, 0, image_width, band_height),
        ProcessOptions(
            sensitivity=AUTO_SKY_SENSITIVITY,
            feather=AUTO_SKY_FEATHER,
            mode="connected",
        ),
    )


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


class ClickOnlyComboBox(QComboBox):
    """A combo box that never changes its value from the mouse wheel."""

    def wheelEvent(self, event) -> None:
        # Pass the wheel gesture back to the enclosing sidebar so it scrolls
        # instead of accidentally changing the selected key handle.
        event.ignore()


class WheelSafeDoubleSpinBox(QDoubleSpinBox):
    """A percentage input that lets the enclosing sidebar handle wheel events."""

    def wheelEvent(self, event) -> None:
        event.ignore()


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
        self.selection_role = "processing"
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

    @Slot()
    def _geometry_scale_changed(self, *_args) -> None:
        self._refresh_lock_preview()
        if self.canvas.selection is not None:
            self.statusBar().showMessage(
                "钥匙尺寸预览已更新 · "
                f"钥匙宽度 {self.key_width_scale_spin.value():.0f}% · "
                f"柄部大小 {self.handle_size_scale_spin.value():.0f}%"
            )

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

        step1 = QLabel("1  自动识别并抠除天空")
        step1.setObjectName("sectionTitle")
        layout.addWidget(step1)
        hint = QLabel(
            "打开图片后自动执行，无需框选天空。固定参数：识别灵敏度 100，边缘羽化 0。"
        )
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.hide()
        layout.addWidget(self.progress)

        video_title = QLabel("2  框选锁芯并生成转场")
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
        self.handle_style_combo = ClickOnlyComboBox()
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

        geometry_hint = QLabel(
            "尺寸倍率：100% 为按锁芯占原图长度自动计算的结果"
        )
        geometry_hint.setObjectName("hint")
        geometry_hint.setWordWrap(True)
        layout.addWidget(geometry_hint)

        geometry_row = QHBoxLayout()
        geometry_row.setContentsMargins(0, 0, 0, 0)
        geometry_row.setSpacing(5)
        key_width_label = QLabel("钥匙宽度")
        key_width_label.setObjectName("controlLabel")
        self.key_width_scale_spin = WheelSafeDoubleSpinBox()
        self.key_width_scale_spin.setRange(50.0, 200.0)
        self.key_width_scale_spin.setDecimals(0)
        self.key_width_scale_spin.setSingleStep(5.0)
        self.key_width_scale_spin.setValue(100.0)
        self.key_width_scale_spin.setSuffix("%")
        self.key_width_scale_spin.setFixedWidth(72)
        handle_size_label = QLabel("柄部大小")
        handle_size_label.setObjectName("controlLabel")
        self.handle_size_scale_spin = WheelSafeDoubleSpinBox()
        self.handle_size_scale_spin.setRange(50.0, 200.0)
        self.handle_size_scale_spin.setDecimals(0)
        self.handle_size_scale_spin.setSingleStep(5.0)
        self.handle_size_scale_spin.setValue(100.0)
        self.handle_size_scale_spin.setSuffix("%")
        self.handle_size_scale_spin.setFixedWidth(72)
        geometry_row.addWidget(key_width_label)
        geometry_row.addWidget(self.key_width_scale_spin)
        geometry_row.addWidget(handle_size_label)
        geometry_row.addWidget(self.handle_size_scale_spin)
        layout.addLayout(geometry_row)
        self.key_width_scale_spin.valueChanged.connect(
            self._geometry_scale_changed
        )
        self.handle_size_scale_spin.valueChanged.connect(
            self._geometry_scale_changed
        )

        live_preview_title = QLabel("钥匙与锁芯实时成品预览")
        live_preview_title.setObjectName("controlLabel")
        layout.addWidget(live_preview_title)
        self.lock_preview_label = QLabel(
            "框选后将在这里实时显示钥匙成品与锁芯示意图"
        )
        self.lock_preview_label.setObjectName("lockPreview")
        self.lock_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lock_preview_label.setFixedSize(286, 180)
        self.lock_preview_label.setWordWrap(True)
        layout.addWidget(
            self.lock_preview_label,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )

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
        open_action = QAction("open", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_image)
        self.addAction(open_action)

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
            self.strip_count_spin,
            self.duration_spin,
            self.handle_style_combo,
            self.key_width_scale_spin,
            self.handle_size_scale_spin,
        ):
            widget.setEnabled(loaded)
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
        self.canvas.set_selection_enabled(
            loaded
            and self.result_alpha is not None
            and self.selection_role == "building"
        )

    @Slot()
    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开照片", "", IMAGE_FILTER)
        if path:
            self.load_path(Path(path))

    def load_path(self, path: Path) -> None:
        if self._thread is not None or self._video_thread is not None:
            QMessageBox.information(
                self,
                "正在处理",
                "请等待当前自动识别或视频生成完成后再打开新图片。",
            )
            return
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
            self.rgb = np.ascontiguousarray(rgba[..., :3])
            self.original_alpha = np.ascontiguousarray(rgba[..., 3])
            self.current_path = path
            self.result_alpha = None
            self.result_mask = None
            self.selection_role = "processing"
            self.canvas.set_image(self.rgb)
            self.canvas.set_selection_enabled(False)
            self.canvas.set_selection_label("锁芯建筑区域", clear=True)
            self.lock_preview_label.clear()
            self.lock_preview_label.setText(
                "框选后将在这里实时显示钥匙成品与锁芯示意图"
            )
            self.file_label.setText(f"{path.name}\n{self.rgb.shape[1]} × {self.rgb.shape[0]} px")
            self.statusBar().showMessage(
                "正在自动识别并抠除天空 · 灵敏度 100 · 边缘羽化 0"
            )
            self._set_loaded_state(True)
            self.process_image()
        except Exception as exc:
            QMessageBox.critical(self, "无法打开图片", f"{path}\n\n{exc}")

    @Slot(object)
    def _selection_changed(self, selection) -> None:
        if self.selection_role != "building":
            self.preview_video_button.setEnabled(False)
            self.generate_video_button.setEnabled(False)
            return
        if selection is None:
            self.statusBar().showMessage("请框住要切成锁芯的建筑天际线区域")
            self.lock_preview_label.clear()
            self.lock_preview_label.setText(
                "框选后将在这里实时显示钥匙成品与锁芯示意图"
            )
            self.preview_video_button.setEnabled(False)
            self.generate_video_button.setEnabled(False)
            return
        x1, y1, x2, y2 = selection
        self.statusBar().showMessage(
            f"锁芯区域 {x2 - x1} × {y2 - y1} px · 可以生成视频"
        )
        has_result = self.result_alpha is not None
        self.preview_video_button.setEnabled(has_result)
        self.generate_video_button.setEnabled(has_result)
        self._refresh_lock_preview()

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
                key_width_scale=self.key_width_scale_spin.value() / 100.0,
                handle_size_scale=self.handle_size_scale_spin.value() / 100.0,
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
                "这里显示完全插入后的钥匙成品；修改钥匙宽度或柄部大小会立即更新"
            )
        except Exception as exc:
            self.lock_preview_label.clear()
            self.lock_preview_label.setText(f"暂时无法生成示意图\n{exc}")

    @Slot()
    def process_image(self) -> None:
        if self.rgb is None:
            return
        if self._thread is not None or self._video_thread is not None:
            return

        height, width = self.rgb.shape[:2]
        automatic_sky_hint, options = _automatic_sky_request(
            width,
            height,
        )
        self._thread = QThread(self)
        self._worker = ProcessWorker(
            self.engine,
            self.rgb.copy(),
            automatic_sky_hint,
            options,
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._process_finished)
        self._worker.failed.connect(self._process_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)
        self.open_button.setEnabled(False)
        self.select_building_button.setEnabled(False)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)
        self.canvas.set_selection_enabled(False)
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.show()
        self.statusBar().showMessage(
            "正在自动识别天空 · 灵敏度 100 · 边缘羽化 0"
        )
        self._thread.start()

    @Slot(object, object, object)
    def _process_finished(self, alpha, mask, info) -> None:
        if self.original_alpha is not None:
            alpha = np.minimum(alpha, self.original_alpha)
        self.result_alpha = np.ascontiguousarray(alpha)
        self.result_mask = np.ascontiguousarray(mask)
        self.canvas.set_result(self.result_alpha, self.result_mask)
        self.canvas.set_view_mode("result")
        self.selection_role = "building"
        self.canvas.set_selection_enabled(True)
        self.canvas.set_selection_label("锁芯建筑区域", clear=True)
        self.backend_label.setText(f"● {info['backend']}")
        self.statusBar().showMessage(
            f"天空已自动抠除约 {info['removed_percent']:.1f}% · 请框选锁芯建筑区域"
        )
        self.select_building_button.setEnabled(True)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)

    @Slot(str)
    def _process_failed(self, message: str) -> None:
        self.result_alpha = None
        self.result_mask = None
        self.selection_role = "processing"
        self.canvas.set_selection_enabled(False)
        QMessageBox.critical(self, "自动抠除天空失败", message)
        self.statusBar().showMessage("自动抠除天空失败，请重新打开图片重试")

    @Slot()
    def _cleanup_thread(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
        if self._thread is not None:
            self._thread.deleteLater()
        self._worker = None
        self._thread = None
        self.progress.hide()
        self.open_button.setEnabled(True)
        self._set_loaded_state(self.rgb is not None)

    @Slot()
    def select_building_region(self) -> None:
        if self.rgb is None or self.result_alpha is None:
            QMessageBox.information(
                self,
                "正在自动抠除天空",
                "请等待软件自动识别并抠除天空完成。",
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
                    key_width_scale=self.key_width_scale_spin.value() / 100.0,
                    handle_size_scale=self.handle_size_scale_spin.value() / 100.0,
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
        width, height = _aspect_preserving_size(
            source_w,
            source_h,
            DEFAULT_VIDEO_SHORT_EDGE,
        )
        options = VideoOptions(
            strip_count=self.strip_count_spin.value(),
            duration=self.duration_spin.value(),
            fps=30,
            width=int(width),
            height=int(height),
            handle_style=str(self.handle_style_combo.currentData()),
            key_width_scale=self.key_width_scale_spin.value() / 100.0,
            handle_size_scale=self.handle_size_scale_spin.value() / 100.0,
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

        self.select_building_button.setEnabled(False)
        self.preview_video_button.setEnabled(False)
        self.generate_video_button.setEnabled(False)
        self.open_button.setEnabled(False)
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
        self.open_button.setEnabled(True)
        self.select_building_button.setEnabled(loaded and has_result)
        can_make_video = (
            loaded
            and has_result
            and self.selection_role == "building"
            and self.canvas.selection is not None
        )
        self.preview_video_button.setEnabled(can_make_video)
        self.generate_video_button.setEnabled(can_make_video)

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
