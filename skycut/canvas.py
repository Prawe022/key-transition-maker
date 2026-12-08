from __future__ import annotations

from typing import Literal

import numpy as np
from PySide6.QtCore import QPoint, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import QWidget


ViewMode = Literal["result", "original", "mask"]


class ImageCanvas(QWidget):
    selection_changed = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(520, 420)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._rgb: np.ndarray | None = None
        self._alpha: np.ndarray | None = None
        self._mask: np.ndarray | None = None
        self._view_mode: ViewMode = "result"
        self._selection: tuple[int, int, int, int] | None = None
        self._selection_label = "天空提示区"
        self._selection_enabled = False
        self._drag_start: QPoint | None = None
        self._drag_end: QPoint | None = None
        self._display_rect = QRectF()
        self._pixmap: QPixmap | None = None

    @property
    def selection(self) -> tuple[int, int, int, int] | None:
        return self._selection

    def set_image(self, rgb: np.ndarray) -> None:
        self._rgb = np.ascontiguousarray(rgb)
        self._alpha = None
        self._mask = None
        self._selection = None
        self._rebuild_pixmap()

    def set_result(self, alpha: np.ndarray, mask: np.ndarray) -> None:
        self._alpha = np.ascontiguousarray(alpha)
        self._mask = np.ascontiguousarray(mask)
        self._rebuild_pixmap()

    def clear_result(self) -> None:
        self._alpha = None
        self._mask = None
        self._rebuild_pixmap()

    def clear_selection(self) -> None:
        self._selection = None
        self._drag_start = None
        self._drag_end = None
        self.selection_changed.emit(None)
        self.update()

    def set_selection_label(self, label: str, clear: bool = False) -> None:
        self._selection_label = label
        if clear:
            self.clear_selection()
        else:
            self.update()

    def set_selection_enabled(self, enabled: bool) -> None:
        self._selection_enabled = bool(enabled)
        self.setCursor(
            Qt.CursorShape.CrossCursor
            if self._selection_enabled
            else Qt.CursorShape.ArrowCursor
        )
        if not self._selection_enabled:
            self._drag_start = None
            self._drag_end = None
        self.update()

    def set_selection(
        self,
        selection: tuple[int, int, int, int] | None,
        label: str | None = None,
    ) -> None:
        if label is not None:
            self._selection_label = label
        self._selection = selection
        self._drag_start = None
        self._drag_end = None
        self.selection_changed.emit(selection)
        self.update()

    def set_view_mode(self, mode: ViewMode) -> None:
        self._view_mode = mode
        self._rebuild_pixmap()

    @staticmethod
    def _qimage_rgb(rgb: np.ndarray) -> QImage:
        h, w, _ = rgb.shape
        return QImage(
            rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888
        ).copy()

    def _rebuild_pixmap(self) -> None:
        if self._rgb is None:
            self._pixmap = None
            self.update()
            return

        if self._view_mode == "mask" and self._mask is not None:
            visual = np.zeros_like(self._rgb)
            visual[..., 0] = self._mask
            visual[..., 1] = (self._mask.astype(np.float32) * 0.82).astype(np.uint8)
            visual[..., 2] = (self._mask.astype(np.float32) * 0.25).astype(np.uint8)
            image = self._qimage_rgb(visual)
        elif self._view_mode == "original" or self._alpha is None:
            image = self._qimage_rgb(self._rgb)
        else:
            h, w, _ = self._rgb.shape
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[..., :3] = self._rgb
            rgba[..., 3] = self._alpha
            image = QImage(
                rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888
            ).copy()
        self._pixmap = QPixmap.fromImage(image)
        self.update()

    def _fit_rect(self) -> QRectF:
        if self._rgb is None:
            return QRectF()
        h, w = self._rgb.shape[:2]
        margin = 24.0
        area_w = max(1.0, self.width() - margin * 2)
        area_h = max(1.0, self.height() - margin * 2)
        scale = min(area_w / w, area_h / h)
        dw, dh = w * scale, h * scale
        return QRectF((self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh)

    def _widget_to_image(self, point: QPoint) -> QPoint:
        if self._rgb is None or self._display_rect.isEmpty():
            return QPoint()
        h, w = self._rgb.shape[:2]
        x = (point.x() - self._display_rect.left()) / self._display_rect.width() * w
        y = (point.y() - self._display_rect.top()) / self._display_rect.height() * h
        return QPoint(int(np.clip(x, 0, w)), int(np.clip(y, 0, h)))

    def _image_rect_to_widget(
        self, selection: tuple[int, int, int, int]
    ) -> QRectF:
        if self._rgb is None:
            return QRectF()
        h, w = self._rgb.shape[:2]
        x1, y1, x2, y2 = selection
        return QRectF(
            self._display_rect.left() + x1 / w * self._display_rect.width(),
            self._display_rect.top() + y1 / h * self._display_rect.height(),
            (x2 - x1) / w * self._display_rect.width(),
            (y2 - y1) / h * self._display_rect.height(),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._selection_enabled
            and self._rgb is not None
            and self._display_rect.contains(event.position())
        ):
            self._drag_start = self._widget_to_image(event.position().toPoint())
            self._drag_end = self._drag_start
            self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_start is not None and self._rgb is not None:
            self._drag_end = self._widget_to_image(event.position().toPoint())
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._drag_start is not None
            and self._drag_end is not None
        ):
            x1, x2 = sorted((self._drag_start.x(), self._drag_end.x()))
            y1, y2 = sorted((self._drag_start.y(), self._drag_end.y()))
            if x2 - x1 >= 3 and y2 - y1 >= 3:
                self._selection = (x1, y1, x2, y2)
                self.selection_changed.emit(self._selection)
            self._drag_start = None
            self._drag_end = None
            self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        self.update()
        super().resizeEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#111827"))

        if self._rgb is None or self._pixmap is None:
            painter.setPen(QColor("#94a3b8"))
            font = painter.font()
            font.setPointSize(15)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.drawText(
                self.rect().adjusted(30, -24, -30, -24),
                Qt.AlignmentFlag.AlignCenter,
                "拖入一张照片\n或点击左侧「打开照片」",
            )
            font.setPointSize(10)
            font.setWeight(QFont.Weight.Normal)
            painter.setFont(font)
            painter.setPen(QColor("#64748b"))
            painter.drawText(
                self.rect().adjusted(30, 70, -30, -30),
                Qt.AlignmentFlag.AlignCenter,
                "支持 JPG、PNG、WEBP、BMP",
            )
            return

        self._display_rect = self._fit_rect()
        if self._view_mode == "result" and self._alpha is not None:
            tile = 14
            x0, y0 = int(self._display_rect.left()), int(self._display_rect.top())
            x1, y1 = int(self._display_rect.right()), int(self._display_rect.bottom())
            for y in range(y0, y1 + tile, tile):
                for x in range(x0, x1 + tile, tile):
                    color = QColor("#d8dee9") if ((x - x0) // tile + (y - y0) // tile) % 2 == 0 else QColor("#aeb7c4")
                    painter.fillRect(
                        QRect(x, y, min(tile, x1 - x), min(tile, y1 - y)), color
                    )

        painter.setClipRect(self._display_rect)
        painter.drawPixmap(self._display_rect, self._pixmap, QRectF(self._pixmap.rect()))
        painter.setClipping(False)

        shadow_rect = self._display_rect.adjusted(-1, -1, 1, 1)
        painter.setPen(QPen(QColor(0, 0, 0, 90), 2))
        painter.drawRoundedRect(shadow_rect, 3, 3)

        selection = self._selection
        if self._drag_start is not None and self._drag_end is not None:
            x1, x2 = sorted((self._drag_start.x(), self._drag_end.x()))
            y1, y2 = sorted((self._drag_start.y(), self._drag_end.y()))
            selection = (x1, y1, x2, y2)
        if selection is not None:
            box = self._image_rect_to_widget(selection)
            painter.fillRect(box, QColor(14, 165, 233, 36))
            pen = QPen(QColor("#38bdf8"), 2)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(box)

            label = self._selection_label
            fm = painter.fontMetrics()
            label_rect = QRectF(
                box.left(),
                max(self._display_rect.top(), box.top() - 27),
                fm.horizontalAdvance(label) + 20,
                25,
            )
            painter.fillRect(label_rect, QColor("#0284c7"))
            painter.setPen(QColor("white"))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, label)
