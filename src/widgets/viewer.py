"""Image views: pyramid display, overlays, drawing modes, split wipe and corner handles."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap, QTransform
from PySide6.QtWidgets import (
    QFrame, QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsPathItem, QGraphicsPixmapItem,
    QGraphicsRectItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from i18n import translate
from widgets.theme import CANVAS


def to_qimage(image: np.ndarray) -> QImage:
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        height, width = image.shape
        return QImage(image.data, width, height, image.strides[0], QImage.Format_Grayscale8).copy()
    height, width = image.shape[:2]
    if image.shape[2] == 4:
        # Qt has no BGRA byte format here; convert to RGBA (OpenCV stores B, G, R, A).
        rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        return QImage(rgba.data, width, height, rgba.strides[0], QImage.Format_RGBA8888).copy()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format_RGB888).copy()


# ============================================================================ image views

class PyramidItem(QGraphicsPixmapItem):
    """Pixmap item that shows an area-averaged copy when the view is zoomed out.

    Plain bilinear scaling of a 4K image to a small panel drops thin details
    (single-pixel edges vanish). Each level halves the resolution with
    INTER_AREA; the item transform keeps scene coordinates in full-image pixels.
    """

    def __init__(self):
        super().__init__()
        self.image: np.ndarray | None = None
        self.levels: dict[int, QPixmap] = {}
        self.level: int | None = None
        self.target = (1.0, 1.0)
        self.setTransformationMode(Qt.SmoothTransformation)

    def set_image(self, image: np.ndarray, target: tuple[float, float] | None = None) -> None:
        self.image = image
        self.levels = {}
        self.level = None
        self.target = target or (float(image.shape[1]), float(image.shape[0]))
        self._show(0)

    def _pixmap(self, level: int) -> QPixmap:
        if level not in self.levels:
            image = self.image
            if level:
                h, w = image.shape[:2]
                factor = 2 ** level
                image = cv2.resize(image, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
            self.levels[level] = QPixmap.fromImage(to_qimage(image))
        return self.levels[level]

    def _show(self, level: int) -> None:
        pixmap = self._pixmap(level)
        self.setPixmap(pixmap)
        self.level = level
        self.setTransform(QTransform.fromScale(self.target[0] / pixmap.width(), self.target[1] / pixmap.height()))

    def update_for(self, device_scale: float) -> None:
        """``device_scale`` = physical screen pixels per scene unit."""
        if self.image is None:
            return
        h, w = self.image.shape[:2]
        per_pixel = device_scale * self.target[0] / w      # screen pixels per source pixel
        level = 0
        while per_pixel * 2 ** (level + 1) <= 1.0 and min(w, h) // 2 ** (level + 1) >= 16:
            level += 1
        if level != self.level:
            self._show(level)
        self.setTransformationMode(Qt.FastTransformation if per_pixel >= 2 else Qt.SmoothTransformation)


class BaseView(QGraphicsView):
    selected = Signal(str)
    zoom_requested = Signal(float)
    pixel_hovered = Signal(str, int, int)
    image_dropped = Signal(str)
    point_clicked = Signal(str, float, float)       # fractions of the image size
    viewport_moved = Signal(str, float, float)      # view center as image fractions
    zoom_changed = Signal(str, float)
    roi_drawn = Signal(str, float, float, float, float)     # x, y, width, height in image pixels
    line_drawn = Signal(str, float, float, float, float)    # x1, y1, x2, y2 in image pixels

    MIN_ZOOM, MAX_ZOOM = 0.02, 32.0
    TOOL_MODES = ("pan", "roi", "line")

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setAlignment(Qt.AlignCenter)
        self.fit_mode = True
        self.language = "en"
        self.theme = "dark"
        self.syncing = False
        self._press = None
        self.tool_mode = "pan"
        self._draft: QGraphicsItem | None = None      # rubber band or line being drawn
        self._draft_start: QPointF | None = None
        self.overlays: dict[str, list[QGraphicsItem]] = {}
        self.setBackgroundBrush(QColor(CANVAS["dark"]))

    # -- drawing modes and overlays
    def set_tool_mode(self, mode: str):
        if mode not in self.TOOL_MODES:
            raise ValueError(mode)
        self.tool_mode = mode
        self.setDragMode(QGraphicsView.ScrollHandDrag if mode == "pan" else QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.OpenHandCursor if mode == "pan" else Qt.CrossCursor)

    def set_overlay(self, key: str, items: list[QGraphicsItem]):
        """Replace the overlay layer ``key`` (scene coordinates = image pixels)."""
        self.clear_overlay(key)
        for item in items:
            item.setZValue(10)
            self.scene_obj.addItem(item)
        self.overlays[key] = list(items)

    def clear_overlay(self, key: str | None = None):
        for name in ([key] if key else list(self.overlays)):
            for item in self.overlays.pop(name, []):
                self.scene_obj.removeItem(item)

    def _scene_point(self, position) -> QPointF:
        size = self.content_size() or (0.0, 0.0)
        point = self.mapToScene(position)
        return QPointF(min(max(point.x(), 0.0), size[0]), min(max(point.y(), 0.0), size[1]))

    def _start_draft(self, position):
        self._draft_start = self._scene_point(position)
        pen = QPen(QColor("#FFD54A"), 2, Qt.DashLine)
        pen.setCosmetic(True)
        if self.tool_mode == "roi":
            self._draft = QGraphicsRectItem(QRectF(self._draft_start, self._draft_start))
        else:
            self._draft = QGraphicsLineItem(QLineF(self._draft_start, self._draft_start))
        self._draft.setPen(pen)
        self._draft.setZValue(20)
        self.scene_obj.addItem(self._draft)

    def _update_draft(self, position):
        end = self._scene_point(position)
        if isinstance(self._draft, QGraphicsRectItem):
            self._draft.setRect(QRectF(self._draft_start, end).normalized())
        else:
            self._draft.setLine(QLineF(self._draft_start, end))

    def _finish_draft(self, position):
        end = self._scene_point(position)
        start = self._draft_start
        self.scene_obj.removeItem(self._draft)
        self._draft, self._draft_start = None, None
        if self.tool_mode == "roi":
            rect = QRectF(start, end).normalized()
            if rect.width() >= 2 and rect.height() >= 2:
                self.roi_drawn.emit(self.name, rect.x(), rect.y(), rect.width(), rect.height())
        elif QLineF(start, end).length() >= 2:
            self.line_drawn.emit(self.name, start.x(), start.y(), end.x(), end.y())

    # -- content
    def content_size(self) -> tuple[float, float] | None:
        raise NotImplementedError

    def pyramid_items(self) -> list[PyramidItem]:
        return []

    def has_content(self) -> bool:
        return self.content_size() is not None

    # -- preferences
    def set_theme(self, theme: str):
        self.theme = theme
        self.setBackgroundBrush(QColor(CANVAS[theme]))
        self.viewport().update()

    def set_language(self, language: str):
        self.language = language
        self.viewport().update()

    # -- zoom and pan
    @property
    def zoom(self) -> float:
        return self.transform().m11()

    def _transform_changed(self):
        scale = self.zoom * self.devicePixelRatioF()
        for item in self.pyramid_items():
            item.update_for(scale)
        self.zoom_changed.emit(self.name, self.zoom)
        self.viewport().update()

    def fit_image(self):
        self.fit_mode = True
        size = self.content_size()
        if not size:
            return
        viewport = self.viewport().size()
        scale = min(1.0, max(0.01, (viewport.width() - 24) / size[0]), max(0.01, (viewport.height() - 24) / size[1]))
        self.setTransform(QTransform.fromScale(scale, scale))
        self.centerOn(size[0] / 2, size[1] / 2)
        self._transform_changed()

    def set_zoom(self, multiplier: float):
        if not self.has_content():
            return
        self.fit_mode = False
        desired = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self.zoom * multiplier))
        self.scale(desired / self.zoom, desired / self.zoom)
        self._transform_changed()

    def set_absolute_zoom(self, value: float):
        if self.has_content():
            self.set_zoom(value / self.zoom)

    def center_fraction(self) -> tuple[float, float] | None:
        size = self.content_size()
        if not size:
            return None
        center = self.mapToScene(self.viewport().rect().center())
        return center.x() / size[0], center.y() / size[1]

    def center_on_fraction(self, fx: float, fy: float):
        size = self.content_size()
        if size:
            self.syncing = True
            self.centerOn(fx * size[0], fy * size[1])
            self.syncing = False

    def scrollContentsBy(self, dx: int, dy: int):
        super().scrollContentsBy(dx, dy)
        if not self.syncing:
            center = self.center_fraction()
            if center:
                self.viewport_moved.emit(self.name, *center)

    def wheelEvent(self, event):
        if not self.has_content():
            return super().wheelEvent(event)
        self.zoom_requested.emit(1.18 if event.angleDelta().y() > 0 else 1 / 1.18)
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit_image()

    # -- mouse
    def scene_pixel(self, position) -> tuple[int, int] | None:
        size = self.content_size()
        if not size:
            return None
        point = self.mapToScene(position)
        x, y = math.floor(point.x()), math.floor(point.y())
        return (x, y) if 0 <= x < size[0] and 0 <= y < size[1] else None

    def mousePressEvent(self, event):
        self.selected.emit(self.name)
        if self.tool_mode != "pan" and event.button() == Qt.LeftButton and self.has_content():
            self._start_draft(event.position().toPoint())
            event.accept()
            return
        self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._draft is not None and event.button() == Qt.LeftButton:
            self._finish_draft(event.position().toPoint())
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if self._press is not None and event.button() == Qt.LeftButton:
            moved = (event.position().toPoint() - self._press).manhattanLength()
            pixel = self.scene_pixel(event.position().toPoint())
            size = self.content_size()
            if moved < 4 and pixel and size:
                self.point_clicked.emit(self.name, (pixel[0] + 0.5) / size[0], (pixel[1] + 0.5) / size[1])
        self._press = None

    def mouseMoveEvent(self, event):
        pixel = self.scene_pixel(event.position().toPoint())
        if pixel:
            self.pixel_hovered.emit(self.name, *pixel)
        if self._draft is not None:
            self._update_draft(event.position().toPoint())
            event.accept()
            return
        super().mouseMoveEvent(event)

    # -- drag and drop
    def _local_file(self, event) -> str | None:
        data = event.mimeData()
        if data.hasUrls() and data.urls() and data.urls()[0].isLocalFile():
            return data.urls()[0].toLocalFile()
        return None

    def dragEnterEvent(self, event):
        if self._local_file(event):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event):
        path = self._local_file(event)
        if path:
            self.image_dropped.emit(path)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    # -- empty state
    def empty_text(self) -> tuple[str, str]:
        return "Drop an image to begin", "or use Open image"

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.has_content():
            return
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing)
        fg = QColor("#90ADC8" if self.theme == "dark" else "#CBD5EA")
        painter.setPen(QPen(fg, 2))
        center = self.viewport().rect().center()
        box = QRectF(center.x() - 28, center.y() - 65, 56, 43)
        painter.drawRoundedRect(box, 7, 7)
        painter.drawLine(int(box.left() + 10), int(box.bottom() - 10), int(box.left() + 23), int(box.top() + 18))
        painter.drawLine(int(box.left() + 23), int(box.top() + 18), int(box.right() - 9), int(box.bottom() - 10))
        title, hint = self.empty_text()
        painter.setFont(QFont("Segoe UI", 11, QFont.DemiBold))
        painter.drawText(QRectF(15, center.y() - 10, self.viewport().width() - 30, 28), Qt.AlignCenter, translate(title, self.language))
        painter.setFont(QFont("Segoe UI", 9))
        painter.drawText(QRectF(15, center.y() + 19, self.viewport().width() - 30, 25), Qt.AlignCenter, translate(hint, self.language))


def overlay_pen(color: str, width: float = 2.0, dashed: bool = False) -> QPen:
    """A pen whose width stays constant on screen at every zoom level."""
    pen = QPen(QColor(color), width, Qt.DashLine if dashed else Qt.SolidLine)
    pen.setCosmetic(True)
    return pen


def path_item(polygons, color: str, width: float = 2.0, closed: bool = True, fill: str | None = None,
              dashed: bool = False) -> QGraphicsPathItem:
    """One path item for many polygons (thousands of contours stay fast)."""
    path = QPainterPath()
    for points in polygons:
        points = np.asarray(points, np.float64).reshape(-1, 2)
        if len(points) == 0:
            continue
        path.moveTo(*points[0])
        for x, y in points[1:]:
            path.lineTo(x, y)
        if closed:
            path.closeSubpath()
    item = QGraphicsPathItem(path)
    item.setPen(overlay_pen(color, width, dashed))
    item.setBrush(QColor(fill) if fill else Qt.NoBrush)
    return item


class LabelItem(QGraphicsItem):
    """A small text badge anchored at an image point; its size ignores zoom."""

    def __init__(self, x: float, y: float, text: str, color: str = "#FFFFFF", background: str = "#101828"):
        super().__init__()
        self.text, self.color, self.background = text, QColor(color), QColor(background)
        self.background.setAlpha(190)
        self.font = QFont("Segoe UI", 8, QFont.Bold)
        width = QFontMetrics(self.font).horizontalAdvance(text) + 8
        self.box = QRectF(-width / 2, -9, width, 16)
        self.setPos(x, y)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)

    def boundingRect(self) -> QRectF:
        return self.box

    def paint(self, painter: QPainter, _option, _widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self.background)
        painter.drawRoundedRect(self.box, 4, 4)
        painter.setFont(self.font)
        painter.setPen(self.color)
        painter.drawText(self.box, Qt.AlignCenter, self.text)


class ImageView(BaseView):
    """One image panel (Original or Result)."""

    def __init__(self, name: str):
        super().__init__(name)
        self.image: np.ndarray | None = None
        self.item = PyramidItem()
        self.item.setVisible(False)
        self.scene_obj.addItem(self.item)

    def content_size(self):
        return None if self.image is None else (float(self.image.shape[1]), float(self.image.shape[0]))

    def pyramid_items(self):
        return [self.item] if self.image is not None else []

    def empty_text(self):
        if self.name == "Original":
            return "Drop an image to begin", "or use Open image"
        return "The result appears here", "Choose a tool to preview it"

    def set_image(self, image: np.ndarray | None):
        if image is self.image:
            return
        previous = self.content_size()
        self.image = image
        if image is None:
            self.clear_overlay()
            self.item.setVisible(False)
            self.scene_obj.setSceneRect(QRectF())
            self.resetTransform()
            self.fit_mode = True
            self.viewport().update()
            return
        self.item.set_image(image)
        self.item.setVisible(True)
        self.scene_obj.setSceneRect(QRectF(0, 0, image.shape[1], image.shape[0]))
        if self.fit_mode or previous != self.content_size():
            self.fit_image()          # a new size (or fit mode) re-fits the panel
        else:
            self._transform_changed()  # same size: keep the user's zoom and position


class SplitView(BaseView):
    """Before/after wipe: Original on the left of a draggable divider, Result on the right."""

    split_changed = Signal(float)

    def __init__(self):
        super().__init__("Split")
        self.original: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self.fraction = 0.5
        self._dragging = False
        self.original_item = PyramidItem()
        self.clip = QGraphicsRectItem()
        self.clip.setPen(Qt.NoPen)
        self.clip.setFlag(QGraphicsItem.ItemClipsChildrenToShape, True)
        self.result_item = PyramidItem()
        self.result_item.setParentItem(self.clip)
        self.scene_obj.addItem(self.original_item)
        self.scene_obj.addItem(self.clip)
        self.original_item.setVisible(False)
        self.clip.setVisible(False)

    def content_size(self):
        reference = self.result if self.result is not None else self.original
        return None if reference is None else (float(reference.shape[1]), float(reference.shape[0]))

    def pyramid_items(self):
        items = []
        if self.original is not None:
            items.append(self.original_item)
        if self.result is not None:
            items.append(self.result_item)
        return items

    def set_images(self, original: np.ndarray | None, result: np.ndarray | None):
        if original is self.original and result is self.result:
            return
        previous = self.content_size()
        self.original, self.result = original, result
        size = self.content_size()
        if size is None:
            self.original_item.setVisible(False)
            self.clip.setVisible(False)
            self.scene_obj.setSceneRect(QRectF())
            self.resetTransform()
            self.fit_mode = True
            self.viewport().update()
            return
        # Same size: both halves line up pixel for pixel. Different size (e.g. after a
        # perspective correction): the original keeps its aspect ratio, centered in the frame.
        if original is not None:
            oh, ow = original.shape[:2]
            if (float(ow), float(oh)) == size:
                self.original_item.set_image(original, size)
                self.original_item.setPos(0, 0)
            else:
                fit = min(size[0] / ow, size[1] / oh)
                target = (ow * fit, oh * fit)
                self.original_item.set_image(original, target)
                self.original_item.setPos((size[0] - target[0]) / 2, (size[1] - target[1]) / 2)
        self.original_item.setVisible(original is not None)
        if result is not None:
            self.result_item.set_image(result, size)
        self.clip.setVisible(result is not None)
        self.scene_obj.setSceneRect(QRectF(0, 0, *size))
        self._update_clip()
        if self.fit_mode or previous != size:
            self.fit_image()
        else:
            self._transform_changed()

    def _update_clip(self):
        size = self.content_size()
        if size:
            x = self.fraction * size[0]
            self.clip.setRect(QRectF(x, 0, size[0] - x, size[1]))
        self.viewport().update()

    def set_fraction(self, fraction: float):
        self.fraction = max(0.0, min(1.0, fraction))
        self._update_clip()
        self.split_changed.emit(self.fraction)

    def _divider_x(self) -> float | None:
        size = self.content_size()
        if not size:
            return None
        return self.mapFromScene(QPointF(self.fraction * size[0], 0)).x()

    def _near_divider(self, position) -> bool:
        x = self._divider_x()
        return x is not None and abs(position.x() - x) <= 10

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._near_divider(event.position()):
            self._dragging = True
            self.setDragMode(QGraphicsView.NoDrag)
            self.selected.emit("Result")
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        size = self.content_size()
        if self._dragging and size:
            self.set_fraction(self.mapToScene(event.position().toPoint()).x() / size[0])
            event.accept()
            return
        self.viewport().setCursor(Qt.SplitHCursor if self._near_divider(event.position()) else Qt.OpenHandCursor)
        pixel = self.scene_pixel(event.position().toPoint())
        if pixel:
            self.pixel_hovered.emit("Result", *pixel)
        QGraphicsView.mouseMoveEvent(self, event)

    def mouseReleaseEvent(self, event):
        if self._dragging:
            self._dragging = False
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def drawForeground(self, painter: QPainter, rect: QRectF):
        super().drawForeground(painter, rect)
        x = self._divider_x()
        if x is None or self.result is None:
            return
        painter.save()
        painter.resetTransform()
        height = self.viewport().height()
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor(0, 0, 0, 120), 4))
        painter.drawLine(QPointF(x, 0), QPointF(x, height))
        painter.setPen(QPen(QColor("#FFFFFF"), 2))
        painter.drawLine(QPointF(x, 0), QPointF(x, height))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(QPointF(x, height / 2), 9, 9)
        painter.setPen(QPen(QColor("#1A2333"), 2))
        mid = height / 2
        for direction in (-1, 1):
            painter.drawLine(QPointF(x + direction * 2, mid - 4), QPointF(x + direction * 5, mid))
            painter.drawLine(QPointF(x + direction * 5, mid), QPointF(x + direction * 2, mid + 4))
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        for text, left in ((translate("Original", self.language).upper(), True), (translate("Result", self.language).upper(), False)):
            width = painter.fontMetrics().horizontalAdvance(text) + 14
            box = QRectF(x - width - 8 if left else x + 8, 8, width, 20)
            path = QPainterPath()
            path.addRoundedRect(box, 6, 6)
            painter.fillPath(path, QColor(10, 16, 28, 170))
            painter.setPen(QColor("#E6EFF9"))
            painter.drawText(box, Qt.AlignCenter, text)
        painter.restore()

    def empty_text(self):
        return "Drop an image to begin", "or use Open image"


# ============================================================================ corner handles

class HandleItem(QGraphicsEllipseItem):
    """A draggable corner handle whose size stays constant at every zoom level."""

    RADIUS = 9

    def __init__(self, editor: "QuadEditor", index: int):
        r = self.RADIUS
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.editor, self.index = editor, index
        self.setFlag(QGraphicsItem.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges, True)
        self.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        self.setCursor(Qt.SizeAllCursor)
        self.setBrush(QColor("#4FD1C5"))
        self.setPen(QPen(QColor("#0B1320"), 2))
        self.setZValue(30)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionChange:
            return self.editor.clamp(value)
        if change == QGraphicsItem.ItemPositionHasChanged:
            self.editor.handle_moved()
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.editor.released.emit()


class QuadEditor(QObject):
    """Four draggable corners (TL, TR, BR, BL) with the outline between them on an ImageView."""

    changed = Signal()      # while a handle moves
    released = Signal()     # a drag finished

    def __init__(self, view: "ImageView"):
        super().__init__(view)
        self.view = view
        self.handles: list[HandleItem] = []
        self.outline: QGraphicsPathItem | None = None
        self._placing = False

    @property
    def active(self) -> bool:
        return bool(self.handles)

    def set_corners(self, corners) -> None:
        if not self.handles:
            self.outline = QGraphicsPathItem()
            self.outline.setPen(overlay_pen("#4FD1C5", 2))
            self.outline.setBrush(QColor(79, 209, 197, 40))
            self.outline.setZValue(25)
            self.view.scene_obj.addItem(self.outline)
            self.handles = [HandleItem(self, index) for index in range(4)]
            for handle in self.handles:
                self.view.scene_obj.addItem(handle)
        self._placing = True
        for handle, (x, y) in zip(self.handles, np.asarray(corners, np.float64)):
            handle.setPos(float(x), float(y))
        self._placing = False
        self._redraw()

    def corners(self) -> np.ndarray:
        return np.array([[handle.pos().x(), handle.pos().y()] for handle in self.handles], np.float32)

    def clear(self) -> None:
        for item in [*self.handles, self.outline]:
            if item is not None and item.scene() is not None:
                item.scene().removeItem(item)
        self.handles, self.outline = [], None

    def clamp(self, point: QPointF) -> QPointF:
        size = self.view.content_size() or (1.0, 1.0)
        return QPointF(min(max(point.x(), -0.25 * size[0]), 1.25 * size[0]),
                       min(max(point.y(), -0.25 * size[1]), 1.25 * size[1]))

    def handle_moved(self) -> None:
        if self._placing or not self.handles:
            return
        self._redraw()
        self.changed.emit()

    def _redraw(self) -> None:
        if self.outline is None or len(self.handles) < 4:
            return
        path = QPainterPath()
        points = [handle.pos() for handle in self.handles]
        path.moveTo(points[0])
        for point in points[1:]:
            path.lineTo(point)
        path.closeSubpath()
        self.outline.setPath(path)


# ============================================================================ viewer panel

VIEW_MODES = (("compare", "Compare"), ("split", "Split"), ("original", "Original only"), ("result", "Result only"))


class ViewerPanel(QWidget):
    """The shared image area: view modes, zoom, region of interest and the three views.

    Workspaces choose which modes make sense, draw their overlays on the views
    and decide what the Result view shows; the panel itself holds no workflow logic.
    """

    roi_drawn = Signal(str, float, float, float, float)
    line_drawn = Signal(str, float, float, float, float)
    point_clicked = Signal(str, float, float)
    pixel_hovered = Signal(str, int, int)
    image_dropped = Signal(str)
    active_changed = Signal(str)
    roi_mode_toggled = Signal(bool)
    clear_roi_requested = Signal()
    drawer_toggled = Signal(bool)

    def __init__(self):
        super().__init__()
        self.language, self.mode, self.active = "en", "compare", "Result"
        self.heading_texts = ("Original", "Result")
        self._syncing = False
        self._original = self._result = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.mode_buttons: dict[str, QPushButton] = {}
        for mode, _label in VIEW_MODES:
            button = QPushButton()
            button.setObjectName("viewMode")
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, choice=mode: self.set_mode(choice))
            self.mode_buttons[mode] = button
            bar.addWidget(button)
        bar.addSpacing(10)
        self.roi_button = QPushButton()
        self.roi_button.setObjectName("viewMode")
        self.roi_button.setCheckable(True)
        self.roi_button.toggled.connect(self.roi_mode_toggled)
        self.clear_roi_button = QPushButton("×")
        self.clear_roi_button.setObjectName("quiet")
        self.clear_roi_button.setFixedWidth(30)
        self.clear_roi_button.clicked.connect(self.clear_roi_requested)
        bar.addWidget(self.roi_button)
        bar.addWidget(self.clear_roi_button)
        bar.addStretch()
        self.zoom_out = QPushButton("−")
        self.zoom_label = QLabel("—")
        self.zoom_in = QPushButton("+")
        self.actual = QPushButton("1:1")
        self.fit = QPushButton("⤢")
        for button in (self.zoom_out, self.zoom_in, self.actual, self.fit):
            button.setObjectName("quiet")
        self.zoom_out.setFixedWidth(32)
        self.zoom_in.setFixedWidth(32)
        self.zoom_label.setObjectName("muted")
        self.zoom_label.setMinimumWidth(46)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_out.clicked.connect(lambda: self.zoom_all(1 / 1.25))
        self.zoom_in.clicked.connect(lambda: self.zoom_all(1.25))
        self.actual.clicked.connect(self.actual_size)
        self.fit.clicked.connect(self.fit_all)
        self.drawer_button = QPushButton()
        self.drawer_button.setObjectName("viewMode")
        self.drawer_button.setCheckable(True)
        self.drawer_button.toggled.connect(self.drawer_toggled)
        for widget in (self.zoom_out, self.zoom_label, self.zoom_in, self.actual, self.fit):
            bar.addWidget(widget)
        bar.addSpacing(10)
        bar.addWidget(self.drawer_button)
        layout.addLayout(bar)
        self.views: dict[str, ImageView] = {"Original": ImageView("Original"), "Result": ImageView("Result")}
        self.split_view = SplitView()
        self.cards: dict[str, QFrame] = {}
        self.headings: dict[str, QLabel] = {}
        self.details: dict[str, QLabel] = {}
        self.badges: dict[str, QLabel] = {}
        self.panels = QSplitter(Qt.Horizontal)
        self.panels.setChildrenCollapsible(False)
        for name, view in (("Original", self.views["Original"]), ("Result", self.views["Result"]), ("Split", self.split_view)):
            self.panels.addWidget(self._card(name, view))
        layout.addWidget(self.panels, 1)
        for view in (*self.views.values(), self.split_view):
            view.selected.connect(self._select)
            view.zoom_requested.connect(self.zoom_all)
            view.pixel_hovered.connect(self.pixel_hovered)
            view.image_dropped.connect(self.image_dropped)
            view.point_clicked.connect(self.point_clicked)
            view.zoom_changed.connect(self._zoom_changed)
        for view in self.views.values():
            view.viewport_moved.connect(self._sync_pan)
            view.roi_drawn.connect(self.roi_drawn)
            view.line_drawn.connect(self.line_drawn)
        self.quad = QuadEditor(self.views["Original"])
        self.set_mode("compare")
        self.retranslate()

    def _card(self, name: str, view) -> QFrame:
        card = QFrame()
        card.setObjectName("panelCard")
        card.setProperty("panel", "Result" if name == "Split" else name)
        box = QVBoxLayout(card)
        box.setContentsMargins(8, 6, 8, 8)
        box.setSpacing(4)
        top = QHBoxLayout()
        heading = QLabel()
        heading.setObjectName("eyebrow")
        heading.setProperty("panel", "Result" if name == "Split" else name)
        badge = QLabel()
        badge.setObjectName("badge")
        badge.setVisible(False)
        detail = QLabel()
        detail.setObjectName("muted")
        top.addWidget(heading)
        top.addWidget(badge)
        top.addStretch()
        top.addWidget(detail)
        box.addLayout(top)
        box.addWidget(view, 1)
        self.cards[name], self.headings[name], self.details[name], self.badges[name] = card, heading, detail, badge
        return card

    # ------------------------------------------------------------------ content
    @property
    def result_view(self) -> "ImageView":
        return self.views["Result"]

    def set_images(self, original, result) -> None:
        self.views["Original"].set_image(original)
        self.views["Result"].set_image(result)
        if self.mode == "split":
            self.split_view.set_images(original, result)
        for name, image in (("Original", original), ("Result", result), ("Split", result)):
            if image is None:
                self.details[name].setText("")
            else:
                kind = "Gray" if image.ndim == 2 else "BGRA" if image.shape[2] == 4 else "Color"
                self.details[name].setText(f"{image.shape[1]} × {image.shape[0]} · {translate(kind, self.language)}")
        self._original, self._result = original, result

    def set_headings(self, original: str, result: str) -> None:
        """Workspace-specific titles, e.g. Reference / Test image (English, translated here)."""
        self.heading_texts = (original, result)
        self.retranslate()

    def set_updating(self, updating: bool) -> None:
        for name in ("Result", "Split"):
            self.badges[name].setVisible(updating)

    def set_modes(self, modes: tuple[str, ...], default: str) -> None:
        for mode, button in self.mode_buttons.items():
            button.setVisible(mode in modes)
        self.set_mode(default)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.cards["Original"].setVisible(mode in ("compare", "original"))
        self.cards["Result"].setVisible(mode in ("compare", "result"))
        self.cards["Split"].setVisible(mode == "split")
        for key, button in self.mode_buttons.items():
            button.setChecked(key == mode)
        if mode == "compare":
            half = max(1, self.panels.width() // 2)
            self.panels.setSizes([half, half, 0])
        if mode == "split":
            self.split_view.set_images(self._original, self._result)
        QTimer.singleShot(0, self.fit_all)

    def set_roi_available(self, available: bool, has_roi: bool) -> None:
        self.roi_button.setVisible(available)
        self.clear_roi_button.setVisible(available and has_roi)
        if not available and self.roi_button.isChecked():
            self.roi_button.setChecked(False)

    def set_drawer_available(self, available: bool) -> None:
        self.drawer_button.setVisible(available)

    def set_tool_mode(self, mode: str) -> None:
        for view in self.views.values():
            view.set_tool_mode(mode)

    def clear_overlays(self) -> None:
        for view in self.views.values():
            view.clear_overlay()
        self.quad.clear()

    # ------------------------------------------------------------------ zoom and pan
    def visible_views(self):
        views = [view for name, view in self.views.items() if self.cards[name].isVisible()]
        return views + ([self.split_view] if self.cards["Split"].isVisible() else [])

    def zoom_all(self, factor: float) -> None:
        for view in (*self.views.values(), self.split_view):
            view.set_zoom(factor)

    def actual_size(self) -> None:
        for view in (*self.views.values(), self.split_view):
            view.set_absolute_zoom(1.0)

    def fit_all(self) -> None:
        for view in (*self.views.values(), self.split_view):
            view.fit_image()

    def _zoom_changed(self, name: str, zoom: float) -> None:
        visible = self.visible_views()
        if visible and name == visible[-1].name:
            self.zoom_label.setText(f"{zoom * 100:.0f}%")

    def _sync_pan(self, name: str, fx: float, fy: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        for other, view in self.views.items():
            if other != name:
                view.center_on_fraction(fx, fy)
        self._syncing = False

    def _select(self, name: str) -> None:
        self.active = "Original" if name == "Original" else "Result"
        self.active_changed.emit(self.active)

    # ------------------------------------------------------------------ preferences
    def set_language(self, language: str) -> None:
        self.language = language
        for view in (*self.views.values(), self.split_view):
            view.set_language(language)
        self.retranslate()

    def set_theme(self, theme: str) -> None:
        for view in (*self.views.values(), self.split_view):
            view.set_theme(theme)

    def retranslate(self) -> None:
        t = lambda text: translate(text, self.language)  # noqa: E731
        for mode, label in VIEW_MODES:
            self.mode_buttons[mode].setText(t(label))
        self.mode_buttons["compare"].setToolTip("Ctrl+1")
        self.mode_buttons["split"].setToolTip("Ctrl+2")
        self.mode_buttons["original"].setToolTip("Ctrl+3")
        self.mode_buttons["result"].setToolTip("Ctrl+4")
        self.roi_button.setText(t("ROI"))
        self.roi_button.setToolTip(t("Draw a region of interest: tools, measurements and inspection use only that area"))
        self.clear_roi_button.setToolTip(t("Clear the region of interest"))
        self.zoom_in.setToolTip(t("Zoom in") + " (Ctrl++)")
        self.zoom_out.setToolTip(t("Zoom out") + " (Ctrl+-)")
        self.actual.setToolTip(t("Actual pixels (100%)"))
        self.fit.setToolTip(t("Fit to window") + " (Ctrl+0)")
        self.drawer_button.setText(t("Results"))
        self.drawer_button.setToolTip(t("Show or hide the results area"))
        self.headings["Original"].setText(t(self.heading_texts[0]).upper())
        self.headings["Result"].setText(t(self.heading_texts[1]).upper())
        self.headings["Split"].setText(t("Before / after").upper())
        for name in ("Result", "Split"):
            self.badges[name].setText(t("Updating…"))
