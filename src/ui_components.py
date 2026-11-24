"""Reusable widgets and visual styles for the desktop interface."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QLocale, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGraphicsItem, QGraphicsLineItem, QGraphicsPathItem,
    QGraphicsPixmapItem, QGraphicsRectItem,
    QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QSlider, QSpinBox, QWidget,
)

from catalog import Operation, Parameter
from i18n import translate


# ============================================================================ styles

def _style(c: dict[str, str]) -> str:
    return f"""
QWidget {{ color: {c['text']}; font-family: 'Segoe UI'; font-size: 10pt; }}
QMainWindow, QWidget#root {{ background: {c['window']}; }}
QLabel {{ background: transparent; }}
QFrame#card {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#panelCard {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 10px; }}
QFrame#card[section="tools"], QFrame#panelCard[panel="Original"] {{ border-top: 2px solid {c['blue']}; }}
QFrame#card[section="histogram"], QFrame#panelCard[panel="Result"] {{ border-top: 2px solid {c['purple']}; }}
QTreeWidget, QListWidget {{ background: transparent; border: none; outline: none; show-decoration-selected: 0; }}
QTreeWidget::item {{ padding: 5px 7px; border-radius: 5px; }}
QListWidget::item {{ padding: 5px 7px; border-radius: 5px; margin: 1px 2px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {c['hover']}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {c['selected']}; color: {c['selected_text']}; }}
QPushButton {{ background: {c['button']}; color: {c['text']}; border: 1px solid {c['button_border']}; border-radius: 6px; padding: 6px 11px; font-weight: 600; }}
QPushButton:hover {{ background: {c['button_hover']}; border-color: {c['focus']}; }}
QPushButton:disabled {{ color: {c['disabled_text']}; background: {c['disabled']}; border-color: {c['disabled_border']}; }}
QPushButton#primary {{ background: {c['primary']}; color: {c['primary_text']}; border-color: {c['primary']}; }}
QPushButton#primary:hover {{ background: {c['primary_hover']}; border-color: {c['primary_hover']}; }}
QPushButton#primary:disabled {{ background: {c['disabled']}; color: {c['disabled_text']}; border-color: {c['disabled']}; }}
QPushButton#viewMode:checked, QPushButton#quiet:checked {{ background: {c['checked']}; color: {c['checked_text']}; border-color: {c['focus']}; }}
QPushButton#quiet {{ background: transparent; border-color: {c['button_border']}; padding: 4px 8px; }}
QPushButton::menu-indicator {{ width: 0; }}
QSpinBox, QDoubleSpinBox, QComboBox, QLineEdit {{ background: {c['input']}; color: {c['text']}; border: 1px solid {c['input_border']}; border-radius: 6px; padding: 4px 7px; min-width: 62px; selection-background-color: {c['selection']}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {c['disabled_text']}; background: {c['disabled']}; }}
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QLineEdit:focus {{ border-color: {c['focus']}; }}
QComboBox QAbstractItemView, QMenu {{ background: {c['input']}; color: {c['text']}; selection-background-color: {c['selected']}; border: 1px solid {c['border']}; }}
QMenu::item {{ padding: 6px 18px; }}
QMenu::item:selected {{ background: {c['selected']}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QGraphicsView {{ background: {c['canvas']}; border: 1px solid {c['canvas_border']}; border-radius: 5px; }}
QLabel#muted, QCheckBox#muted {{ color: {c['muted']}; }}
QLabel:disabled {{ color: {c['disabled_text']}; }}
QLabel#eyebrow {{ color: {c['eyebrow']}; font-weight: 700; font-size: 9pt; }}
QLabel#eyebrow[panel="Result"] {{ color: {c['eyebrow_result']}; }}
QLabel#section {{ color: {c['section']}; font-weight: 700; font-size: 10pt; }}
QLabel#badge {{ color: {c['badge_text']}; background: {c['badge']}; border-radius: 8px; padding: 1px 8px; font-size: 8pt; font-weight: 600; }}
QLabel#info {{ color: {c['eyebrow']}; font-weight: 600; }}
QSplitter::handle {{ background: {c['splitter']}; width: 5px; height: 5px; border-radius: 2px; }}
QTreeView::branch, QTreeView::branch:selected, QTreeView::branch:hover {{ background: {c['card']}; }}
QSlider::groove:horizontal {{ background: {c['groove']}; height: 4px; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {c['handle']}; border: 1px solid {c['handle_border']}; width: 13px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:disabled {{ background: {c['disabled_text']}; border-color: {c['disabled_text']}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; border: none; margin: 0; }}
QScrollBar::handle:vertical {{ background: {c['scroll']}; border-radius: 4px; min-height: 25px; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; border: none; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {c['scroll']}; border-radius: 4px; min-width: 25px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QProgressBar {{ border: 1px solid {c['border']}; border-radius: 5px; background: {c['input']}; text-align: center; }}
QProgressBar::chunk {{ background: {c['primary']}; border-radius: 4px; }}
QToolTip {{ color: {c['text']}; background: {c['card']}; border: 1px solid {c['border']}; padding: 4px; }}
QTabWidget::pane {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 6px; top: -1px; }}
QTabWidget > QWidget > QWidget {{ background: {c['card']}; }}
QTabBar::tab {{ background: transparent; color: {c['muted']}; padding: 6px 14px; border: 1px solid transparent; border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; font-weight: 600; }}
QTabBar::tab:selected {{ background: {c['card']}; color: {c['eyebrow']}; border-color: {c['border']}; border-bottom-color: {c['card']}; }}
QTabBar::tab:hover:!selected {{ color: {c['text']}; }}
QTableWidget {{ background: {c['input']}; alternate-background-color: {c['panel']}; gridline-color: {c['border']}; border: 1px solid {c['border']}; border-radius: 6px; selection-background-color: {c['selected']}; selection-color: {c['selected_text']}; }}
QHeaderView::section {{ background: {c['button']}; color: {c['text']}; border: none; border-right: 1px solid {c['border']}; padding: 4px 6px; font-weight: 600; }}
QLabel#verdict {{ font-size: 20pt; font-weight: 800; border-radius: 10px; padding: 6px 14px; color: {c['muted']}; background: {c['button']}; }}
QLabel#verdict[state="pass"] {{ color: #FFFFFF; background: #1E8A4A; }}
QLabel#verdict[state="fail"] {{ color: #FFFFFF; background: #C62F2F; }}
QLabel#metric {{ font-size: 20pt; font-weight: 700; color: {c['text']}; }}
QLabel#welcomeTitle {{ font-size: 22pt; font-weight: 700; color: {c['text']}; }}
QPushButton#solutionCard {{ background: {c['card']}; border: 1px solid {c['border']}; border-radius: 12px; padding: 0; text-align: left; }}
QPushButton#solutionCard:hover {{ border: 1px solid {c['focus']}; background: {c['hover']}; }}
QLabel#cardTitle {{ font-size: 13pt; font-weight: 700; color: {c['text']}; }}
"""


DARK = dict(
    text="#E6EFF9", window="#0D1420", card="#172231", panel="#15202E", border="#304257", blue="#6FAAE2",
    purple="#9A8AD5", hover="#23364B", selected="#294C70", selected_text="#F2F8FF", button="#223246",
    button_border="#3B536D", button_hover="#2D4560", focus="#82B8EC", disabled="#1B2A3A",
    disabled_text="#6F869C", disabled_border="#2F4358", primary="#79B8EF", primary_text="#0B1A2A",
    primary_hover="#A0CDF5", checked="#27466A", checked_text="#DDEFFF", input="#1C2C3D",
    input_border="#435B73", selection="#4A719B", canvas="#0B1320", canvas_border="#2B4055", muted="#98AFC5",
    eyebrow="#8BC7FA", eyebrow_result="#B8A7F0", section="#CDE5FA", badge="#3A3366", badge_text="#D9CFFF",
    splitter="#2A3C50", groove="#41566E", handle="#87BEF0", handle_border="#B8DAFA", scroll="#58718A",
)
LIGHT = dict(
    text="#252B42", window="#DFE2ED", card="#F5F6FB", panel="#F0F2F9", border="#C5CBDF", blue="#527DDD",
    purple="#9473CC", hover="#E5EAF7", selected="#D8E3FA", selected_text="#2649A5", button="#EBEEF7",
    button_border="#BAC3DD", button_hover="#DEE6FA", focus="#5D7ED5", disabled="#EAECF3",
    disabled_text="#98A1B4", disabled_border="#D2D7E3", primary="#395FC8", primary_text="#FFFFFF",
    primary_hover="#2F50B2", checked="#D8E4FC", checked_text="#284DA8", input="#F9FAFE",
    input_border="#B9C4D9", selection="#C2D4F8", canvas="#363C4B", canvas_border="#4D596D", muted="#5F6A82",
    eyebrow="#395DB1", eyebrow_result="#7956BA", section="#3C4C75", badge="#E3D9FA", badge_text="#5B3FA0",
    splitter="#C3CADB", groove="#B6C2DA", handle="#496DD0", handle_border="#3155B0", scroll="#9AA8C4",
)
STYLE = _style(DARK)
LIGHT_STYLE = _style(LIGHT)
CANVAS = {"dark": DARK["canvas"], "light": LIGHT["canvas"]}


def to_qimage(image: np.ndarray) -> QImage:
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        height, width = image.shape
        return QImage(image.data, width, height, image.strides[0], QImage.Format_Grayscale8).copy()
    height, width = image.shape[:2]
    if image.shape[2] == 4:
        return QImage(image.data, width, height, image.strides[0], QImage.Format_BGRA8888).copy()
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


# ============================================================================ parameters

class NumberControl(QWidget):
    """Slider + spin box pair for one numeric parameter."""

    valueChanged = Signal(object)

    def __init__(self, parameter: Parameter):
        super().__init__()
        self.parameter = parameter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.slider = QSlider(Qt.Horizontal)
        self.steps = max(1, round((parameter.maximum - parameter.minimum) / parameter.step))
        self.slider.setRange(0, self.steps)
        if parameter.kind == "int":
            self.spin = QSpinBox()
            self.spin.setRange(int(parameter.minimum), int(parameter.maximum))
            self.spin.setSingleStep(int(parameter.step))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(2 if parameter.step < 0.1 else 1)
            self.spin.setRange(parameter.minimum, parameter.maximum)
            self.spin.setSingleStep(parameter.step)
        # Recompute only when typing is finished; arrows and the slider update live.
        self.spin.setKeyboardTracking(False)
        self.spin.setLocale(QLocale.c())         # "0.70" in both languages, like the formulas
        self.spin.setValue(parameter.default)
        self.slider.setValue(self._index(parameter.default))
        self.slider.valueChanged.connect(self._slider_moved)
        self.spin.valueChanged.connect(self._spin_changed)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)

    def _index(self, value) -> int:
        return round((value - self.parameter.minimum) / self.parameter.step)

    def _slider_moved(self, index: int):
        value = self.parameter.minimum + index * self.parameter.step
        if self.parameter.kind == "int":
            value = int(round(value))
        if value != self.spin.value():
            self.spin.setValue(value)

    def _spin_changed(self, value):
        if self.parameter.odd and int(value) % 2 == 0:
            # Typed even kernel sizes snap to the next valid odd size.
            snapped = int(value) + 1 if int(value) + 1 <= self.parameter.maximum else int(value) - 1
            self.spin.setValue(snapped)
            return
        self.slider.blockSignals(True)
        self.slider.setValue(self._index(value))
        self.slider.blockSignals(False)
        self.valueChanged.emit(value)

    def value(self):
        value = self.spin.value()
        return int(value) if self.parameter.kind == "int" else round(float(value), 4)

    def setValue(self, value):
        self.spin.setValue(value)


class ParameterPanel(QWidget):
    """Controls generated from an operation descriptor."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 2, 4, 2)
        self.form.setSpacing(6)
        self.form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.operation: Operation | None = None
        self.controls: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self.language = "en"

    def t(self, text: str) -> str:
        return translate(text, self.language)

    def build(self, operation: Operation | None, values: dict | None = None):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.controls.clear()
        self.labels.clear()
        self.operation = operation
        if operation is None:
            return
        for parameter in operation.parameters:
            if parameter.kind == "bool":
                # A check box carries its own label and needs a single row.
                control = QCheckBox(self.t(parameter.label))
                control.setChecked(parameter.default)
                control.toggled.connect(self._changed)
                self.form.addRow(control)
                self.controls[parameter.name] = control
                self.labels[parameter.name] = control
                continue
            label = QLabel(self.t(parameter.label))
            label.setObjectName("muted")
            if parameter.kind == "choice":
                control = QComboBox()
                for value in parameter.choices:
                    control.addItem(self.t(value), value)
                control.setCurrentIndex(parameter.choices.index(parameter.default))
                control.currentIndexChanged.connect(self._changed)
            else:
                control = NumberControl(parameter)
                control.valueChanged.connect(self._changed)
            self.form.addRow(label, control)
            self.controls[parameter.name] = control
            self.labels[parameter.name] = label
        if values:
            self.set_values(values, emit=False)
        self._update_enabled()

    def _changed(self, *_args):
        self._update_enabled()
        self.changed.emit()

    def _update_enabled(self):
        if self.operation is None:
            return
        values = self.values()
        for parameter in self.operation.parameters:
            enabled = parameter.is_enabled(values)
            self.controls[parameter.name].setEnabled(enabled)
            self.labels[parameter.name].setEnabled(enabled)
            self.controls[parameter.name].setToolTip("" if enabled else self.t("Not used with the current settings"))

    def values(self) -> dict:
        result = {}
        if self.operation is None:
            return result
        for parameter in self.operation.parameters:
            control = self.controls[parameter.name]
            if parameter.kind == "bool":
                result[parameter.name] = control.isChecked()
            elif parameter.kind == "choice":
                result[parameter.name] = control.currentData()
            else:
                result[parameter.name] = control.value()
        return result

    def set_values(self, values: dict, emit: bool = True):
        if self.operation is None:
            return
        for parameter in self.operation.parameters:
            if parameter.name not in values:
                continue
            control = self.controls[parameter.name]
            control.blockSignals(True)
            if parameter.kind == "bool":
                control.setChecked(bool(values[parameter.name]))
            elif parameter.kind == "choice":
                control.setCurrentIndex(parameter.choices.index(values[parameter.name]))
            else:
                control.spin.blockSignals(True)
                control.setValue(values[parameter.name])
                control.spin.blockSignals(False)
                control.slider.blockSignals(True)
                control.slider.setValue(control._index(values[parameter.name]))
                control.slider.blockSignals(False)
            control.blockSignals(False)
        self._update_enabled()
        if emit:
            self.changed.emit()

    def set_language(self, language: str):
        self.language = language
        if self.operation is None:
            return
        for parameter in self.operation.parameters:
            self.labels[parameter.name].setText(self.t(parameter.label))
            if parameter.kind == "choice":
                control = self.controls[parameter.name]
                control.blockSignals(True)
                for index, value in enumerate(parameter.choices):
                    control.setItemText(index, self.t(value))
                control.blockSignals(False)


# ============================================================================ analysis widgets

SERIES_COLORS = {
    "dark": {"Original": "#86BDEB", "Result": "#B5A3F1", "B": "#5A9BFF", "G": "#4CD38A", "R": "#FF6B6B", "L": "#D6E2EE"},
    "light": {"Original": "#3F64C4", "Result": "#825ABD", "B": "#2F63D8", "G": "#1E9A5A", "R": "#D23B3B", "L": "#4A5570"},
}


class HistogramView(QWidget):
    """Luminance overlay of both panels, or RGB channels of the active panel."""

    def __init__(self):
        super().__init__()
        self.series: dict[str, np.ndarray] = {}
        self.title = "LUMINANCE · ORIGINAL vs RESULT"
        self.emphasis: str | None = "Result"
        self.log_scale = False
        self.language = "en"
        self.theme = "dark"
        self.setMinimumHeight(105)

    def set_preferences(self, language: str, theme: str):
        self.language, self.theme = language, theme
        self.update()

    def set_series(self, series: dict[str, np.ndarray], title: str, emphasis: str | None = None):
        self.series, self.title, self.emphasis = series, title, emphasis
        self.update()

    def set_log_scale(self, enabled: bool):
        self.log_scale = enabled
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        light = self.theme == "light"
        colors = SERIES_COLORS[self.theme]
        painter.fillRect(self.rect(), QColor(LIGHT["card"] if light else DARK["card"]))
        area = QRectF(self.rect().adjusted(15, 23, -15, -22))
        painter.setPen(QPen(QColor("#C6CEE1" if light else "#385069"), 1))
        painter.drawRect(area)
        legend_x = area.right()
        for name, values in reversed(list(self.series.items())):
            data = np.log1p(values.astype(np.float64)) if self.log_scale else values.astype(np.float64)
            peak = max(float(data.max()), 1e-9)   # peak normalization keeps both curves legible
            points = QPolygonF([QPointF(area.left() + i * area.width() / 255, area.bottom() - v * area.height() / peak)
                                for i, v in enumerate(data)])
            painter.setPen(QPen(QColor(colors[name]), 2.3 if name == self.emphasis or self.emphasis is None else 1.2))
            painter.drawPolyline(points)
        painter.setFont(QFont("Segoe UI", 8, QFont.DemiBold))
        for name in reversed(list(self.series)):
            label = translate(name, self.language) if name in ("Original", "Result") else name
            width = painter.fontMetrics().horizontalAdvance(label)
            legend_x -= width + 16
            painter.setPen(QColor(colors[name]))
            painter.drawText(QPointF(legend_x, 15), label)
        painter.setPen(QColor("#3B4770" if light else "#DAE9F7"))
        painter.drawText(QPointF(15, 15), translate(self.title, self.language))
        painter.setPen(QColor("#68738B" if light else "#9AB3C9"))
        painter.drawText(QPointF(area.left(), area.bottom() + 15), "0")
        painter.drawText(QPointF(area.right() - 20, area.bottom() + 15), "255")
        if not self.series:
            painter.drawText(area, Qt.AlignCenter, translate("No image", self.language))


class CurveView(QWidget):
    """Transformation curve s = T(r) of the selected point operation."""

    def __init__(self):
        super().__init__()
        self.curve: np.ndarray | None = None
        self.language = "en"
        self.theme = "dark"
        self.setFixedWidth(150)
        self.setMinimumHeight(105)
        self.setToolTip("")

    def set_preferences(self, language: str, theme: str):
        self.language, self.theme = language, theme
        self.update()

    def set_curve(self, curve: np.ndarray | None):
        self.curve = curve
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        light = self.theme == "light"
        painter.fillRect(self.rect(), QColor(LIGHT["card"] if light else DARK["card"]))
        side = min(self.width() - 34, self.height() - 40)
        area = QRectF(24, 22, side, side)
        grid = QColor("#C6CEE1" if light else "#385069")
        painter.setPen(QPen(grid, 1))
        painter.drawRect(area)
        painter.setPen(QPen(grid, 1, Qt.DashLine))
        painter.drawLine(area.bottomLeft(), area.topRight())          # identity
        painter.setPen(QColor("#3B4770" if light else "#DAE9F7"))
        painter.setFont(QFont("Segoe UI", 8, QFont.DemiBold))
        painter.drawText(QPointF(4, 14), translate("CURVE s = T(r)", self.language))
        painter.setPen(QColor("#68738B" if light else "#9AB3C9"))
        painter.drawText(QPointF(area.left(), area.bottom() + 13), "r")
        painter.drawText(QPointF(8, area.top() + 8), "s")
        if self.curve is None:
            return
        points = QPolygonF([QPointF(area.left() + i * area.width() / 255, area.bottom() - int(v) * area.height() / 255)
                            for i, v in enumerate(self.curve)])
        painter.setPen(QPen(QColor(SERIES_COLORS[self.theme]["Result"]), 2.2))
        painter.drawPolyline(points)


class Debouncer:
    """Run a callback once after a burst of calls has stopped."""

    def __init__(self, parent, delay_ms: int, callback):
        self.timer = QTimer(parent)
        self.timer.setSingleShot(True)
        self.timer.setInterval(delay_ms)
        self.timer.timeout.connect(callback)

    def __call__(self, *_args):
        self.timer.start()
