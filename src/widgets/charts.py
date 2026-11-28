"""Histogram and transformation-curve widgets."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from i18n import translate
from widgets.theme import DARK, LIGHT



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
