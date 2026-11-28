"""Small shared widgets: step headers, info tips, scrolling columns, sortable tables."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)


class Debouncer:
    """Run a callback once after a burst of calls has stopped.

    With ``throttle=True`` it runs at most once per ``delay_ms`` while calls keep
    coming (the first call schedules, later ones do not push the run back), so a
    preview follows a slider that is being dragged instead of waiting for the
    mouse to stop.
    """

    def __init__(self, parent, delay_ms: int, callback, throttle: bool = False):
        self.timer = QTimer(parent)
        self.timer.setSingleShot(True)
        self.timer.setInterval(delay_ms)
        self.timer.timeout.connect(callback)
        self.throttle = throttle

    def __call__(self, *_args):
        if self.throttle and self.timer.isActive():
            return
        self.timer.start()

    def stop(self):
        self.timer.stop()


class InfoTip(QLabel):
    """A small ⓘ whose tooltip carries the explanation (instead of a paragraph on screen)."""

    def __init__(self, text: str = ""):
        super().__init__("ⓘ")
        self.setObjectName("tip")
        self.setCursor(Qt.WhatsThisCursor)
        self.setToolTip(text)


class StepHeader(QWidget):
    """Numbered step title, e.g. ① Objects ⓘ."""

    def __init__(self, number: int | None = None):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 6, 0, 2)
        row.setSpacing(7)
        self.number = QLabel(str(number) if number else "")
        self.number.setObjectName("stepNumber")
        self.number.setFixedSize(20, 20)
        self.number.setAlignment(Qt.AlignCenter)
        self.number.setVisible(number is not None)
        self.title = QLabel()
        self.title.setObjectName("stepTitle")
        self.tip = InfoTip()
        self.tip.setVisible(False)
        row.addWidget(self.number)
        row.addWidget(self.title)
        row.addWidget(self.tip)
        row.addStretch()

    def set_text(self, title: str, tip: str = "") -> None:
        self.title.setText(title)
        self.tip.setToolTip(tip)
        self.tip.setVisible(bool(tip))


def column(margins=(12, 8, 12, 12), spacing: int = 6) -> tuple[QWidget, QVBoxLayout]:
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return widget, layout


def scrolling(content: QWidget) -> QScrollArea:
    """A vertical-only scroll area: controls scroll instead of being squeezed."""
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    return area


def spin(minimum: int, maximum: int, value: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


def fmt(value: float, digits: int = 2) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return f"{value:,.{digits}f}"


class NumericItem(QTableWidgetItem):
    """Table cell that sorts by its number, not by its text."""

    def __init__(self, value: float, digits: int = 2):
        super().__init__(str(value) if isinstance(value, int) else fmt(value, digits))
        self.value = value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        return self.value < getattr(other, "value", 0)


def table(columns: int) -> QTableWidget:
    widget = QTableWidget(0, columns)
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectRows)
    widget.setSelectionMode(QAbstractItemView.SingleSelection)
    widget.verticalHeader().setVisible(False)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    widget.setSortingEnabled(True)
    return widget


def selected_id(widget: QTableWidget) -> int | None:
    rows = widget.selectionModel().selectedRows()
    return int(widget.item(rows[0].row(), 0).value) if rows else None
