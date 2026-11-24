"""Workflow panels of the bottom dock and the welcome screen.

Each panel owns only its controls and presentation; the main window runs the
computations on worker threads and draws overlays on the image views.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from analysis import SOURCES, UNITS, AnalysisSettings, Calibration, Measurement
from i18n import translate
from inspection import InspectionResult, InspectionSettings
from metrics import Quality
from presets import SOLUTIONS


def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    return spin


def _fmt(value: float, digits: int = 2) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    return f"{value:,.{digits}f}"


class NumericItem(QTableWidgetItem):
    """Table cell that sorts by its number, not by its text."""

    def __init__(self, value: float, digits: int = 2):
        super().__init__(str(value) if isinstance(value, int) else _fmt(value, digits))
        self.value = value
        self.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)

    def __lt__(self, other):
        return self.value < getattr(other, "value", 0)


class Panel(QWidget):
    def __init__(self):
        super().__init__()
        self.language = "en"

    def t(self, text: str) -> str:
        return translate(text, self.language)

    def set_language(self, language: str):
        self.language = language
        self.retranslate()

    def retranslate(self):
        raise NotImplementedError


def _controls_column(content: QWidget, width: int = 372) -> QScrollArea:
    """Fixed-width control column that scrolls instead of squeezing when the dock is low."""
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setFixedWidth(width)
    return area


def _table(columns: int) -> QTableWidget:
    table = QTableWidget(0, columns)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.setSortingEnabled(True)
    return table


# ============================================================================ measure

class MeasurePanel(Panel):
    measure_requested = Signal()
    export_requested = Signal()
    draw_scale_requested = Signal()
    object_selected = Signal(int)          # object id

    def __init__(self):
        super().__init__()
        self.measurement: Measurement | None = None
        self.split_level = AnalysisSettings().split_level   # set by solutions; no control of its own
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        controls = QWidget()
        form = QFormLayout(controls)
        form.setContentsMargins(0, 0, 8, 0)
        form.setSpacing(5)
        self.source = QComboBox()
        for source in SOURCES:
            self.source.addItem(source, source)
        self.dark = QCheckBox()
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self.dark)
        self.source_label = QLabel()
        form.addRow(self.source_label, source_row)
        self.min_area, self.max_area = _spin(0, 10_000_000, 20), _spin(0, 10_000_000, 0)
        self.exclude_border = QCheckBox()
        self.exclude_border.setChecked(True)
        area_row = QHBoxLayout()
        for widget in (self.min_area, QLabel("–"), self.max_area, self.exclude_border):
            area_row.addWidget(widget)
        self.area_label = QLabel()
        form.addRow(self.area_label, area_row)
        self.scale = QDoubleSpinBox()
        self.scale.setLocale(QLocale.c())
        self.scale.setDecimals(6)
        self.scale.setRange(1e-6, 1e6)
        self.scale.setValue(1.0)
        self.unit = QComboBox()
        for unit in UNITS:
            self.unit.addItem(unit, unit)
        self.draw_scale = QPushButton()
        self.draw_scale.setObjectName("quiet")
        self.draw_scale.clicked.connect(self.draw_scale_requested)
        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("1 px ="))
        scale_row.addWidget(self.scale, 1)
        scale_row.addWidget(self.unit)
        scale_row.addWidget(self.draw_scale)
        self.scale_label = QLabel()
        form.addRow(self.scale_label, scale_row)
        self.unit.currentIndexChanged.connect(self._unit_changed)
        layout.addWidget(_controls_column(controls))
        # Actions and the summary stay visible above the table at any dock height.
        results = QVBoxLayout()
        actions = QHBoxLayout()
        self.measure_button = QPushButton()
        self.measure_button.setObjectName("primary")
        self.measure_button.clicked.connect(self.measure_requested)
        self.export_button = QPushButton()
        self.export_button.clicked.connect(self.export_requested)
        self.export_button.setEnabled(False)
        self.summary = QLabel()
        self.summary.setObjectName("info")
        self.summary.setWordWrap(True)
        actions.addWidget(self.measure_button)
        actions.addWidget(self.export_button)
        actions.addWidget(self.summary, 1)
        results.addLayout(actions)
        self.table = _table(7)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        results.addWidget(self.table, 1)
        layout.addLayout(results, 1)
        self._unit_changed()
        self.retranslate()

    def _unit_changed(self, *_args):
        calibrated = self.unit.currentData() != "px"
        self.scale.setEnabled(calibrated)
        if not calibrated:
            self.scale.setValue(1.0)

    def settings(self) -> AnalysisSettings:
        maximum, minimum = self.max_area.value(), self.min_area.value()
        return AnalysisSettings(source=self.source.currentData(), dark_objects=self.dark.isChecked(),
                                min_area=minimum, max_area=maximum if maximum >= minimum else 0,
                                exclude_border=self.exclude_border.isChecked(), split_level=self.split_level)

    def set_settings(self, settings: AnalysisSettings):
        self.source.setCurrentIndex(SOURCES.index(settings.source))
        self.dark.setChecked(settings.dark_objects)
        self.min_area.setValue(settings.min_area)
        self.max_area.setValue(settings.max_area)
        self.exclude_border.setChecked(settings.exclude_border)
        self.split_level = settings.split_level

    def calibration(self) -> Calibration:
        unit = self.unit.currentData()
        return Calibration(self.scale.value() if unit != "px" else 1.0, unit)

    def set_calibration(self, calibration: Calibration):
        self.unit.setCurrentIndex(UNITS.index(calibration.unit))
        self.scale.setValue(calibration.units_per_pixel)

    def show_measurement(self, measurement: Measurement | None, stale: bool = False):
        self.measurement = measurement
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.export_button.setEnabled(measurement is not None and bool(measurement.objects))
        if measurement is None:
            self.summary.setText(self.t("Measurements refer to an earlier image; measure again.") if stale else "")
            self.retranslate()
            return
        unit = measurement.calibration.unit
        self.table.setRowCount(len(measurement.objects))
        for row, item in enumerate(measurement.objects):
            values = (NumericItem(item.id), NumericItem(item.area, 3), NumericItem(item.perimeter, 2),
                      NumericItem(item.equivalent_diameter, 2), NumericItem(item.circularity, 3),
                      NumericItem(item.aspect_ratio, 2), NumericItem(item.mean_intensity, 1))
            for column, cell in enumerate(values):
                self.table.setItem(row, column, cell)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.AscendingOrder)
        summary = measurement.summary()
        text = self.t("{count} objects · mean area {area} {unit}² · mean diameter {diameter} {unit} · area {fraction}%").format(
            count=summary["count"], area=_fmt(summary["mean_area"], 2), unit=unit,
            diameter=_fmt(summary["mean_diameter"], 2), fraction=_fmt(summary["area_fraction"], 1))
        notes = " ".join(self.t(note["message"]).format(**{k: v for k, v in note.items() if k != "message"})
                         for note in measurement.notes)
        self.summary.setText(text + (f"\n{notes}" if notes else ""))
        self.retranslate()

    def _selection_changed(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.object_selected.emit(int(self.table.item(rows[0].row(), 0).value))

    def retranslate(self):
        t = self.t
        for index, source in enumerate(SOURCES):
            self.source.setItemText(index, t(source))
        self.source_label.setText(t("Objects"))
        self.dark.setText(t("Dark objects"))
        self.area_label.setText(t("Area (px)"))
        self.min_area.setToolTip(t("Minimum object area in pixels"))
        self.max_area.setToolTip(t("Maximum object area in pixels (0 = no limit)"))
        self.exclude_border.setText(t("Skip edge objects"))
        self.scale_label.setText(t("Scale"))
        self.draw_scale.setText(t("Draw…"))
        self.draw_scale.setToolTip(t("Drag along a feature of known length to set the scale"))
        self.measure_button.setText(t("Measure objects"))
        self.export_button.setText(t("Export CSV…"))
        unit = self.measurement.calibration.unit if self.measurement else self.unit.currentData()
        self.table.setHorizontalHeaderLabels([
            "ID", f"{t('Area')} ({unit}²)", f"{t('Perimeter')} ({unit})", f"{t('Diameter')} ({unit})",
            t("Circularity"), t("Aspect ratio"), t("Mean gray")])


# ============================================================================ inspect

class InspectPanel(Panel):
    load_reference = Signal()
    use_original = Signal()
    inspect_requested = Signal()
    difference_toggled = Signal(bool)
    defect_selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.reference_name = ""
        self.result: InspectionResult | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        controls = QWidget()
        form = QFormLayout(controls)
        form.setContentsMargins(0, 0, 8, 0)
        form.setSpacing(5)
        self.reference_label = QLabel()
        self.reference_label.setObjectName("muted")
        self.reference_label.setWordWrap(True)
        reference_row = QHBoxLayout()
        self.load_button, self.original_button = QPushButton(), QPushButton()
        self.load_button.clicked.connect(self.load_reference)
        self.original_button.clicked.connect(self.use_original)
        self.original_button.setObjectName("quiet")
        reference_row.addWidget(self.load_button)
        reference_row.addWidget(self.original_button)
        self.reference_title = QLabel()
        form.addRow(self.reference_title, reference_row)
        form.addRow(self.reference_label)
        self.tolerance, self.min_area = _spin(1, 254, 45), _spin(1, 1_000_000, 25)
        tolerance_row = QHBoxLayout()
        tolerance_row.addWidget(self.tolerance)
        tolerance_row.addWidget(self.min_area)
        self.tolerance_label = QLabel()
        form.addRow(self.tolerance_label, tolerance_row)
        self.max_defects, self.max_area = _spin(0, 10_000, 0), _spin(0, 10_000_000, 0)
        rule_row = QHBoxLayout()
        rule_row.addWidget(self.max_defects)
        rule_row.addWidget(self.max_area)
        self.rules_label = QLabel()
        form.addRow(self.rules_label, rule_row)
        self.align = QCheckBox()
        self.align.setChecked(True)
        self.difference = QCheckBox()
        self.difference.toggled.connect(self.difference_toggled)
        self.inspect_button = QPushButton()
        self.inspect_button.setObjectName("primary")
        self.inspect_button.clicked.connect(self.inspect_requested)
        options = QHBoxLayout()
        options.addWidget(self.align)
        options.addWidget(self.difference)
        form.addRow(options)
        layout.addWidget(_controls_column(controls))
        results = QVBoxLayout()
        verdict_row = QHBoxLayout()
        self.verdict = QLabel("—")
        self.verdict.setObjectName("verdict")
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setMinimumWidth(130)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setObjectName("muted")
        verdict_row.addWidget(self.inspect_button)
        verdict_row.addWidget(self.verdict)
        verdict_row.addWidget(self.details, 1)
        results.addLayout(verdict_row)
        self.table = _table(5)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        results.addWidget(self.table, 1)
        layout.addLayout(results, 1)
        self.set_reference(None)
        self.retranslate()

    def settings(self) -> InspectionSettings:
        return InspectionSettings(tolerance=self.tolerance.value(), min_defect_area=self.min_area.value(),
                                  max_defects=self.max_defects.value(), max_defect_area=self.max_area.value(),
                                  align=self.align.isChecked())

    def set_settings(self, settings: InspectionSettings):
        self.tolerance.setValue(settings.tolerance)
        self.min_area.setValue(settings.min_defect_area)
        self.max_defects.setValue(settings.max_defects)
        self.max_area.setValue(settings.max_defect_area)
        self.align.setChecked(settings.align)

    def set_reference(self, name: str | None, size: tuple[int, int] | None = None):
        self.reference_name = name or ""
        self.inspect_button.setEnabled(bool(name))
        self._reference_size = size
        self.retranslate()

    def show_result(self, result: InspectionResult | None, stale: bool = False):
        self.result = result
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        if result is None:
            self.verdict.setText("—")
            self.verdict.setProperty("state", "none")
            self.details.setText(self.t("Inspection results refer to an earlier image; inspect again.") if stale else "")
        else:
            self.verdict.setText("PASS" if result.passed else "FAIL")
            self.verdict.setProperty("state", "pass" if result.passed else "fail")
            unit = result.calibration.unit
            self.table.setRowCount(len(result.defects))
            for row, defect in enumerate(result.defects):
                for column, cell in enumerate((NumericItem(defect.id), NumericItem(defect.area, 2), NumericItem(defect.mean_difference, 1),
                                               QTableWidgetItem(f"{defect.x}, {defect.y}"), QTableWidgetItem(f"{defect.width} × {defect.height}"))):
                    self.table.setItem(row, column, cell)
            self.table.sortByColumn(0, Qt.AscendingOrder)
            reasons = [self.t(reason["message"]).format(**{k: v for k, v in reason.items() if k != "message"})
                       for reason in result.reasons]
            score = "—" if not math.isfinite(result.alignment_score) else f"{result.alignment_score:.4f}"
            lines = [self.t("{count} defects · alignment {score}").format(count=len(result.defects), score=score)] + reasons
            self.details.setText("\n".join(lines))
            self._unit = unit
        self.table.setSortingEnabled(True)
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)
        self.retranslate()

    def _selection_changed(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            self.defect_selected.emit(int(self.table.item(rows[0].row(), 0).value))

    def retranslate(self):
        t = self.t
        self.reference_title.setText(t("Reference"))
        self.load_button.setText(t("Load reference…"))
        self.original_button.setText(t("Use Original"))
        self.original_button.setToolTip(t("Use the loaded Original as the golden sample"))
        if self.reference_name:
            size = getattr(self, "_reference_size", None)
            self.reference_label.setText(f"{self.reference_name}" + (f" · {size[0]} × {size[1]}" if size else ""))
        else:
            self.reference_label.setText(t("Load an image of a known-good part (golden sample)."))
        self.tolerance_label.setText(t("Tolerance / min area"))
        self.tolerance.setToolTip(t("Gray-level difference that counts as a change"))
        self.min_area.setToolTip(t("Smallest defect area in pixels"))
        self.rules_label.setText(t("Max defects / max area"))
        self.max_defects.setToolTip(t("Number of defects allowed for PASS"))
        self.max_area.setToolTip(t("Largest defect area allowed in pixels (0 = no limit)"))
        self.align.setText(t("Align to reference"))
        self.difference.setText(t("Show difference map"))
        self.inspect_button.setText(t("Inspect"))
        unit = getattr(self, "_unit", "px")
        self.table.setHorizontalHeaderLabels(["ID", f"{t('Area')} ({unit}²)", t("Mean difference"), "x, y", t("Size")])


# ============================================================================ quality

class QualityPanel(Panel):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 6, 4, 4)
        grid = QGridLayout()
        self.values: dict[str, QLabel] = {}
        self.names: dict[str, QLabel] = {}
        for column, key in enumerate(("PSNR", "SSIM", "MSE")):
            name = QLabel(key)
            name.setObjectName("eyebrow")
            value = QLabel("—")
            value.setObjectName("metric")
            grid.addWidget(name, 0, column)
            grid.addWidget(value, 1, column)
            self.names[key], self.values[key] = name, value
        layout.addLayout(grid)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        layout.addStretch()
        self.message = ""
        self.retranslate()

    def show_quality(self, quality: Quality | None, message: str = ""):
        self.message = message
        if quality is None:
            for label in self.values.values():
                label.setText("—")
        else:
            self.values["PSNR"].setText("∞ dB" if math.isinf(quality.psnr) else f"{quality.psnr:.2f} dB")
            self.values["SSIM"].setText(f"{quality.ssim:.4f}")
            self.values["MSE"].setText(f"{quality.mse:.2f}")
        self.retranslate()

    def retranslate(self):
        text = self.t("Original vs Result. PSNR above 30 dB and SSIM near 1 mean the result stays close to the original; "
                      "add noise, then compare filters to see which restores it best.")
        self.note.setText((self.t(self.message) + "\n" if self.message else "") + text)


# ============================================================================ welcome

class SolutionCard(QPushButton):
    def __init__(self, key: str):
        super().__init__()
        self.key = key
        self.setObjectName("solutionCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(130)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        self.sector = QLabel()
        self.sector.setObjectName("eyebrow")
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setObjectName("muted")
        for widget in (self.sector, self.title, self.text):
            widget.setAttribute(Qt.WA_TransparentForMouseEvents)
            layout.addWidget(widget)
        layout.addStretch()


class WelcomePage(Panel):
    solution_chosen = Signal(str)
    open_requested = Signal()

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 30, 40, 30)
        outer.addStretch(1)
        self.heading = QLabel()
        self.heading.setObjectName("welcomeTitle")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("muted")
        self.subtitle.setWordWrap(True)
        outer.addWidget(self.heading)
        outer.addWidget(self.subtitle)
        outer.addSpacing(16)
        grid = QGridLayout()
        grid.setSpacing(14)
        self.cards: dict[str, SolutionCard] = {}
        for index, solution in enumerate(item for item in SOLUTIONS if item.on_card):
            card = SolutionCard(solution.key)
            card.clicked.connect(lambda _checked=False, key=solution.key: self.solution_chosen.emit(key))
            grid.addWidget(card, index // 2, index % 2)
            self.cards[solution.key] = card
        outer.addLayout(grid)
        outer.addSpacing(14)
        row = QHBoxLayout()
        self.open_button = QPushButton()
        self.open_button.setObjectName("primary")
        self.open_button.clicked.connect(self.open_requested)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        row.addWidget(self.open_button)
        row.addWidget(self.hint, 1)
        outer.addLayout(row)
        outer.addStretch(2)
        self.retranslate()

    def retranslate(self):
        t = self.t
        self.heading.setText(t("What do you want to do today?"))
        self.subtitle.setText(t("Start from a ready workflow with a sample image, or open your own picture. "
                                "Every result can be measured, inspected, saved and repeated on a whole folder."))
        for solution in SOLUTIONS:
            card = self.cards.get(solution.key)
            if card is not None:
                card.sector.setText(t(solution.sector).upper())
                card.title.setText(t(solution.title))
                card.text.setText(t(solution.description))
        self.open_button.setText(t("Open image"))
        self.hint.setText(t("or drop an image anywhere in the window"))


__all__ = ["MeasurePanel", "InspectPanel", "QualityPanel", "WelcomePage"]
