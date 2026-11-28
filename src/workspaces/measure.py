"""Measure: count objects, or measure distances with a ruler, in real units.

Two modes share one scale:

* Count objects: segments the image and measures every object. It is live:
  opening an image, changing a setting or the region of interest measures
  again in the background (newest request wins).
* Ruler: drag lines on the image; each one is listed with its length and
  direction (bone length on an X-ray, a crack, a part's width, a page).
  A line drawn over something of known size can become the scale.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox,
    QPushButton, QWidget,
)

from analysis import (
    SOURCES, TONES, UNITS, Calibration, Measurement, RulerLine, angle_between, measure, ruler_csv, to_csv,
)
from widgets.common import Debouncer, NumericItem, StepHeader, column, fmt, scrolling, selected_id, spin, table
from widgets.viewer import LabelItem, path_item
from workspaces.base import Workspace

MEASURE_COLOR, HIGHLIGHT_COLOR, RULER_COLOR = "#4FD1C5", "#FFFFFF", "#FFD54A"
MAX_LABELS = 1500
MODES = ("count", "ruler")


class MeasureWorkspace(Workspace):
    key, title, glyph = "measure", "Measure", "◎"
    tip = "Count objects, or measure distances with a ruler"
    modes = ("result", "compare")
    default_mode = "result"
    headings = ("Original", "Measured image")

    def __init__(self, host):
        self.measurement: Measurement | None = None
        self.measured_image = None
        self.opened_for = None
        self.mode = "count"
        self.lines: list[RulerLine] = []
        self.lines_shape: tuple[int, int] | None = None     # the image size the lines belong to
        self.line_purpose = "ruler"                         # what the next drawn line is for: "ruler" or "scale"
        super().__init__(host)
        self.debounce = Debouncer(self, 250, self.run)

    # ================================================================== controls
    def build_controls(self) -> QWidget:
        content, layout = column()
        switch = QHBoxLayout()
        switch.setSpacing(4)
        self.mode_buttons: dict[str, QPushButton] = {}
        self.mode_group = QButtonGroup(content)
        for mode in MODES:
            button = QPushButton()
            button.setObjectName("viewMode")
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, choice=mode: self.set_mode(choice))
            self.mode_group.addButton(button)
            self.mode_buttons[mode] = button
            switch.addWidget(button, 1)
        self.mode_buttons["count"].setChecked(True)
        layout.addLayout(switch)

        # ---- count objects
        self.count_box, count = column((0, 0, 0, 0))
        self.step_objects = StepHeader(1)
        count.addWidget(self.step_objects)
        self.source = QComboBox()
        for source in SOURCES:
            self.source.addItem(source, source)
        self.tone = QComboBox()
        for tone in TONES:
            self.tone.addItem(tone, tone)
        count.addWidget(self.source)
        count.addWidget(self.tone)
        self.step_filter = StepHeader(2)
        count.addWidget(self.step_filter)
        area_row = QHBoxLayout()
        self.min_area, self.max_area = spin(0, 10_000_000, 20), spin(0, 10_000_000, 0)
        self.area_label = QLabel()
        self.area_label.setObjectName("muted")
        area_row.addWidget(self.area_label)
        area_row.addWidget(self.min_area, 1)
        area_row.addWidget(QLabel("–"))
        area_row.addWidget(self.max_area, 1)
        count.addLayout(area_row)
        self.exclude_border = QCheckBox()
        self.exclude_border.setChecked(True)
        count.addWidget(self.exclude_border)
        layout.addWidget(self.count_box)

        # ---- scale (both modes)
        self.scale_box, scale = column((0, 0, 0, 0))
        self.step_scale = StepHeader(3)
        scale.addWidget(self.step_scale)
        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("1 px ="))
        self.scale = QDoubleSpinBox()
        self.scale.setLocale(QLocale.c())
        self.scale.setDecimals(6)
        self.scale.setRange(1e-6, 1e6)
        self.scale.setValue(1.0)
        self.unit = QComboBox()
        for unit in UNITS:
            self.unit.addItem(unit, unit)
        scale_row.addWidget(self.scale, 1)
        scale_row.addWidget(self.unit)
        scale.addLayout(scale_row)
        self.draw_scale = QPushButton()
        self.draw_scale.clicked.connect(self.start_scale_line)
        scale.addWidget(self.draw_scale)
        layout.addWidget(self.scale_box)

        # ---- ruler
        self.ruler_box, ruler = column((0, 0, 0, 0))
        self.step_lines = StepHeader(2)
        ruler.addWidget(self.step_lines)
        self.draw_lines = QPushButton()
        self.draw_lines.setObjectName("primary")
        self.draw_lines.setCheckable(True)
        self.draw_lines.toggled.connect(self._draw_lines_toggled)
        ruler.addWidget(self.draw_lines)
        row = QHBoxLayout()
        self.delete_line_button = QPushButton()
        self.delete_line_button.clicked.connect(self.delete_line)
        self.clear_lines_button = QPushButton()
        self.clear_lines_button.setObjectName("quiet")
        self.clear_lines_button.clicked.connect(self.clear_lines)
        row.addWidget(self.delete_line_button, 1)
        row.addWidget(self.clear_lines_button, 1)
        ruler.addLayout(row)
        self.line_scale_button = QPushButton()
        self.line_scale_button.setObjectName("quiet")
        self.line_scale_button.clicked.connect(self.use_line_as_scale)
        ruler.addWidget(self.line_scale_button)
        self.ruler_hint = QLabel()
        self.ruler_hint.setObjectName("warning")
        self.ruler_hint.setWordWrap(True)
        ruler.addWidget(self.ruler_hint)
        self.medical_note = QLabel()
        self.medical_note.setObjectName("muted")
        self.medical_note.setWordWrap(True)
        ruler.addWidget(self.medical_note)
        layout.addWidget(self.ruler_box)

        layout.addSpacing(10)
        self.export_button = QPushButton()
        self.export_button.clicked.connect(self.export_csv)
        layout.addWidget(self.export_button)
        layout.addStretch()

        for widget in (self.source, self.tone, self.unit):
            widget.currentIndexChanged.connect(self._controls_changed)
        self.exclude_border.toggled.connect(self._controls_changed)
        self.min_area.valueChanged.connect(self._controls_changed)
        self.max_area.valueChanged.connect(self._controls_changed)
        self.scale.valueChanged.connect(self._controls_changed)
        return scrolling(content)

    def build_drawer(self) -> QWidget:
        drawer, layout = column((10, 6, 10, 8))
        head = QHBoxLayout()
        self.drawer_title = QLabel()
        self.drawer_title.setObjectName("eyebrow")
        self.summary = QLabel()
        self.summary.setObjectName("info")
        self.summary.setWordWrap(True)
        head.addWidget(self.drawer_title)
        head.addSpacing(12)
        head.addWidget(self.summary, 1)
        layout.addLayout(head)
        self.table = table(7)
        self.table.itemSelectionChanged.connect(self._row_selected)
        layout.addWidget(self.table, 1)
        self.lines_table = table(4)
        self.lines_table.itemSelectionChanged.connect(self._line_selected)
        layout.addWidget(self.lines_table, 1)
        delete = QShortcut(QKeySequence.Delete, self.lines_table)
        delete.setContext(Qt.WidgetWithChildrenShortcut)
        delete.activated.connect(self.delete_line)
        self._layout_mode()                 # needs both the controls and the tables
        return drawer

    # ================================================================== mode
    def set_mode(self, mode: str):
        if mode not in MODES or mode == self.mode:
            self.mode_buttons[self.mode].setChecked(True)
            return
        self.mode = mode
        self.mode_buttons[mode].setChecked(True)
        self._layout_mode()
        if not self.active:
            return
        if mode == "ruler":
            self.debounce.stop()
            self.state.jobs.cancel("measure")
            self.viewer.set_updating(False)
            self.draw_lines.setChecked(self.state.current is not None)
            self.show_lines()
            self.host.show_drawer(True)
            self.state.notify("Drag on the image to measure a distance.")
        else:
            self.draw_lines.setChecked(False)
            if self.measured_image is not self.state.current:
                self.run()
            self.show_measurement()
        self._draw()

    def _layout_mode(self):
        ruler = self.mode == "ruler"
        self.count_box.setVisible(not ruler)
        self.ruler_box.setVisible(ruler)
        self.table.setVisible(not ruler)
        self.lines_table.setVisible(ruler)
        self.step_scale.number.setText("1" if ruler else "3")
        self.refresh_buttons()
        self.retitle()

    def retitle(self):
        self.drawer_title.setText(self.t("LINES") if self.mode == "ruler" else self.t("OBJECTS"))

    # ================================================================== settings <-> controls
    def _controls_changed(self, *_args):
        calibrated = self.unit.currentData() != "px"
        self.scale.setEnabled(calibrated)
        maximum, minimum = self.max_area.value(), self.min_area.value()
        self.state.analysis = replace(self.state.analysis, source=self.source.currentData(), tone=self.tone.currentData(),
                                      min_area=minimum, max_area=maximum if maximum >= minimum else 0,
                                      exclude_border=self.exclude_border.isChecked())
        calibration = Calibration(self.scale.value() if calibrated else 1.0, self.unit.currentData())
        if calibration != self.state.calibration:
            self.state.set_calibration(calibration)
        self.queue()

    def settings_changed(self):
        settings, calibration = self.state.analysis, self.state.calibration
        widgets = (self.source, self.tone, self.min_area, self.max_area, self.exclude_border, self.scale, self.unit)
        for widget in widgets:
            widget.blockSignals(True)
        self.source.setCurrentIndex(SOURCES.index(settings.source))
        self.tone.setCurrentIndex(TONES.index(settings.tone))
        self.min_area.setValue(settings.min_area)
        self.max_area.setValue(settings.max_area)
        self.exclude_border.setChecked(settings.exclude_border)
        self.unit.setCurrentIndex(UNITS.index(calibration.unit))
        self.scale.setValue(calibration.units_per_pixel)
        self.scale.setEnabled(calibration.unit != "px")
        for widget in widgets:
            widget.blockSignals(False)
        if self.mode == "ruler":
            self.show_lines()               # lengths follow the scale at once
            self._draw()
        self.queue()

    # ================================================================== shell hooks
    def activate(self):
        self.settings_changed()
        self.refresh_buttons()
        if self.mode == "ruler":
            self.show_lines()
            if self.draw_lines.isChecked():
                self.viewer.set_tool_mode("line")
        elif self.measured_image is not self.state.current:
            self.run()

    def deactivate(self):
        self.debounce.stop()
        self.state.jobs.cancel("measure")
        self.viewer.set_updating(False)
        view = self.viewer.result_view
        for overlay in ("measure", "highlight", "ruler"):
            view.clear_overlay(overlay)
        self.viewer.set_tool_mode("pan")

    def image_changed(self):
        if self.measured_image is not self.state.current:
            self.measurement, self.measured_image = None, None
            self.show_measurement()
            self.queue()
        current = self.state.current
        if self.lines and (current is None or current.shape[:2] != self.lines_shape):
            self.lines, self.lines_shape = [], None      # lines of another image size would point at nothing
            self.show_lines()
        if current is None:
            self.draw_lines.setChecked(False)
        self.refresh_buttons()

    def roi_changed(self):
        if self.mode == "ruler" and self.active and self.draw_lines.isChecked():
            self.viewer.set_tool_mode("line")            # drawing a region ended line mode
        self.queue()

    def redraw(self):
        self._draw()

    def apply(self):
        if self.mode == "count":
            self.run()

    def tool_cancelled(self):
        self.line_purpose = "ruler"
        self.draw_lines.blockSignals(True)
        self.draw_lines.setChecked(False)
        self.draw_lines.blockSignals(False)

    def queue(self):
        """Measure again shortly (settings are often changed several times in a row)."""
        if self.active and self.mode == "count" and self.state.current is not None:
            self.viewer.set_updating(True)
            self.debounce()

    def busy(self) -> bool:
        return self.state.jobs.busy("measure")

    # ================================================================== lines (scale and ruler)
    def start_scale_line(self):
        if self.state.current is None:
            return
        self.line_purpose = "scale"
        self.viewer.set_tool_mode("line")
        self.state.notify("Drag along a feature of known length, e.g. a scale bar.")

    def _draw_lines_toggled(self, checked: bool):
        if not self.active:
            return
        if checked and self.state.current is None:
            self.draw_lines.setChecked(False)
            return
        self.line_purpose = "ruler"
        self.viewer.set_tool_mode("line" if checked else "pan")

    def line_drawn(self, name, x1, y1, x2, y2):
        current = self.state.current
        drawn_on = self.state.original if name == "Original" else current
        if current is None or drawn_on is None:
            return
        # Lines are kept in the coordinates of the current image.
        line = RulerLine(x1, y1, x2, y2).scaled(current.shape[1] / drawn_on.shape[1], current.shape[0] / drawn_on.shape[0])
        if self.line_purpose == "scale":
            self.line_purpose = "ruler"
            ruler_drawing = self.mode == "ruler" and self.draw_lines.isChecked()
            self.viewer.set_tool_mode("line" if ruler_drawing else "pan")
            self._ask_scale(line.length_px)
            return
        if self.lines_shape != current.shape[:2]:
            self.lines, self.lines_shape = [], current.shape[:2]
        self.lines.append(line)
        self.show_lines()
        self.lines_table.selectRow(self._row_of(len(self.lines)))
        self._draw(len(self.lines))
        self.refresh_buttons()
        calibration = self.state.calibration
        self.state.notify("Line {id}: {length} {unit}", id=len(self.lines),
                          length=fmt(calibration.length(line.length_px), 3), unit=calibration.unit)

    def _ask_scale(self, length_px: float) -> bool:
        units = [unit for unit in UNITS if unit != "px"]
        unit_now = self.state.calibration.unit
        unit, ok = QInputDialog.getItem(self.host, self.t("Set scale"), self.t("Unit"), units,
                                        units.index(unit_now) if unit_now in units else units.index("mm"), False)
        if not ok:
            return False
        known, ok = QInputDialog.getDouble(
            self.host, self.t("Set scale"),
            self.t("The line is {length} px long. Its real length in {unit}:").format(length=f"{length_px:.1f}", unit=unit),
            1.0, 1e-6, 1e6, 4)
        if not ok:
            return False
        calibration = Calibration.from_line(length_px, known, unit)
        self.state.set_calibration(calibration)
        self.settings_changed()
        self.state.notify("Scale set: 1 px = {value} {unit}", value=f"{calibration.units_per_pixel:.6g}", unit=unit)
        return True

    def use_line_as_scale(self):
        line_id = selected_id(self.lines_table)
        if line_id is not None and 0 < line_id <= len(self.lines):
            self._ask_scale(self.lines[line_id - 1].length_px)

    def delete_line(self):
        line_id = selected_id(self.lines_table)
        if line_id is None or not 0 < line_id <= len(self.lines):
            return
        del self.lines[line_id - 1]
        self.show_lines()
        if self.lines:
            self.lines_table.selectRow(self._row_of(min(line_id, len(self.lines))))
        self._draw()
        self.refresh_buttons()

    def clear_lines(self):
        self.lines, self.lines_shape = [], None
        self.show_lines()
        self._draw()
        self.refresh_buttons()

    def _row_of(self, line_id: int) -> int:
        for row in range(self.lines_table.rowCount()):
            if int(self.lines_table.item(row, 0).value) == line_id:
                return row
        return 0

    def show_lines(self):
        calibration, t = self.state.calibration, self.t
        unit = calibration.unit
        table_widget = self.lines_table
        table_widget.blockSignals(True)
        table_widget.setSortingEnabled(False)
        table_widget.setRowCount(len(self.lines))
        for row, line in enumerate(self.lines):
            cells = (NumericItem(row + 1), NumericItem(calibration.length(line.length_px), 3),
                     NumericItem(line.length_px, 1), NumericItem(line.angle, 1))
            for col, cell in enumerate(cells):
                table_widget.setItem(row, col, cell)
        table_widget.setSortingEnabled(True)
        table_widget.sortByColumn(0, Qt.AscendingOrder)
        table_widget.setHorizontalHeaderLabels(["ID", f"{t('Length')} ({unit})", f"{t('Length')} (px)", t("Angle (°)")])
        table_widget.blockSignals(False)
        if self.mode != "ruler":
            return
        if not self.lines:
            text = t("Open an image, then drag on it to measure a distance.") if self.state.current is None else \
                t("Drag on the image to measure a distance. Each line appears here.")
        else:
            total = sum(calibration.length(line.length_px) for line in self.lines)
            text = t("{count} lines · total {total} {unit}").format(count=len(self.lines), total=fmt(total, 3), unit=unit)
            if len(self.lines) >= 2:
                text += " · " + t("angle between the last two: {angle}°").format(
                    angle=fmt(angle_between(self.lines[-2], self.lines[-1]), 1))
        self.summary.setText(text)
        self.ruler_hint.setVisible(not calibration.calibrated)

    def _line_selected(self):
        line_id = selected_id(self.lines_table)
        self._draw(line_id)
        self.refresh_buttons()

    # ================================================================== counting
    def run(self):
        image = self.state.current
        self.debounce.stop()
        if image is None or not self.active or self.mode != "count":
            self.viewer.set_updating(False)
            return
        settings, calibration, original = self.state.analysis, self.state.calibration, self.state.original
        roi = self.state.roi_for(image.shape)
        self.viewer.set_updating(True)
        self.state.notify("Measuring objects…")
        self.state.jobs.submit("measure", lambda: measure(image, settings, calibration, roi, intensity=original),
                               lambda result, error: self._done(image, result, error))

    def _done(self, image, measurement, error):
        self.viewer.set_updating(False)
        self.refresh_buttons()
        if self.mode != "count":
            return
        if error:
            self.summary.setText(self.t(error))
            self.state.notify("Measurement failed: {error}", error=error)
            return
        if image is not self.state.current:
            return                                   # the image changed meanwhile
        first = self.opened_for is not image          # open the drawer once per image, not on every setting
        self.measurement, self.measured_image, self.opened_for = measurement, image, image
        self.show_measurement()
        if first:
            self.host.show_drawer(True)
        self._draw()
        self.refresh_buttons()
        self.state.notify("Measured {count} objects.", count=measurement.summary()["count"])

    def refresh_buttons(self):
        has_image = self.state.current is not None
        self.draw_scale.setEnabled(has_image)
        self.draw_lines.setEnabled(has_image)
        selected = selected_id(self.lines_table) is not None
        self.delete_line_button.setEnabled(selected)
        self.line_scale_button.setEnabled(selected)
        self.clear_lines_button.setEnabled(bool(self.lines))
        if self.mode == "ruler":
            self.export_button.setEnabled(bool(self.lines))
        else:
            self.export_button.setEnabled(self.measurement is not None and bool(self.measurement.objects))

    def show_measurement(self):
        if self.mode != "count":
            return
        measurement = self.measurement
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        if measurement is None:
            self.summary.setText(self.t("Measuring objects…") if self.state.current is not None else
                                 self.t("Open an image to count its objects."))
            self._headers()
            return
        self.table.setRowCount(len(measurement.objects))
        for row, item in enumerate(measurement.objects):
            values = (NumericItem(item.id), NumericItem(item.area, 3), NumericItem(item.perimeter, 2),
                      NumericItem(item.equivalent_diameter, 2), NumericItem(item.circularity, 3),
                      NumericItem(item.aspect_ratio, 2), NumericItem(item.mean_intensity, 1))
            for col, cell in enumerate(values):
                self.table.setItem(row, col, cell)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.AscendingOrder)
        unit, summary = measurement.calibration.unit, measurement.summary()
        text = self.t("{count} objects · mean area {area} {unit}² · mean diameter {diameter} {unit} · area {fraction}%").format(
            count=summary["count"], area=fmt(summary["mean_area"], 2), unit=unit,
            diameter=fmt(summary["mean_diameter"], 2), fraction=fmt(summary["area_fraction"], 1))
        notes = " ".join(self.t(note["message"]).format(**{k: v for k, v in note.items() if k != "message"})
                         for note in measurement.notes)
        self.summary.setText(text + (f"\n{notes}" if notes else ""))
        self._headers()

    def _headers(self):
        t = self.t
        unit = self.measurement.calibration.unit if self.measurement else self.state.calibration.unit
        self.table.setHorizontalHeaderLabels([
            "ID", f"{t('Area')} ({unit}²)", f"{t('Perimeter')} ({unit})", f"{t('Diameter')} ({unit})",
            t("Circularity"), t("Aspect ratio"), t("Mean gray")])

    def _row_selected(self):
        object_id = selected_id(self.table)
        if object_id is not None and self.measurement is not None:
            self._draw(object_id)
            item = self.measurement.objects[object_id - 1]
            self.viewer.result_view.centerOn(item.centroid_x, item.centroid_y)

    # ================================================================== overlays
    def _draw(self, highlight: int | None = None):
        view = self.viewer.result_view
        if not self.active or self.mode != "count" or self.measurement is None or self.measured_image is not view.image:
            view.clear_overlay("measure")
            view.clear_overlay("highlight")
        if not self.active or self.mode != "ruler":
            view.clear_overlay("ruler")
        if not self.active:
            return
        if self.mode == "ruler":
            self._draw_lines(view, highlight)
            return
        if self.measurement is None or self.measured_image is not view.image:
            return
        objects = self.measurement.objects
        # A dark halo under the outline keeps it visible on light objects too.
        items = [path_item(self.measurement.contours, "#0B1220", 3.8), path_item(self.measurement.contours, MEASURE_COLOR, 1.8)]
        items += [LabelItem(item.centroid_x, item.centroid_y, str(item.id)) for item in objects[:MAX_LABELS]]
        view.set_overlay("measure", items)
        if highlight is not None and 0 < highlight <= len(objects):
            contour = self.measurement.contours[highlight - 1]
            view.set_overlay("highlight", [path_item([contour], HIGHLIGHT_COLOR, 3.5, fill="#55FFFFFF")])
        else:
            view.clear_overlay("highlight")

    def _draw_lines(self, view, highlight: int | None):
        image = view.image
        if image is None or not self.lines or image.shape[:2] != self.lines_shape:
            view.clear_overlay("ruler")
            return
        calibration = self.state.calibration
        tick = max(4.0, min(image.shape[:2]) / 120)
        items = []
        for number, line in enumerate(self.lines, start=1):
            selected = number == highlight
            length = max(line.length_px, 1e-9)
            nx, ny = -(line.y2 - line.y1) / length * tick, (line.x2 - line.x1) / length * tick   # perpendicular end ticks
            segments = [[(line.x1, line.y1), (line.x2, line.y2)],
                        [(line.x1 - nx, line.y1 - ny), (line.x1 + nx, line.y1 + ny)],
                        [(line.x2 - nx, line.y2 - ny), (line.x2 + nx, line.y2 + ny)]]
            items.append(path_item(segments, HIGHLIGHT_COLOR if selected else RULER_COLOR, 3.2 if selected else 2.0, closed=False))
            text = f"{number}: {fmt(calibration.length(line.length_px), 2)} {calibration.unit}"
            items.append(LabelItem((line.x1 + line.x2) / 2, (line.y1 + line.y2) / 2, text, "#1A1400", RULER_COLOR))
        view.set_overlay("ruler", items)

    # ================================================================== export
    def export_csv(self):
        path = self.state.path
        folder = path.parent if path else Path.home()
        stem = path.stem if path else "image"
        extra = {"file": path.name if path else ""}
        if self.mode == "ruler":
            if not self.lines:
                return
            name, text = f"{stem}_lines.csv", lambda: ruler_csv(self.lines, self.state.calibration, extra)
        else:
            if self.measurement is None:
                return
            name, text = f"{stem}_objects.csv", lambda: to_csv(self.measurement, extra)
        target, _ = QFileDialog.getSaveFileName(self.host, self.t("Export CSV…"), str(folder / name), "CSV (*.csv)")
        if not target:
            return
        try:
            Path(target).write_text(text(), encoding="utf-8-sig")
        except OSError as exc:
            QMessageBox.critical(self.host, self.t("Save failed"), str(exc))
            return
        self.state.notify("Saved measurements · {path}", path=target)

    # ================================================================== language
    def retranslate(self):
        t = self.t
        self.mode_buttons["count"].setText(t("Count objects"))
        self.mode_buttons["ruler"].setText(t("Ruler"))
        self.mode_buttons["ruler"].setToolTip(t("Measure distances and angles by drawing lines"))
        self.step_objects.set_text(t("Objects"), t("Otsu separates objects from the background automatically and corrects "
                                                   "uneven lighting when it finds it; Watershed split also separates touching "
                                                   "objects; Uneven lighting always removes shadows first. Binary result measures "
                                                   "the white areas of an image you thresholded in Edit. Auto tone treats whatever "
                                                   "fills the image edges as background. Objects that overlap a lot, fill the whole "
                                                   "frame or look like the background need manual counting (Ruler) or a trained "
                                                   "model."))
        for index, source in enumerate(SOURCES):
            self.source.setItemText(index, t(source))
        for index, tone in enumerate(TONES):
            self.tone.setItemText(index, t(tone))
        self.step_filter.set_text(t("Filter"), t("Ignore specks and huge regions by their area in pixels (0 = no upper limit)."))
        self.area_label.setText(t("Area (px)"))
        self.min_area.setToolTip(t("Minimum object area in pixels"))
        self.max_area.setToolTip(t("Maximum object area in pixels (0 = no limit)"))
        self.exclude_border.setText(t("Skip objects cut by the image edge"))
        self.step_scale.set_text(t("Scale"), t("Type the size of one pixel, or draw a line over a scale bar of known length."))
        self.draw_scale.setText(t("Draw a scale line…"))
        self.step_lines.set_text(t("Lines"), t("Drag on the image to measure a distance; every line is listed below the image "
                                               "with its length and direction. Select a line and press Delete to remove it."))
        self.draw_lines.setText(t("Draw lines"))
        self.draw_lines.setToolTip(t("On: every drag on the image adds a line. Esc stops."))
        self.delete_line_button.setText(t("Delete line"))
        self.clear_lines_button.setText(t("Clear all"))
        self.line_scale_button.setText(t("Use selected line as scale…"))
        self.line_scale_button.setToolTip(t("Draw a line over something of known size (a ruler, a marker), select it, "
                                            "then type its real length."))
        self.ruler_hint.setText(t("Lengths are in pixels. Set the scale for mm or µm: X-rays and photos need something of "
                                  "known size in the image, such as a ruler or a calibration marker."))
        self.medical_note.setText(t("For study and research only; not a medical device for diagnosis."))
        self.export_button.setText(t("Export CSV…"))
        self.retitle()
        self.show_measurement()
        self.show_lines()
