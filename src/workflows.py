"""Workflow behavior of the main window: region of interest, scale calibration,
measurement, inspection, quality metrics, corner picking and built-in solutions.

``WorkflowMixin`` is mixed into ``MainWindow``; it relies on the window's
views, panels, ``Task`` worker and ``set_status``. Keeping it here keeps the
main window focused on layout, preview and history.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from analysis import UNITS, Calibration, measure, to_csv
from catalog import BY_KEY
from diagnostics import LOGGER
from document import region_from_roi, run_recipe
from engine import clip_roi, load_image
from inspection import heatmap, inspect
from metrics import comparable, quality
from presets import BY_SOLUTION, sample_path
from ui_components import LabelItem, path_item

ROI_COLOR, MEASURE_COLOR, HIGHLIGHT_COLOR, DEFECT_COLOR, POINT_COLOR = "#FFD54A", "#4FD1C5", "#FFFFFF", "#FF4D4D", "#7CF29C"
MAX_LABELS = 1500


class WorkflowMixin:
    # ------------------------------------------------------------------ state
    def _init_workflows(self):
        self.roi: tuple[int, int, int, int] | None = None
        self.roi_shape: tuple[int, int] | None = None
        self.measurement = None
        self.measured_image = None
        self.inspection = None
        self.inspected_image = None
        self.reference: np.ndarray | None = None
        self.reference_name = ""
        self.display_override: np.ndarray | None = None
        self._point_index = 0
        self._stale_notified: set[str] = set()
        self._quality_for: tuple[int, int] | None = None
        self.analysis_pool = QThreadPool(self)
        self.analysis_pool.setMaxThreadCount(1)

    def _reset_workflows(self):
        """Forget everything tied to the previous image (the reference survives)."""
        self.roi, self.roi_shape = None, None
        self.measurement, self.measured_image = None, None
        self.inspection, self.inspected_image = None, None
        self.display_override = None
        self._point_index = 0
        self._stale_notified.clear()
        self._quality_for = None
        self.measure_panel.show_measurement(None)
        self.inspect_panel.show_result(None)
        self.inspect_panel.difference.setChecked(False)
        self.quality_panel.show_quality(None)
        self.roi_button.setChecked(False)
        for view in (*self.views.values(), self.split_view):
            view.set_tool_mode("pan")
            view.clear_overlay()

    # ------------------------------------------------------------------ region of interest
    def toggle_roi_mode(self, checked: bool):
        if checked and self.shown is None:
            self.roi_button.setChecked(False)
            return
        for view in self.views.values():
            view.set_tool_mode("roi" if checked else "pan")
        if checked:
            self.set_status("Drag a rectangle on an image to set the region of interest.")

    def on_roi_drawn(self, name: str, x: float, y: float, w: float, h: float):
        # The region belongs to the committed result, so previews of tools that
        # change the size (e.g. Scale) do not discard it.
        base = self.current
        drawn_on = self.document.original if name == "Original" else self.shown
        if base is None or drawn_on is None:
            return
        sx, sy = base.shape[1] / drawn_on.shape[1], base.shape[0] / drawn_on.shape[0]
        self.roi = clip_roi((x * sx, y * sy, w * sx, h * sy), base.shape)
        self.roi_shape = base.shape[:2] if self.roi else None
        self.roi_button.setChecked(False)
        self._draw_roi()
        self.refresh_controls()
        if self.roi:
            self.set_status("Region of interest: {w} × {h} px at ({x}, {y}). Tools, measurements and inspection use it.",
                            x=self.roi[0], y=self.roi[1], w=self.roi[2], h=self.roi[3])
        self.queue_preview()

    def clear_roi(self):
        if self.roi is None:
            return
        self.roi, self.roi_shape = None, None
        self._draw_roi()
        self.refresh_controls()
        self.set_status("Region of interest cleared.")
        self.queue_preview()

    def _draw_roi(self):
        for name, view in self.views.items():
            image = self.document.original if name == "Original" else self.shown
            if self.roi is None or image is None or self.roi_shape is None:
                view.clear_overlay("roi")
                continue
            sx, sy = image.shape[1] / self.roi_shape[1], image.shape[0] / self.roi_shape[0]
            x, y, w, h = self.roi
            box = [(x * sx, y * sy), ((x + w) * sx, y * sy), ((x + w) * sx, (y + h) * sy), (x * sx, (y + h) * sy)]
            view.set_overlay("roi", [path_item([box], ROI_COLOR, 2, dashed=True), LabelItem(x * sx + 22, y * sy - 10, "ROI", "#1A1400", ROI_COLOR)])

    def current_region(self, shape) -> tuple[float, float, float, float] | None:
        """The ROI as image fractions, if it belongs to an image of ``shape``."""
        if self.roi is None or self.roi_shape != tuple(shape[:2]):
            return None
        return region_from_roi(self.roi, shape)

    # ------------------------------------------------------------------ scale calibration
    def start_scale_line(self):
        if self.shown is None:
            return
        for view in self.views.values():
            view.set_tool_mode("line")
        self.set_status("Drag along a feature of known length, e.g. a scale bar.")

    def on_line_drawn(self, name: str, x1: float, y1: float, x2: float, y2: float):
        for view in self.views.values():
            view.set_tool_mode("roi" if self.roi_button.isChecked() else "pan")
        shown = self.shown
        drawn_on = self.document.original if name == "Original" else shown
        if shown is None or drawn_on is None:
            return
        # Lengths are expressed in pixels of the image that gets measured (the Result).
        sx, sy = shown.shape[1] / drawn_on.shape[1], shown.shape[0] / drawn_on.shape[0]
        length_px = math.hypot((x2 - x1) * sx, (y2 - y1) * sy)
        units = [unit for unit in UNITS if unit != "px"]
        current = self.measure_panel.unit.currentData()
        unit, ok = QInputDialog.getItem(self, self.t("Set scale"), self.t("Unit"), units,
                                        units.index(current) if current in units else units.index("mm"), False)
        if not ok:
            return
        known, ok = QInputDialog.getDouble(self, self.t("Set scale"),
                                           self.t("The line is {length} px long. Its real length in {unit}:").format(length=f"{length_px:.1f}", unit=unit),
                                           1.0, 1e-6, 1e6, 4)
        if not ok:
            return
        calibration = Calibration.from_line(length_px, known, unit)
        self.measure_panel.set_calibration(calibration)
        self.set_status("Scale set: 1 px = {value} {unit}", value=f"{calibration.units_per_pixel:.6g}", unit=unit)

    # ------------------------------------------------------------------ measurement
    def run_measure(self):
        image = self.shown
        if image is None:
            return
        settings, calibration = self.measure_panel.settings(), self.measure_panel.calibration()
        original = self.document.original
        roi = self.roi if self.roi_shape == image.shape[:2] else None
        self.measure_panel.measure_button.setEnabled(False)
        self.set_status("Measuring objects…")
        task = self.make_task(("measure", image), lambda: measure(image, settings, calibration, roi, intensity=original))
        task.signals.finished.connect(self._measure_done)
        self.analysis_pool.start(task)

    def _measure_done(self, tag, measurement, error):
        self.measure_panel.measure_button.setEnabled(True)
        if error:
            QMessageBox.warning(self, self.t("Operation failed"), self.t(error))
            return
        if tag[1] is not self.shown:
            return                                   # the image changed meanwhile
        self.measurement, self.measured_image = measurement, tag[1]
        self._stale_notified.discard("measure")
        self.measure_panel.show_measurement(measurement)
        self._draw_measurement()
        summary = measurement.summary()
        self.set_status("Measured {count} objects.", count=summary["count"])

    def _draw_measurement(self, highlight: int | None = None):
        view = self.views["Result"]
        if self.measurement is None:
            view.clear_overlay("measure")
            view.clear_overlay("highlight")
            return
        objects = self.measurement.objects
        items = [path_item(self.measurement.contours, MEASURE_COLOR, 1.6)]
        items += [LabelItem(item.centroid_x, item.centroid_y, str(item.id)) for item in objects[:MAX_LABELS]]
        view.set_overlay("measure", items)
        if highlight is not None and 0 < highlight <= len(objects):
            contour = self.measurement.contours[highlight - 1]
            view.set_overlay("highlight", [path_item([contour], HIGHLIGHT_COLOR, 3.5, fill="#55FFFFFF")])
        else:
            view.clear_overlay("highlight")

    def highlight_object(self, object_id: int):
        if self.measurement is None or not 0 < object_id <= len(self.measurement.objects):
            return
        self._draw_measurement(object_id)
        item = self.measurement.objects[object_id - 1]
        self.views["Result"].centerOn(item.centroid_x, item.centroid_y)

    def export_measurement(self):
        if self.measurement is None:
            return
        folder = self.document.path.parent if self.document.path else Path.home()
        stem = self.document.path.stem if self.document.path else "image"
        path, _ = QFileDialog.getSaveFileName(self, self.t("Export CSV…"), str(folder / f"{stem}_objects.csv"), "CSV (*.csv)")
        if not path:
            return
        try:
            Path(path).write_text(to_csv(self.measurement, {"file": self.document.path.name if self.document.path else ""}),
                                  encoding="utf-8-sig")
        except OSError as exc:
            QMessageBox.critical(self, self.t("Save failed"), str(exc))
            return
        self.set_status("Saved measurements · {path}", path=path)

    # ------------------------------------------------------------------ inspection
    def load_reference(self):
        start = str(self.document.path.parent if self.document.path else Path.home())
        path, _ = QFileDialog.getOpenFileName(self, self.t("Load reference…"), start,
                                              self.t("Images") + " (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if path:
            self.set_reference_path(path)

    def set_reference_path(self, path: str | Path):
        try:
            image = load_image(path)
        except Exception as exc:
            QMessageBox.critical(self, self.t("Open failed"), self.t(str(exc)))
            return
        self.set_reference(image, Path(path).name)

    def use_original_reference(self):
        if self.document.original is not None:
            self.set_reference(self.document.original, self.t("Original") + (f" ({self.document.path.name})" if self.document.path else ""))

    def set_reference(self, image: np.ndarray, name: str):
        self.reference, self.reference_name = image, name
        self.inspect_panel.set_reference(name, (image.shape[1], image.shape[0]))
        self.inspection, self.inspected_image = None, None
        self.inspect_panel.show_result(None)
        self._draw_inspection()

    def run_inspection(self):
        test, reference = self.shown, self.reference
        if test is None or reference is None:
            return
        settings, calibration = self.inspect_panel.settings(), self.measure_panel.calibration()
        roi = self.roi if self.roi_shape == reference.shape[:2] else None
        self.inspect_panel.inspect_button.setEnabled(False)
        self.set_status("Inspecting…")
        task = self.make_task(("inspect", test), lambda: inspect(reference, test, settings, calibration, roi))
        task.signals.finished.connect(self._inspection_done)
        self.analysis_pool.start(task)

    def _inspection_done(self, tag, result, error):
        self.inspect_panel.inspect_button.setEnabled(self.reference is not None)
        if error:
            QMessageBox.warning(self, self.t("Operation failed"), self.t(error))
            return
        if tag[1] is not self.shown:
            return
        self.inspection, self.inspected_image = result, tag[1]
        self._stale_notified.discard("inspect")
        self.inspect_panel.show_result(result)
        self._draw_inspection()
        self.toggle_difference(self.inspect_panel.difference.isChecked())
        self.set_status("Inspection: {verdict} · {count} defects", verdict="PASS" if result.passed else "FAIL", count=len(result.defects))

    def _draw_inspection(self, highlight: int | None = None):
        view = self.views["Result"]
        if self.inspection is None:
            view.clear_overlay("defects")
            return
        polygons = [defect.polygon for defect in self.inspection.defects]
        items = [path_item(polygons, DEFECT_COLOR, 2.4)]
        if self.display_override is not None:     # the heat map is in reference coordinates
            items = [path_item([[(d.x, d.y), (d.x + d.width, d.y), (d.x + d.width, d.y + d.height), (d.x, d.y + d.height)]
                                for d in self.inspection.defects], "#FFFFFF", 2.0)]
        for defect in self.inspection.defects:
            x, y = (defect.x, defect.y) if self.display_override is not None else defect.polygon[0]
            items.append(LabelItem(x + 8, y - 10, str(defect.id), "#FFFFFF", "#B3261E"))
        if highlight is not None and 0 < highlight <= len(self.inspection.defects):
            items.append(path_item([self.inspection.defects[highlight - 1].polygon], HIGHLIGHT_COLOR, 4))
        view.set_overlay("defects", items)

    def highlight_defect(self, defect_id: int):
        if self.inspection is None or not 0 < defect_id <= len(self.inspection.defects):
            return
        self._draw_inspection(defect_id)
        center = self.inspection.defects[defect_id - 1].polygon.mean(axis=0)
        self.views["Result"].centerOn(float(center[0]), float(center[1]))

    def toggle_difference(self, checked: bool):
        self.display_override = heatmap(self.inspection) if checked and self.inspection is not None else None
        self.refresh_images()
        self._draw_inspection()

    # ------------------------------------------------------------------ quality
    def update_quality(self):
        if self.bottom_tabs.currentWidget() is not self.quality_panel:
            return
        original, shown = self.document.original, self.shown
        if not comparable(original, shown):
            self._quality_for = None
            self.quality_panel.show_quality(None, "Quality metrics need two images of the same size." if shown is not None else "")
            return
        key = (id(original), id(shown))
        if key == self._quality_for:
            return
        self._quality_for = key
        task = self.make_task(("quality", shown), lambda: quality(original, shown))
        # Results are delivered to bound methods: a lambda has no receiver object,
        # so its queued call would be lost when the finished task is deleted.
        task.signals.finished.connect(self._quality_done)
        self.analysis_pool.start(task)

    def _quality_done(self, tag, value, error):
        self.quality_panel.show_quality(value if not error and tag[1] is self.shown else None, error)

    # ------------------------------------------------------------------ keeping results honest
    def sync_workflow_overlays(self):
        """Called after every refresh: drop results that no longer match the visible image."""
        shown, base = self.shown, self.current
        if self.roi is not None and (base is None or self.roi_shape != base.shape[:2]):
            self.roi, self.roi_shape = None, None
            self.set_status("The region of interest was cleared because the image size changed.")
        self._draw_roi()
        if self.measurement is not None and self.measured_image is not shown:
            self.measurement, self.measured_image = None, None
            self.measure_panel.show_measurement(None, stale=True)
        if self.inspection is not None and self.inspected_image is not shown:
            self.inspection, self.inspected_image, self.display_override = None, None, None
            self.inspect_panel.show_result(None, stale=True)
        self._draw_measurement()
        self._draw_inspection()
        self._draw_points()
        self.update_quality()

    # ------------------------------------------------------------------ point picking
    def pick_point(self, name: str, fx: float, fy: float):
        op = BY_KEY.get(self.current_key) if self.current_key else None
        if op is None or not op.picks_point or self.current is None:
            return
        pairs = op.point_params
        x_name, y_name = pairs[self._point_index % len(pairs)]
        self.param_panel.set_values({x_name: round(fx * 100, 1), y_name: round(fy * 100, 1)})
        self._point_index = (self._point_index + 1) % len(pairs)
        if len(pairs) > 1:
            labels = ("top-left", "top-right", "bottom-right", "bottom-left")
            self.set_status("Corner set. Next: click the {corner} corner.", corner=labels[self._point_index] if len(pairs) == 4 else str(self._point_index + 1))

    def _draw_points(self):
        op = BY_KEY.get(self.current_key) if self.current_key else None
        for name, view in self.views.items():
            image = self.document.original if name == "Original" else self.current
            if op is None or len(op.point_params) < 2 or image is None:
                view.clear_overlay("points")
                continue
            values = self.parameters()
            points = [(values[x] / 100 * (image.shape[1] - 1), values[y] / 100 * (image.shape[0] - 1)) for x, y in op.point_params]
            items = [path_item([points], POINT_COLOR, 2)]
            items += [LabelItem(x, y, str(index), "#04210F", POINT_COLOR) for index, (x, y) in enumerate(points, start=1)]
            view.set_overlay("points", items)

    # ------------------------------------------------------------------ solutions
    def start_solution(self, key: str):
        """Open the solution's sample and run its workflow (welcome screen cards)."""
        solution = BY_SOLUTION[key]
        self.open_path(str(sample_path(solution.sample)))
        if self.document.original is None:
            return
        self.apply_solution(key)

    def apply_solution(self, key: str):
        """Configure panels for a solution and replay its recipe on the current image."""
        solution = BY_SOLUTION[key]
        if solution.analysis is not None:
            self.measure_panel.set_settings(solution.analysis)
        if solution.calibration is not None:
            self.measure_panel.set_calibration(solution.calibration)
        if solution.inspection is not None:
            self.inspect_panel.set_settings(solution.inspection)
        if solution.reference:
            self.set_reference_path(sample_path(solution.reference))
        self.bottom_tabs.setCurrentWidget(self.tab_widgets[solution.tab])
        self.set_view_mode(solution.view)
        if solution.tool:
            item = self.operation_items[solution.tool]
            self.group_items[BY_KEY[solution.tool].group].setExpanded(True)
            self.tree.setCurrentItem(item)
        if self.current is None:
            return
        steps = list(solution.steps)
        image = self.current
        if not steps:
            self._solution_follow_up(solution.tab)
            return
        task = self.make_task(("solution", key, image), lambda: run_recipe(image, steps))
        task.signals.finished.connect(self._solution_done)
        self.analysis_pool.start(task)
        self.set_status("Applying recipe…")
        LOGGER.info("Solution %s started", key)

    def _solution_done(self, tag, outputs, error):
        _kind, key, image = tag
        if error:
            QMessageBox.critical(self, self.t("Operation failed"), self.t(error))
            return
        if self.current is not image:
            return                                   # the user moved on meanwhile
        for step, result, info in outputs:
            self.document.commit(step.key, step.params, result, info, step.region)
        self.cancel_preview()
        self.refresh()
        solution = BY_SOLUTION[key]
        self.set_status("Applied “{solution}”.", solution=self.t(solution.title))
        self._solution_follow_up(solution.tab)

    def _solution_follow_up(self, tab: str):
        follow_up = {"measure": self.run_measure, "inspect": self.run_inspection}.get(tab)
        if follow_up:
            follow_up()
