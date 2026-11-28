"""The window shell and its workspaces, driven like a user would (offscreen)."""

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

import make_samples
import shell
from analysis import Calibration
from catalog import BY_KEY
from engine import load_image, save_image
from operations import OperationResult
from shell import MainWindow
from widgets.params import NumberControl
from widgets.viewer import PyramidItem


def wait_until(application, condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        application.processEvents()
        time.sleep(0.01)
    return condition()


def photo_of_page(target_corners, size=(1000, 800), seed=5):
    """A page warped onto a brownish, textured desk."""
    height, width = size
    rng = np.random.default_rng(seed)
    page = make_samples.document_page()
    source = np.float32([[0, 0], [page.shape[1], 0], [page.shape[1], page.shape[0]], [0, page.shape[0]]])
    homography = cv2.getPerspectiveTransform(source, np.float32(target_corners))
    warped = cv2.warpPerspective(page, homography, (width, height))
    mask = cv2.warpPerspective(np.full(page.shape, 255, np.uint8), homography, (width, height))
    desk = np.dstack([np.full((height, width), value, np.float32) for value in (60, 95, 140)])
    desk += rng.normal(0, 8, desk.shape)
    photo = np.where(mask[..., None] > 0, np.dstack([warped] * 3).astype(np.float32), desk)
    return np.clip(photo, 0, 255).astype(np.uint8)


PAGE = [(210, 120), (640, 190), (560, 900), (110, 820)]


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.window.resize(1366, 768)
        self.window.show()
        # Never block on modal prompts in tests; individual tests override this.
        self.prompt = patch.object(MainWindow, "_confirm_discard", return_value=True)
        self.prompt.start()
        self.edit = self.window.workspaces["edit"]
        self.measure = self.window.workspaces["measure"]
        self.inspect = self.window.workspaces["inspect"]
        self.document = self.window.workspaces["document"]
        self.batch = self.window.workspaces["batch"]

    def tearDown(self):
        self.window.state.jobs.wait(10000)
        self.batch.wait()
        self.app.processEvents()
        self.window.close()
        self.window.deleteLater()                   # closed windows must not keep timers or styles alive
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.prompt.stop()

    def open_array(self, image, workspace="edit"):
        self.window.state.open_image(image)
        self.window.switch(workspace)

    def preview(self, key, **params):
        edit = self.edit
        edit.select_operation(key)
        if params:
            edit.param_panel.set_values(params)
        edit.debounce.stop()
        edit.run_preview()
        self.assertTrue(wait_until(self.app, edit.ready_to_commit), "preview did not finish")

    # ================================================================== shell
    def test_starts_on_home_and_workspaces_show_an_empty_state(self):
        window = self.window
        self.assertIs(window.active, window.workspaces["home"])
        self.assertGreaterEqual(len(window.workspaces["home"].cards), 4)
        window.switch("measure")
        self.assertIs(window.stage.currentWidget(), window.empty)
        self.assertFalse(window.drawer_frame.isVisible())
        self.open_array(np.zeros((10, 10), np.uint8), "measure")
        self.assertIs(window.stage.currentWidget(), window.viewer)
        self.assertTrue(window.rail_buttons["measure"].isChecked())

    def test_collapsing_the_drawer_gives_the_space_to_the_viewer(self):
        window = self.window
        self.open_array(np.zeros((300, 400), np.uint8))
        self.app.processEvents()
        with_drawer = window.stage.height()
        window.show_drawer(False)
        self.app.processEvents()
        self.assertFalse(window.drawer_frame.isVisible())
        self.assertFalse(window.viewer.drawer_button.isChecked())
        self.assertGreater(window.stage.height(), with_drawer + 100)
        window.switch("measure")
        self.assertTrue(window.drawer_frame.isVisible(), "each workspace remembers its own drawer")
        window.switch("edit")
        self.assertFalse(window.drawer_frame.isVisible())

    def test_switching_workspaces_removes_overlays_and_drawing_modes(self):
        window = self.window
        image = np.zeros((120, 200), np.uint8)
        cv2.circle(image, (100, 60), 20, 255, -1)
        self.open_array(image, "measure")
        self.measure.start_scale_line()
        self.assertEqual(window.viewer.result_view.tool_mode, "line")
        window.escape()
        self.assertEqual(window.viewer.result_view.tool_mode, "pan")
        self.measure.run()
        self.assertTrue(wait_until(self.app, lambda: self.measure.measurement is not None))
        self.assertIn("measure", window.viewer.result_view.overlays)
        window.switch("edit")
        self.assertNotIn("measure", window.viewer.result_view.overlays)
        window.switch("measure")
        self.assertIn("measure", window.viewer.result_view.overlays)

    def test_language_and_theme_preserve_image_history_and_parameters(self):
        window = self.window
        self.open_array(np.arange(64, dtype=np.uint8).reshape(8, 8))
        self.preview("gamma", gamma=1.25)
        window.set_language("tr")
        window.set_theme("light")
        self.assertEqual((window.state.language, window.state.theme), ("tr", "light"))
        self.assertEqual(self.edit.tools_label.text(), "ARAÇLAR")
        self.assertEqual(window.rail_buttons["edit"].text.text(), "Düzenle")
        self.assertEqual(self.edit.param_panel.values()["gamma"], 1.25)
        self.assertEqual(self.edit.history_list.item(0).text(), "00  Özgün")
        self.edit.select_operation("threshold")
        self.edit.param_panel.set_values({"method": "Manual"})
        self.assertEqual(self.edit.param_panel.controls["method"].currentText(), "Elle")
        self.assertEqual(self.edit.param_panel.values()["method"], "Manual")

    def test_every_launch_starts_in_english_dark(self):
        self.window.set_language("tr")
        self.window.set_theme("light")
        second = MainWindow()
        try:
            self.assertEqual((second.state.language, second.state.theme), ("en", "dark"))
        finally:
            second.close()

    def test_window_fits_the_screen_and_has_no_course_branding(self):
        fresh = MainWindow()                          # the default size, not the one set in setUp
        try:
            available = fresh.screen().availableGeometry()
            self.assertLessEqual(fresh.frameGeometry().width(), available.width())
            self.assertLessEqual(fresh.frameGeometry().height(), available.height())
            self.assertNotIn("COMP 4360", fresh.windowTitle())
        finally:
            fresh.close()

    # ================================================================== edit
    def test_preview_apply_undo_redo_reset(self):
        window = self.window
        original = np.arange(64, dtype=np.uint8).reshape(8, 8)
        self.open_array(original)
        self.assertFalse(self.edit.apply_button.isEnabled(), "Apply needs a selected tool")
        self.preview("negative")
        self.assertTrue(np.array_equal(self.edit.preview, 255 - original))
        self.assertIs(window.viewer.result_view.image, self.edit.preview)
        self.assertEqual(window.state.document.cursor, 0)
        self.edit.apply()
        self.assertEqual(window.state.document.cursor, 1)
        self.assertTrue(np.array_equal(window.state.current, 255 - original))
        self.assertTrue(window.state.document.is_modified)
        window.undo()
        self.assertTrue(np.array_equal(window.state.current, original))
        window.redo()
        self.assertEqual(window.state.document.cursor, 1)
        self.edit.reset()
        self.assertEqual(len(window.state.document.history), 1)

    def test_apply_without_preview_runs_in_worker(self):
        window = self.window
        started, release = threading.Event(), threading.Event()

        def controlled(image, key, params, original, roi=None):
            started.set()
            release.wait(5)
            return OperationResult(255 - image), None

        self.open_array(np.arange(64, dtype=np.uint8).reshape(8, 8))
        try:
            with patch("workspaces.edit.preview_job", controlled):
                self.edit.select_operation("negative")
                self.edit.debounce.stop()
                before = time.monotonic()
                self.edit.apply()
                self.assertLess(time.monotonic() - before, 0.5)
                self.assertTrue(started.wait(2))
                self.assertEqual(window.state.document.cursor, 0)
                self.assertFalse(self.edit.apply_button.isEnabled())
                release.set()
                self.assertTrue(wait_until(self.app, lambda: window.state.document.cursor == 1))
        finally:
            release.set()

    def test_latest_preview_wins_and_old_preview_stays_visible(self):
        window = self.window
        started, release = threading.Event(), threading.Event()
        calls = []

        def controlled(image, key, params, original, roi=None):
            calls.append(key)
            if len(calls) == 2:
                started.set()
                release.wait(5)
            return OperationResult(np.full_like(image, 17 if key == "negative" else 42)), None

        self.open_array(np.zeros((8, 8), np.uint8))
        try:
            with patch("workspaces.edit.preview_job", controlled):
                self.preview("negative")
                shown = self.edit.preview
                self.edit.select_operation("gray")
                self.edit.debounce.stop()
                self.edit.run_preview()
                self.assertTrue(started.wait(2))
                self.assertIs(self.edit.shown, shown)              # no flicker while the next job runs
                self.assertTrue(window.viewer.badges["Result"].isVisibleTo(window))
                self.edit.select_operation("flip_h")
                self.edit.debounce.stop()
                self.edit.run_preview()                           # waits for the running job
                self.assertEqual(calls, ["negative", "gray"])
                release.set()
                self.assertTrue(wait_until(self.app, lambda: calls == ["negative", "gray", "flip_h"] and self.edit.ready_to_commit()))
                self.assertTrue(np.all(self.edit.preview == 42))
        finally:
            release.set()

    def test_operation_info_reaches_the_status_and_history(self):
        self.open_array(np.array([[0, 10, 200, 250]] * 4, np.uint8))
        self.preview("threshold")
        self.assertIn("T =", self.window.status.text())
        self.edit.apply()
        self.assertIn("T =", self.edit.history_list.item(1).toolTip())

    def test_clicks_set_seed_and_perspective_corners(self):
        window = self.window
        self.open_array(np.zeros((100, 200, 3), np.uint8))
        self.edit.select_operation("region_grow")
        self.edit.point_clicked("Original", 0.25, 0.75)
        self.assertEqual((self.edit.param_panel.values()["seed_x"], self.edit.param_panel.values()["seed_y"]), (25.0, 75.0))
        self.edit.select_operation("perspective")
        for fx, fy in ((0.1, 0.1), (0.9, 0.12), (0.88, 0.9), (0.12, 0.88)):
            self.edit.point_clicked("Original", fx, fy)
        values = self.edit.param_panel.values()
        self.assertEqual((values["x1"], values["y1"], values["x3"], values["y4"]), (10.0, 10.0, 88.0, 88.0))
        self.preview("perspective")
        self.assertIn("points", window.viewer.views["Original"].overlays)
        window.switch("measure")
        self.assertNotIn("points", window.viewer.views["Original"].overlays)

    def test_odd_kernel_snaps_and_dependent_controls_disable(self):
        control = NumberControl(BY_KEY["gaussian"].parameters[0])
        control.spin.setValue(4)
        self.assertEqual(control.value(), 5)
        self.window.switch("edit")
        self.edit.select_operation("threshold")
        manual = self.edit.param_panel.controls["value"]
        self.assertFalse(manual.isEnabled())                # Otsu ignores the manual value
        self.edit.param_panel.set_values({"method": "Manual"})
        self.assertTrue(manual.isEnabled())

    def test_tool_search_view_modes_histogram_and_quality(self):
        window = self.window
        self.window.switch("edit")
        self.edit.search.setText("gamma")
        self.assertTrue(self.edit.group_items["Intensity"].isExpanded())
        self.assertFalse(self.edit.operation_items["gamma"].isHidden())
        self.assertTrue(self.edit.operation_items["negative"].isHidden())
        self.edit.search.clear()
        image = np.dstack([np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1))] * 3)
        self.open_array(image)
        window.set_view_mode("split")
        self.assertTrue(window.viewer.cards["Split"].isVisibleTo(window))
        self.assertFalse(window.viewer.cards["Original"].isVisibleTo(window))
        window.set_view_mode("result")
        self.assertTrue(window.viewer.cards["Result"].isVisibleTo(window))
        self.assertFalse(window.viewer.cards["Original"].isVisibleTo(window))
        self.edit.hist_mode.setCurrentIndex(1)
        self.assertEqual(set(self.edit.histogram_view.series), {"R", "G", "B"})
        self.preview("gaussian")
        self.assertTrue(wait_until(self.app, lambda: "SSIM" in self.edit.quality_label.text()))

    def test_region_of_interest_limits_preview_and_is_saved_in_history(self):
        window = self.window
        self.open_array(np.full((40, 60), 50, np.uint8))
        window.viewer.roi_button.setChecked(True)
        self.assertEqual(window.viewer.result_view.tool_mode, "roi")
        window._roi_drawn("Result", 10, 5, 20, 10)
        self.assertEqual(window.state.roi, (10, 5, 20, 10))
        self.assertEqual(window.viewer.result_view.tool_mode, "pan")
        self.assertIn("roi", window.viewer.views["Original"].overlays)
        self.preview("negative")
        self.assertEqual(int(np.count_nonzero(self.edit.preview == 205)), 200)
        self.edit.apply()
        self.assertEqual(window.state.document.recipe()[0].region, (10 / 60, 5 / 40, 20 / 60, 10 / 40))
        window.state.clear_roi()
        self.assertIsNone(window.state.roi)
        self.assertNotIn("roi", window.viewer.views["Original"].overlays)

    def test_pan_is_synchronized_between_panels(self):
        viewer = self.window.viewer
        self.open_array(np.zeros((2000, 3000), np.uint8))
        self.app.processEvents()
        viewer.views["Original"].set_absolute_zoom(1.0)
        viewer.views["Result"].set_absolute_zoom(1.0)
        viewer.views["Original"].center_on_fraction(0.8, 0.7)
        viewer._sync_pan("Original", 0.8, 0.7)
        fx, fy = viewer.views["Result"].center_fraction()
        self.assertAlmostEqual(fx, 0.8, delta=0.02)
        self.assertAlmostEqual(fy, 0.7, delta=0.02)

    def test_pyramid_keeps_thin_lines_when_zoomed_out(self):
        image = np.zeros((2000, 2000), np.uint8)
        image[:, 1000] = 255
        item = PyramidItem()
        item.set_image(image)
        item.update_for(0.1)
        self.assertGreater(item.level, 0)
        self.assertEqual(item.sceneBoundingRect().width(), 2000)

    # ================================================================== measure and inspect
    def test_measure_is_live_fills_table_overlay_and_highlight(self):
        window = self.window
        image = np.zeros((120, 200), np.uint8)
        for x in (40, 100, 160):
            cv2.circle(image, (x, 60), 15, 255, -1)
        window.state.set_calibration(Calibration(make_samples.CELL_UNITS_PER_PIXEL, "µm"))
        self.open_array(image, "measure")                          # no button: opening measures
        self.assertEqual(self.measure.unit.currentData(), "µm")
        self.assertTrue(wait_until(self.app, lambda: self.measure.measurement is not None))
        self.assertEqual(self.measure.table.rowCount(), 3)
        self.assertIn("µm", self.measure.table.horizontalHeaderItem(1).text())
        self.measure.table.selectRow(1)
        self.assertIn("highlight", window.viewer.result_view.overlays)
        # A new result (dark discs on white) is measured again by itself; Auto tone still finds the discs.
        window.state.commit("negative", {}, 255 - image)
        self.assertIsNone(self.measure.measurement)
        self.assertNotIn("measure", window.viewer.result_view.overlays)
        self.assertTrue(wait_until(self.app, lambda: self.measure.measured_image is window.state.current))
        self.assertEqual(len(self.measure.measurement.objects), 3)
        self.measure.min_area.setValue(5000)                        # a setting change measures again
        self.assertTrue(wait_until(self.app, lambda: self.measure.measurement.settings.min_area == 5000))
        self.assertEqual(self.measure.table.rowCount(), 0)
        self.assertIn("area limits", self.measure.summary.text())

    def test_measuring_a_second_file_replaces_the_first(self):
        window = self.window
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "cells.png", Path(folder) / "discs.png"
            save_image(str(first), make_samples.cells())
            save_image(str(second), make_samples.touching_discs())
            window.open_path(str(first), "measure")
            self.assertTrue(wait_until(self.app, lambda: self.measure.measurement is not None, 20))
            window.open_path(str(second), "measure")
            self.assertTrue(wait_until(self.app, lambda: self.measure.measured_image is window.state.current, 20))
            self.measure.source.setCurrentIndex(self.measure.source.findData("Watershed split"))
            self.assertTrue(wait_until(self.app, lambda: self.measure.measurement.settings.source == "Watershed split", 20))
            self.assertEqual(len(self.measure.measurement.objects), 7)

    def test_scale_line_sets_calibration(self):
        window = self.window
        self.open_array(np.zeros((100, 300), np.uint8), "measure")
        self.measure.start_scale_line()
        self.assertEqual(window.viewer.result_view.tool_mode, "line")
        with patch.object(QInputDialog, "getItem", return_value=("mm", True)), \
                patch.object(QInputDialog, "getDouble", return_value=(10.0, True)):
            self.measure.line_drawn("Result", 50, 50, 250, 50)
        self.assertEqual(window.state.calibration.unit, "mm")
        self.assertAlmostEqual(window.state.calibration.units_per_pixel, 0.05)
        self.assertEqual(self.measure.unit.currentData(), "mm")
        self.assertEqual(window.viewer.result_view.tool_mode, "pan")

    def test_find_differences_lists_them_and_rules_add_a_verdict(self):
        window = self.window
        self.inspect.set_mode("check")                                      # quality control mode
        self.open_array(make_samples.part(defective=True, displaced=True), "inspect")
        self.assertIn("load the reference", self.inspect.details.text())       # the next step is spelled out
        window.state.set_reference(make_samples.part(), "golden.png")
        self.assertIs(window.viewer.views["Original"].image, window.state.reference)
        self.assertTrue(wait_until(self.app, lambda: self.inspect.result is not None))   # live: no button
        self.assertEqual(self.inspect.verdict.text(), "3 differences")      # differences first, no verdict
        self.assertEqual(self.inspect.verdict.property("state"), "found")
        self.assertFalse(self.inspect.rules.isVisibleTo(window))
        self.assertEqual(self.inspect.table.rowCount(), 3)
        self.inspect.decide.setChecked(True)                                # quality control on
        self.assertTrue(self.inspect.rules.isVisibleTo(window))
        self.assertEqual(self.inspect.verdict.text(), "FAIL")
        self.inspect.max_defects.setValue(5)
        self.assertTrue(wait_until(self.app, lambda: self.inspect.verdict.text() == "PASS"))
        self.assertIn("defects", window.viewer.result_view.overlays)
        self.inspect.difference.setChecked(True)
        self.assertIs(window.viewer.result_view.image, self.inspect.heat_map())
        self.inspect.difference.setChecked(False)
        self.assertIs(window.viewer.result_view.image, window.state.current)

    def test_spot_the_difference_game(self):
        from inspection import to_test
        window = self.window
        with patch("shell.random.choice", lambda options: options[0]):     # the cats pair (detected differences)
            window.workspaces["home"].cards["spot_differences"].sample_button.click()
        self.assertIs(window.active, self.inspect)
        self.assertEqual(self.inspect.mode, "game")
        self.assertTrue(wait_until(self.app, lambda: self.inspect.result is not None, 20))
        spots = self.inspect.spots
        self.assertGreaterEqual(len(spots), 4)
        self.assertFalse(self.inspect.table.isVisibleTo(window))            # the list would give the answers away
        self.assertNotIn("defects", window.viewer.result_view.overlays)
        self.assertIn(f"0 / {len(spots)}", self.inspect.score.text())
        reference, current = window.state.reference, window.state.current
        x, y = spots[0].center                                               # a hit on the first picture
        self.inspect.point_clicked("Original", x / reference.shape[1], y / reference.shape[0])
        tx, ty = to_test(self.inspect.result, *spots[1].center)              # a hit on the second picture
        self.inspect.point_clicked("Result", tx / current.shape[1], ty / current.shape[0])
        self.inspect.point_clicked("Original", x / reference.shape[1], y / reference.shape[0])   # same spot again
        self.assertEqual(self.inspect.found, [0, 1])
        self.inspect.point_clicked("Original", 0.01, 0.99)                   # nothing there
        self.assertEqual(self.inspect.mistakes, 1)
        self.assertIn("game", window.viewer.views["Original"].overlays)
        self.assertIn("game", window.viewer.views["Result"].overlays)
        self.assertIn(f"2 / {len(spots)}", self.inspect.score.text())
        self.inspect.give_hint()
        self.assertNotIn(self.inspect.hint, self.inspect.found)
        self.assertEqual(self.inspect.hints, 1)
        for index in range(2, len(spots)):                                   # find the rest
            x, y = spots[index].center
            self.inspect.point_clicked("Original", x / reference.shape[1], y / reference.shape[0])
        self.assertIn("Well done", self.inspect.details.text())
        self.assertEqual(self.inspect.verdict.property("state"), "pass")
        self.assertFalse(self.inspect.hint_button.isEnabled())
        self.inspect.new_game()
        self.assertEqual(self.inspect.found, [])
        self.inspect.reveal_all()
        self.assertIn("Orange circles", self.inspect.details.text())
        self.inspect.mode_buttons["check"].click()                           # same images, quality control view
        self.assertTrue(self.inspect.table.isVisibleTo(window))
        self.assertNotIn("game", window.viewer.views["Original"].overlays)
        window.state.document.mark_saved()

    def test_new_puzzle_uses_the_answer_key(self):
        window = self.window
        self.assertTrue(window.new_puzzle())
        self.assertIs(window.active, self.inspect)
        self.assertTrue(window.file_label.text().startswith("puzzle_"))
        self.assertTrue(wait_until(self.app, lambda: self.inspect.result is not None, 20))
        self.assertEqual(len(self.inspect.spots), 6)                        # exactly the generated changes
        self.assertIs(self.inspect.spots, self.inspect.answer_key[2])
        first = window.state.current
        self.inspect.puzzle_button.click()                                  # a different pair each time
        self.assertTrue(wait_until(self.app, lambda: self.inspect.inspected_image is window.state.current
                                   and window.state.current is not first, 20))
        self.assertEqual(len(self.inspect.spots), 6)
        window.state.document.mark_saved()

    def test_sample_cards_rotate_without_repeating(self):
        from presets import BY_SOLUTION
        solution = BY_SOLUTION["count_cells"]
        picked = [self.window._pick_sample(solution)[0] for _ in range(30)]
        self.assertEqual(set(picked), {"cells.png", "rice.png", "rice2.jpg"})
        self.assertTrue(all(a != b for a, b in zip(picked, picked[1:])))
        for key in ("clean_document", "explore"):
            names = {self.window._pick_sample(BY_SOLUTION[key])[0] for _ in range(20)}
            self.assertGreaterEqual(len(names), 2, key)

    def test_rice_sample_is_not_measured_with_the_cell_scale(self):
        window = self.window
        with patch("shell.random.choice", lambda options: next(o for o in options if o[0] == "rice.png")):
            window.workspaces["home"].cards["count_cells"].sample_button.click()
        self.assertEqual(window.state.calibration.unit, "px")
        self.assertTrue(wait_until(self.app, lambda: self.measure.measurement is not None, 20))
        self.assertGreater(len(self.measure.measurement.objects), 60)
        self.assertFalse(window.state.document.is_modified)                 # a demo recipe is not unsaved work
        self.assertNotIn("•", window.file_label.text())

    def test_file_name_menu_lists_the_samples(self):
        window = self.window
        window._fill_samples_menu()
        names = [action.text() for action in window.samples_menu.actions()]
        self.assertIn("cells.png", names)
        self.assertIn("v1.jpg", names)
        next(action for action in window.samples_menu.actions() if action.text() == "cells.png").trigger()
        self.assertEqual(window.file_label.text(), "cells.png")
        self.assertIs(window.active, self.edit)

    def test_preview_follows_a_dragged_slider(self):
        window = self.window
        self.open_array(load_image(str(Path(__file__).resolve().parents[1] / "samples" / "cells.png")))
        self.edit.select_operation("rotate")
        shown = []
        started = time.monotonic()
        angle = 0
        while time.monotonic() - started < 1.5:                             # a continuous drag, no pause
            angle = (angle + 3) % 90
            self.edit.param_panel.set_values({"angle": float(angle)})
            self.app.processEvents()
            if self.edit.preview is not None and (not shown or shown[-1] is not self.edit.preview):
                shown.append(self.edit.preview)
            time.sleep(0.01)
        self.assertGreaterEqual(len(shown), 3, "the picture must move while the slider moves")
        self.assertFalse(self.edit.ready_to_commit())                       # a newer value is still pending

    def test_own_pictures_for_the_game_ask_for_both(self):
        window = self.window
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "a.png", Path(folder) / "b.png"
            image = make_samples.part()
            save_image(str(first), image)
            changed = image.copy()
            changed[100:140, 100:140] = 0
            save_image(str(second), changed)
            with patch.object(window, "ask_image_path", side_effect=[str(first), str(second)]) as ask:
                window.workspaces["home"].cards["spot_differences"].own_button.click()
            self.assertEqual(ask.call_count, 2)
            self.assertEqual(window.state.reference_name, "a.png")
            self.assertEqual(window.file_label.text(), "b.png")
            self.assertTrue(wait_until(self.app, lambda: self.inspect.result is not None, 20))
            self.assertEqual(len(self.inspect.spots), 1)

    def test_ruler_measures_lines_in_calibrated_units(self):
        window = self.window
        self.open_array(np.zeros((200, 300), np.uint8), "measure")
        self.measure.mode_buttons["ruler"].click()
        self.assertEqual(self.measure.mode, "ruler")
        self.assertTrue(self.measure.draw_lines.isChecked())
        self.assertEqual(window.viewer.result_view.tool_mode, "line")        # ready to drag at once
        self.assertFalse(self.measure.count_box.isVisibleTo(window))
        self.assertTrue(self.measure.ruler_hint.isVisibleTo(window))         # pixels only: the scale is explained
        self.measure.line_drawn("Result", 10, 10, 40, 50)                   # 30-40-50 triangle
        self.assertEqual(self.measure.lines_table.rowCount(), 1)
        self.assertEqual(self.measure.lines_table.item(0, 1).text(), "50.000")
        self.assertIn("ruler", window.viewer.result_view.overlays)
        self.assertEqual(window.viewer.result_view.tool_mode, "line")        # keeps drawing
        self.measure.line_drawn("Result", 100, 100, 200, 100)              # horizontal, 100 px
        self.assertIn("2 lines", self.measure.summary.text())
        # The second line lies over a 25 mm marker: make it the scale.
        self.measure.lines_table.selectRow(self.measure._row_of(2))
        with patch.object(QInputDialog, "getItem", return_value=("mm", True)), \
                patch.object(QInputDialog, "getDouble", return_value=(25.0, True)):
            self.measure.line_scale_button.click()
        self.assertAlmostEqual(window.state.calibration.units_per_pixel, 0.25)
        self.assertEqual(self.measure.lines_table.item(self.measure._row_of(1), 1).text(), "12.500")
        self.assertFalse(self.measure.ruler_hint.isVisibleTo(window))
        self.measure.lines_table.selectRow(self.measure._row_of(1))
        self.measure.delete_line()
        self.assertEqual(len(self.measure.lines), 1)
        window.escape()                                                     # Esc stops drawing
        self.assertFalse(self.measure.draw_lines.isChecked())
        self.assertEqual(window.viewer.result_view.tool_mode, "pan")
        self.measure.mode_buttons["count"].click()
        self.assertNotIn("ruler", window.viewer.result_view.overlays)
        window.state.commit("rot_90_cw", {}, np.zeros((300, 200), np.uint8))    # another size: the lines go
        self.assertEqual(self.measure.lines, [])

    def test_sample_card_opens_the_workspace_and_measures(self):
        window = self.window
        with patch("shell.random.choice", lambda options: options[0]):     # the main sample (cells.png)
            window.workspaces["home"].cards["count_cells"].sample_button.click()
        self.assertTrue(wait_until(self.app, lambda: self.measure.measurement is not None, 20))
        self.assertIs(window.active, self.measure)
        self.assertEqual(window.state.document.recipe()[0].key, "median")
        self.assertGreater(len(self.measure.measurement.objects), 30)
        self.assertEqual(window.state.calibration.unit, "µm")
        window.state.document.mark_saved()

    # ================================================================== document
    def test_document_finds_the_page_and_handles_update_the_preview(self):
        window = self.window
        photo = photo_of_page(PAGE)
        self.open_array(photo, "document")
        self.assertTrue(wait_until(self.app, lambda: self.document.preview is not None))
        quad = window.viewer.quad
        self.assertTrue(quad.active)
        error = np.max(np.abs(quad.corners() - np.float32(PAGE)) / np.float32([photo.shape[1], photo.shape[0]]))
        self.assertLess(error, 0.02)
        self.assertIn("Page found", self.document.page_status.text())
        first = self.document.preview
        self.assertAlmostEqual(first.shape[0] / first.shape[1], 2 ** 0.5, delta=0.02)    # A4 portrait
        quad.handles[2].setPos(quad.handles[2].pos() + QPointF(40, 30))                  # drag a corner
        quad.released.emit()
        self.assertTrue(wait_until(self.app, lambda: self.document.preview is not first))
        self.document.apply()
        self.assertTrue(wait_until(self.app, lambda: self.document.applied))
        keys = [step.key for step in window.state.document.history]
        self.assertEqual(keys, [None, "perspective", "document_clean"])
        self.assertFalse(window.state.document.history[1].params["auto"])    # a corner was dragged: keep it exact
        self.assertFalse(quad.active)
        self.assertEqual(window.viewer.mode, "result")
        self.document.adjust_again()
        self.assertEqual(window.state.document.cursor, 0)            # back to the photo
        self.assertTrue(quad.active)
        window.switch("edit")
        self.assertFalse(quad.active, "handles belong to the Document workspace only")

    def test_save_in_document_writes_the_flattened_page(self):
        window = self.window
        photo = photo_of_page(PAGE)
        self.open_array(photo, "document")
        self.assertTrue(wait_until(self.app, lambda: self.document.preview is not None))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "sayfa")
            with patch("shell.QFileDialog.getSaveFileName", return_value=(path, "PNG (*.png)")) as dialog:
                window.save_result()
            self.assertIn("_page.png", dialog.call_args[0][2])       # suggested name
            self.assertTrue(wait_until(self.app, lambda: not window.exporting, 20))
            saved = load_image(path + ".png")
            self.assertIs(window.state.current is not None, True)
            self.assertTrue(np.array_equal(saved, window.state.current))
            self.assertNotEqual(saved.shape[:2], photo.shape[:2])      # the page, not the photo
            self.assertAlmostEqual(saved.shape[0] / saved.shape[1], 2 ** 0.5, delta=0.02)
            self.assertTrue(self.document.applied)
            self.assertFalse(window.state.document.is_modified)
            self.assertTrue(window.state.document.history[1].params["auto"])  # untouched corners: batch-ready recipe

    def test_page_cut_by_the_frame_is_flagged(self):
        photo = photo_of_page([(300, 150), (900, 260), (760, 1150), (120, 980)])
        self.open_array(photo, "document")
        self.assertTrue(wait_until(self.app, lambda: self.document.detection is not None))
        self.assertIn("outside the photo", self.document.page_status.text())
        self.assertTrue(self.document.apply_button.isEnabled())

    def test_use_my_image_opens_the_photo_in_the_document_workspace(self):
        window = self.window
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a4_foto.jpg"
            save_image(str(path), photo_of_page(PAGE))
            with patch.object(window, "ask_image_path", return_value=str(path)):
                window.workspaces["home"].cards["clean_document"].own_button.click()
            self.assertIs(window.active, self.document)
            self.assertTrue(wait_until(self.app, lambda: self.document.detection is not None))
            self.assertTrue(self.document.detection.found)
            self.assertEqual(window.file_label.text(), "a4_foto.jpg")

    # ================================================================== batch and files
    def test_batch_page_measures_a_folder_and_writes_a_report(self):
        window = self.window
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder) / "in", Path(folder) / "out"
            source.mkdir()
            for index in range(2):
                image = np.zeros((80, 120), np.uint8)
                cv2.circle(image, (40 + index * 30, 40), 12, 255, -1)
                save_image(str(source / f"item_{index}.png"), image)
            window.switch("batch")
            self.batch.input_edit.setText(str(source))
            self.batch.output_edit.setText(str(target))
            self.assertIn("2", self.batch.count_label.text())
            self.batch.recipe_combo.setCurrentIndex(2)          # no edits
            self.batch.save_check.setChecked(False)
            self.batch.measure_check.setChecked(True)
            self.batch.start()
            self.assertTrue(wait_until(self.app, lambda: not self.batch.running, 20))
            self.assertIn("2", self.batch.status.text())
            self.assertTrue((target / "report.html").is_file())
            self.assertTrue(self.batch.report_button.isVisibleTo(window))

    def test_save_writes_the_visible_preview_and_marks_saved(self):
        window = self.window
        original = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.open_array(original)
        self.preview("negative")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "önizleme")
            with patch("shell.QFileDialog.getSaveFileName", return_value=(path, "PNG (*.png)")):
                window.save_result()                        # no question: Save writes what is shown
            self.assertTrue(wait_until(self.app, lambda: not window.exporting))
            self.assertTrue(np.array_equal(load_image(path + ".png"), 255 - original))
            self.assertEqual(window.state.document.cursor, 1)
            self.assertFalse(window.state.document.is_modified)
            self.assertNotIn("•", window.windowTitle())

    def test_unsaved_changes_prompt_can_cancel_close(self):
        self.prompt.stop()
        try:
            window = self.window
            self.open_array(np.zeros((4, 4), np.uint8))
            window.state.commit("negative", {}, np.full((4, 4), 255, np.uint8))
            with patch.object(QMessageBox, "exec", lambda box: 0):   # dialog closed = Cancel
                window.close_image()
            self.assertIsNotNone(window.state.original)
        finally:
            self.prompt.start()

    def test_close_image_clears_every_workspace_without_deleting_the_file(self):
        window = self.window
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "deneme_görseli.png"
            original = np.arange(64, dtype=np.uint8).reshape(8, 8)
            save_image(str(file), original)
            window.open_path(str(file))
            self.assertIs(window.active, self.edit)
            self.assertIn("deneme_görseli.png", window.windowTitle())
            self.preview("negative")
            self.edit.apply()
            opened = window.state.current
            self.assertTrue(window.close_button.isVisible())
            window.close_button.click()
            self.assertFalse(window.close_button.isVisible())
            self.assertIsNone(window.state.original)
            self.assertIsNone(self.edit.preview)
            self.assertEqual(self.edit.history_list.count(), 0)
            self.assertIsNone(self.edit.current_key)
            self.assertFalse(window.save_button.isEnabled())
            self.assertIs(window.stage.currentWidget(), window.empty)
            for view in window.viewer.views.values():
                self.assertIsNone(view.image)
            self.edit._preview_done(opened, "negative", {}, (OperationResult(255 - original), None), "")
            self.assertIsNone(self.edit.preview)                  # a late result of a closed image is ignored
            self.assertTrue(np.array_equal(load_image(str(file)), original))

    def test_transparent_png_is_shown_in_every_workspace(self):
        # A BGRA image (PNG with alpha) used to crash the viewer: Qt has no BGRA byte format.
        window = self.window
        rgba = np.zeros((40, 60, 4), np.uint8)
        rgba[..., 0], rgba[..., 3] = 200, 255
        rgba[10:30, 20:40, 3] = 0
        window.state.open_image(rgba)
        for key in ("document", "inspect", "measure", "edit"):
            window.switch(key)
            self.app.processEvents()
            self.assertEqual(window.viewer.views["Original"].image.shape, (40, 60, 4), key)   # drawn without error
        pixmap = window.viewer.views["Result"].item.levels[0]
        color = pixmap.toImage().pixelColor(5, 5)
        self.assertEqual((color.red(), color.green(), color.blue()), (0, 0, 200))   # BGR 200,0,0 is blue
        self.assertTrue(wait_until(self.app, lambda: not window.state.jobs.busy("measure")))

    def test_file_dialogs_start_in_the_samples_folder(self):
        folder = self.window._folder()
        self.assertEqual(folder.name, "samples")                    # the folder shipped next to the program
        self.assertTrue((folder / "cells.png").is_file())

    def test_shortcut_list_names_real_actions(self):
        self.assertTrue(any(keys == "Ctrl+Enter" for keys, _text in shell.SHORTCUTS))


if __name__ == "__main__":
    unittest.main()
