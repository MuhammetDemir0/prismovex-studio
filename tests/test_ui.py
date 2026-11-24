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

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox

import app as app_module
from app import MainWindow
from engine import load_image, save_image
from operations import OperationResult
from ui_components import NumberControl, PyramidItem
from catalog import BY_KEY


def wait_until(application, condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        application.processEvents()
        time.sleep(0.01)
    return condition()


class UiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        # Never block on modal prompts in tests; individual tests override this.
        self.prompt = patch.object(MainWindow, "_confirm_discard", return_value=True)
        self.prompt.start()

    def tearDown(self):
        self.window.pool.waitForDone(5000)
        self.window.close()
        self.prompt.stop()

    def open_array(self, image):
        self.window.document.open(image)
        self.window.refresh()

    def preview(self, key, **params):
        window = self.window
        window.select_operation(key)
        if params:
            window.param_panel.set_values(params)
        window.preview_timer.stop()
        window.run_preview()
        self.assertTrue(wait_until(self.app, lambda: window.preview_fresh), "preview did not finish")

    # ------------------------------------------------------------------ workflow
    def test_preview_apply_undo_redo_reset(self):
        window = self.window
        original = np.arange(64, dtype=np.uint8).reshape(8, 8)
        self.open_array(original)
        self.assertFalse(window.apply_button.isEnabled(), "Apply needs a selected tool")
        self.preview("negative")
        self.assertTrue(np.array_equal(window.preview, 255 - original))
        self.assertEqual(window.document.cursor, 0)
        window.apply_current()
        self.assertEqual(window.document.cursor, 1)
        self.assertTrue(np.array_equal(window.current, 255 - original))
        self.assertTrue(np.array_equal(window.document.original, original))
        self.assertTrue(window.document.is_modified)
        window.undo()
        self.assertTrue(np.array_equal(window.current, original))
        window.redo()
        self.assertEqual(window.document.cursor, 1)
        window.reset()
        self.assertEqual(len(window.document.history), 1)

    def test_apply_without_preview_runs_in_worker(self):
        window = self.window
        started, release = threading.Event(), threading.Event()

        def controlled(image, key, params, original, roi=None):
            started.set()
            release.wait(5)
            return OperationResult(255 - image), None

        self.open_array(np.arange(64, dtype=np.uint8).reshape(8, 8))
        with patch.object(window, "processor", controlled):
            window.select_operation("negative")
            window.preview_timer.stop()
            before = time.monotonic()
            window.apply_current()
            self.assertLess(time.monotonic() - before, 0.5)
            self.assertTrue(started.wait(2))
            self.assertEqual(window.document.cursor, 0)
            self.assertFalse(window.apply_button.isEnabled())
            release.set()
            self.assertTrue(wait_until(self.app, lambda: window.document.cursor == 1))

    def test_preview_queue_keeps_only_latest_request_and_old_preview_stays_visible(self):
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
            with patch.object(window, "processor", controlled):
                self.preview("negative")
                shown = window.preview
                window.select_operation("gray")
                window.preview_timer.stop()
                window.run_preview()
                self.assertTrue(started.wait(2))
                # While the new job runs, the previous preview stays on screen (no flicker).
                self.assertIs(window.shown, shown)
                self.assertTrue(window.panel_badges["Result"].isVisibleTo(window))
                window.select_operation("flip_h")
                window.preview_timer.stop()
                window.run_preview()                       # busy: must not start a third job
                self.assertEqual(calls, ["negative", "gray"])
                release.set()
                self.assertTrue(wait_until(self.app, lambda: calls == ["negative", "gray", "flip_h"] and window.preview_fresh))
                self.assertTrue(np.all(window.preview == 42))
        finally:
            release.set()

    def test_operation_info_reaches_the_status_and_history(self):
        window = self.window
        self.open_array(np.array([[0, 10, 200, 250]] * 4, np.uint8))
        self.preview("threshold")
        self.assertIn("T =", window.status.text())
        window.apply_current()
        self.assertIn("T =", window.history_list.item(1).toolTip())

    def test_seed_click_updates_region_growing_parameters(self):
        window = self.window
        self.open_array(np.zeros((20, 40), np.uint8))
        window.select_operation("region_grow")
        window.pick_point("Original", 0.25, 0.75)
        self.assertEqual(window.parameters()["seed_x"], 25.0)
        self.assertEqual(window.parameters()["seed_y"], 75.0)
        window.select_operation("gamma")
        window.pick_point("Original", 0.5, 0.5)            # ignored by tools without a seed
        self.assertNotIn("seed_x", window.parameters())

    # ------------------------------------------------------------------ parameters
    def test_odd_kernel_snaps_and_dependent_controls_disable(self):
        control = NumberControl(BY_KEY["gaussian"].parameters[0])
        control.spin.setValue(4)
        self.assertEqual(control.value(), 5)
        window = self.window
        window.select_operation("threshold")
        manual = window.param_panel.controls["value"]
        self.assertFalse(manual.isEnabled())                # Otsu ignores the manual value
        window.param_panel.set_values({"method": "Manual"})
        self.assertTrue(manual.isEnabled())

    def test_language_and_theme_preserve_image_history_and_parameters(self):
        window = self.window
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        self.open_array(image)
        self.preview("gamma", gamma=1.25)
        window.language_combo.setCurrentIndex(1)
        window.theme_combo.setCurrentIndex(1)
        self.assertEqual((window.language, window.theme), ("tr", "light"))
        self.assertEqual(window.title_label.text(), "Prismovex Studio")
        self.assertEqual(window.tools_label.text(), "ARAÇLAR")
        self.assertEqual(window.parameters()["gamma"], 1.25)
        self.assertEqual(window.history_list.item(0).text(), "00  Özgün")
        window.select_operation("threshold")
        window.param_panel.set_values({"method": "Manual"})
        self.assertEqual(window.param_panel.controls["method"].currentText(), "Elle")
        self.assertEqual(window.parameters()["method"], "Manual")

    def test_every_launch_starts_in_english_dark(self):
        self.window.language_combo.setCurrentIndex(1)
        self.window.theme_combo.setCurrentIndex(1)
        second = MainWindow()
        try:
            self.assertEqual((second.language, second.theme), ("en", "dark"))
        finally:
            second.close()

    # ------------------------------------------------------------------ views
    def test_workspace_controls_views_and_tool_search(self):
        window = self.window
        self.assertTrue(all(not group.isExpanded() for group in window.group_items.values()))
        window.tool_search.setText("gamma")
        self.assertTrue(window.group_items["Intensity"].isExpanded())
        self.assertFalse(window.operation_items["gamma"].isHidden())
        self.assertTrue(window.operation_items["negative"].isHidden())
        window.tool_search.setText("watershed")
        self.assertFalse(window.operation_items["watershed"].isHidden())
        window.tool_search.clear()
        self.open_array(np.zeros((10, 10, 3), np.uint8))
        window.set_view_mode("split")
        self.assertTrue(window.split_card.isVisibleTo(window))
        self.assertFalse(window.panel_cards["Original"].isVisibleTo(window))
        self.assertIsNotNone(window.split_view.original)
        window.set_view_mode("result")
        self.assertTrue(window.panel_cards["Result"].isVisibleTo(window))
        self.assertFalse(window.panel_cards["Original"].isVisibleTo(window))
        window.toggle_focus("Result")
        self.assertEqual(window.view_mode, "compare")
        window.toggle_histogram()
        self.assertFalse(window.hist_body.isVisibleTo(window))
        window.toggle_histogram()
        window.hist_mode.setCurrentIndex(1)
        self.assertEqual(set(window.histogram_view.series), {"R", "G", "B"})

    def test_pan_is_synchronized_between_panels(self):
        window = self.window
        window.resize(1200, 800)
        window.show()
        self.open_array(np.zeros((2000, 3000), np.uint8))
        self.app.processEvents()
        window.views["Original"].set_absolute_zoom(1.0)
        window.views["Result"].set_absolute_zoom(1.0)
        window.views["Original"].center_on_fraction(0.8, 0.7)
        window._sync_pan("Original", 0.8, 0.7)
        fx, fy = window.views["Result"].center_fraction()
        self.assertAlmostEqual(fx, 0.8, delta=0.02)
        self.assertAlmostEqual(fy, 0.7, delta=0.02)

    def test_pyramid_keeps_thin_lines_when_zoomed_out(self):
        image = np.zeros((2000, 2000), np.uint8)
        image[:, 1000] = 255                                 # one-pixel line
        item = PyramidItem()
        item.set_image(image)
        item.update_for(0.1)
        self.assertGreater(item.level, 0)
        level_image = item.pixmap().toImage()
        self.assertGreater(level_image.width(), 0)
        self.assertEqual(item.sceneBoundingRect().width(), 2000)

    # ------------------------------------------------------------------ files
    def test_save_asks_about_unapplied_preview_and_marks_saved(self):
        window = self.window
        original = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.open_array(original)
        self.preview("negative")
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "önizleme")

            def choose_apply(box):
                box.buttons()[0].click()                    # "Apply and save"
                return 0

            with patch("app.QFileDialog.getSaveFileName", return_value=(path, "PNG (*.png)")), \
                    patch.object(QMessageBox, "exec", choose_apply):
                window.save_result()
            self.assertTrue(wait_until(self.app, lambda: not window._exporting))
            self.assertTrue(np.array_equal(load_image(path + ".png"), 255 - original))
            self.assertEqual(window.document.cursor, 1)
            self.assertFalse(window.document.is_modified)
            self.assertNotIn("•", window.windowTitle())

    def test_unsaved_changes_prompt_can_cancel_close(self):
        self.prompt.stop()
        try:
            window = self.window
            self.open_array(np.zeros((4, 4), np.uint8))
            window.document.commit("negative", {}, np.full((4, 4), 255, np.uint8))
            with patch.object(QMessageBox, "exec", lambda box: 0):   # dialog closed = Cancel
                window.close_image()
            self.assertIsNotNone(window.document.original)
        finally:
            self.prompt.start()

    def test_close_image_discards_workspace_without_deleting_file(self):
        window = self.window
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "deneme_görseli.png"
            original = np.arange(64, dtype=np.uint8).reshape(8, 8)
            save_image(str(file), original)
            window.open_path(str(file))
            self.assertIn("deneme_görseli.png", window.windowTitle())
            self.preview("negative")
            window.apply_current()
            old_serial = window.preview_serial
            window.set_view_mode("result")
            window.header_buttons["Close image"].click()
            self.assertIsNone(window.document.original)
            self.assertIsNone(window.preview)
            self.assertEqual(window.history_list.count(), 0)
            self.assertEqual(window.view_mode, "compare")
            self.assertIsNone(window.current_key)
            self.assertFalse(window.header_buttons["Save result"].isEnabled())
            self.assertFalse(window.apply_button.isEnabled())
            for view in window.views.values():
                self.assertIsNone(view.image)
            window.preview_done(("preview", old_serial, "negative", {}), (OperationResult(255 - original), None), "")
            self.assertIsNone(window.preview)
            self.assertTrue(np.array_equal(load_image(str(file)), original))

    def test_window_starts_inside_available_screen(self):
        available = self.window.screen().availableGeometry()
        self.assertLessEqual(self.window.frameGeometry().width(), available.width())
        self.assertLessEqual(self.window.frameGeometry().height(), available.height())

    def test_no_course_branding_in_product_ui(self):
        self.assertNotIn("COMP 4360", self.window.windowTitle())
        self.assertNotIn("COMP 4360", self.window.eyebrow.text())
        self.assertFalse(hasattr(app_module, "ROADMAP"))


if __name__ == "__main__":
    unittest.main()
