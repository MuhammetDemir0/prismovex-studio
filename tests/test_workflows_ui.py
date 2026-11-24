import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QInputDialog

import make_samples
from app import MainWindow


def wait_until(application, condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        application.processEvents()
        time.sleep(0.01)
    return condition()


class WorkflowUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.prompt = patch.object(MainWindow, "_confirm_discard", return_value=True)
        self.prompt.start()

    def tearDown(self):
        for pool in (self.window.pool, self.window.analysis_pool):
            pool.waitForDone(10000)
        self.window.close()
        self.prompt.stop()

    def open_array(self, image):
        self.window.document.open(image)
        self.window._reset_workflows()
        self.window.refresh()

    def test_welcome_screen_until_an_image_is_open(self):
        window = self.window
        self.assertIs(window.stage.currentWidget(), window.welcome)
        self.assertGreaterEqual(len(window.welcome.cards), 4)
        self.open_array(np.zeros((10, 10), np.uint8))
        self.assertIs(window.stage.currentWidget(), window.panel_splitter)

    def test_measure_tab_fills_table_overlay_and_highlight(self):
        window = self.window
        image = np.zeros((120, 200), np.uint8)
        for x in (40, 100, 160):
            cv2.circle(image, (x, 60), 15, 255, -1)
        self.open_array(image)
        window.measure_panel.set_calibration(make_samples_calibration())
        window.run_measure()
        self.assertTrue(wait_until(self.app, lambda: window.measurement is not None))
        self.assertEqual(window.measure_panel.table.rowCount(), 3)
        self.assertIn("µm", window.measure_panel.table.horizontalHeaderItem(1).text())
        self.assertIn("measure", window.views["Result"].overlays)
        window.measure_panel.table.selectRow(1)
        self.assertIn("highlight", window.views["Result"].overlays)
        # A new result invalidates the measurement and its overlay.
        window.document.commit("negative", {}, 255 - image)
        window.refresh()
        self.assertIsNone(window.measurement)
        self.assertNotIn("measure", window.views["Result"].overlays)

    def test_roi_limits_preview_and_is_saved_in_history(self):
        window = self.window
        image = np.full((40, 60), 50, np.uint8)
        self.open_array(image)
        window.roi_button.setChecked(True)
        window.toggle_roi_mode(True)
        self.assertEqual(window.views["Result"].tool_mode, "roi")
        window.on_roi_drawn("Result", 10, 5, 20, 10)
        self.assertEqual(window.roi, (10, 5, 20, 10))
        self.assertEqual(window.views["Result"].tool_mode, "pan")
        self.assertIn("roi", window.views["Original"].overlays)
        window.select_operation("negative")
        window.preview_timer.stop()
        window.run_preview()
        self.assertTrue(wait_until(self.app, lambda: window.preview_fresh))
        self.assertEqual(int(np.count_nonzero(window.preview == 205)), 200)
        window.apply_current()
        self.assertEqual(window.document.recipe()[0].region, (10 / 60, 5 / 40, 20 / 60, 10 / 40))
        window.clear_roi()
        self.assertIsNone(window.roi)

    def test_inspection_verdict_overlay_and_difference_map(self):
        window = self.window
        self.open_array(make_samples.part(defective=True, displaced=True))
        window.set_reference(make_samples.part(), "golden.png")
        window.run_inspection()
        self.assertTrue(wait_until(self.app, lambda: window.inspection is not None))
        self.assertEqual(window.inspect_panel.verdict.text(), "FAIL")
        self.assertEqual(window.inspect_panel.table.rowCount(), 3)
        self.assertIn("defects", window.views["Result"].overlays)
        window.inspect_panel.difference.setChecked(True)
        self.assertIsNotNone(window.display_override)
        self.assertIs(window.views["Result"].image, window.display_override)
        window.inspect_panel.difference.setChecked(False)
        self.assertIs(window.views["Result"].image, window.shown)

    def test_four_clicks_set_perspective_corners(self):
        window = self.window
        self.open_array(np.zeros((100, 200, 3), np.uint8))
        window.select_operation("perspective")
        for fx, fy in ((0.1, 0.1), (0.9, 0.12), (0.88, 0.9), (0.12, 0.88)):
            window.pick_point("Original", fx, fy)
        values = window.parameters()
        self.assertEqual((values["x1"], values["y1"], values["x3"], values["y4"]), (10.0, 10.0, 88.0, 88.0))
        window.preview_timer.stop()
        window.run_preview()
        self.assertTrue(wait_until(self.app, lambda: window.preview_fresh))
        self.assertIn("points", window.views["Original"].overlays)

    def test_scale_line_sets_calibration(self):
        window = self.window
        self.open_array(np.zeros((100, 300), np.uint8))
        window.start_scale_line()
        self.assertEqual(window.views["Result"].tool_mode, "line")
        with patch.object(QInputDialog, "getItem", return_value=("mm", True)), \
                patch.object(QInputDialog, "getDouble", return_value=(10.0, True)):
            window.on_line_drawn("Result", 50, 50, 250, 50)
        calibration = window.measure_panel.calibration()
        self.assertEqual(calibration.unit, "mm")
        self.assertAlmostEqual(calibration.units_per_pixel, 0.05)
        self.assertEqual(window.views["Result"].tool_mode, "pan")

    def test_solution_card_opens_sample_and_measures(self):
        window = self.window
        window.welcome.cards["count_cells"].click()
        self.assertTrue(wait_until(self.app, lambda: window.measurement is not None, 20))
        self.assertIs(window.bottom_tabs.currentWidget(), window.measure_panel)
        self.assertEqual(window.document.recipe()[0].key, "median")
        self.assertGreater(len(window.measurement.objects), 30)
        self.assertEqual(window.measure_panel.calibration().unit, "µm")

    def test_quality_tab_reports_metrics(self):
        window = self.window
        image = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
        self.open_array(image)
        window.bottom_tabs.setCurrentWidget(window.quality_panel)
        self.assertTrue(wait_until(self.app, lambda: window.quality_panel.values["SSIM"].text() == "1.0000"))
        self.assertEqual(window.quality_panel.values["PSNR"].text(), "∞ dB")


def make_samples_calibration():
    from analysis import Calibration
    return Calibration(make_samples.CELL_UNITS_PER_PIXEL, "µm")


if __name__ == "__main__":
    unittest.main()
