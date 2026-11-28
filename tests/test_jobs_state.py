import os
import sys
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PySide6.QtWidgets import QApplication

from jobs import JobRunner
from state import AppState


def wait_until(application, condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        application.processEvents()
        time.sleep(0.01)
    return condition()


class JobRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_newest_request_wins_and_waiting_requests_are_replaced(self):
        runner = JobRunner()
        release = threading.Event()
        ran, delivered = [], []

        def job(value):
            def run():
                ran.append(value)
                if value == 1:
                    release.wait(5)
                return value
            return run

        for value in (1, 2, 3):
            runner.submit("lane", job(value), lambda result, error: delivered.append((result, error)))
        self.assertTrue(runner.busy("lane"))
        release.set()
        self.assertTrue(wait_until(self.app, lambda: not runner.busy("lane")))
        self.assertEqual(ran, [1, 3])                 # 2 was replaced while 1 ran
        self.assertEqual(delivered, [(3, "")])        # only the newest result is delivered

    def test_errors_and_cancel(self):
        runner = JobRunner()
        delivered = []

        def fail():
            raise ValueError("The scale must be a positive number.")

        runner.submit("a", fail, lambda result, error: delivered.append(error))
        self.assertTrue(wait_until(self.app, lambda: delivered))
        self.assertEqual(delivered, ["The scale must be a positive number."])
        runner.submit("b", lambda: 1, lambda result, error: delivered.append(result))
        runner.cancel("b")
        runner.wait()
        self.assertTrue(wait_until(self.app, lambda: not runner.busy("b")))
        self.assertEqual(len(delivered), 1)           # a cancelled result is never delivered


class AppStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_signals_and_region_follow_the_image(self):
        state = AppState()
        events = []
        state.image_changed.connect(lambda: events.append("image"))
        state.roi_changed.connect(lambda: events.append("roi"))
        image = np.zeros((40, 60), np.uint8)
        state.open_image(image)
        state.set_roi((10, 5, 20, 10))
        self.assertEqual(state.roi_for(image.shape), (10, 5, 20, 10))
        self.assertEqual(state.region_for(image.shape), (10 / 60, 5 / 40, 20 / 60, 10 / 40))
        state.commit("negative", {}, 255 - image)                    # same size keeps the region
        self.assertIsNotNone(state.roi)
        state.commit("scale", {"factor": 2.0}, np.zeros((80, 120), np.uint8))
        self.assertIsNone(state.roi)                                  # a new size clears it
        self.assertEqual(events, ["image", "roi", "image", "roi", "image"])
        self.assertTrue(state.undo())
        self.assertEqual(state.current.shape, (40, 60))
        state.close()
        self.assertFalse(state.has_image)

    def test_status_carries_template_and_values(self):
        state = AppState()
        received = []
        state.status.connect(lambda template, info, values: received.append((template, values)))
        state.notify("Measured {count} objects.", count=3)
        self.assertEqual(received, [("Measured {count} objects.", {"count": 3})])
        state.set_preferences(language="tr")
        self.assertEqual(state.t("Undo"), "Geri al")


if __name__ == "__main__":
    unittest.main()
