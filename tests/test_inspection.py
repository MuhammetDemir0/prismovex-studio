import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_samples
from analysis import Calibration
from inspection import InspectionSettings, align, draw_overlay, heatmap, inspect


def overlaps(box, defect, margin=12):
    x0, y0, x1, y1 = box
    return not (defect.x > x1 + margin or defect.x + defect.width < x0 - margin
                or defect.y > y1 + margin or defect.y + defect.height < y0 - margin)


class InspectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = make_samples.part()
        cls.shifted = make_samples.part(displaced=True)
        cls.defective = make_samples.part(defective=True, displaced=True)

    def test_alignment_recovers_shift_and_rotation(self):
        aligned, matrix, score, ok = align(self.golden, self.shifted)
        self.assertTrue(ok)
        self.assertGreater(score, 0.99)
        center = matrix @ np.array([450.0, 320.0, 1.0])
        self.assertAlmostEqual(center[0], 450 + make_samples.PART_SHIFT[0], delta=1.0)
        self.assertAlmostEqual(center[1], 320 + make_samples.PART_SHIFT[1], delta=1.0)
        self.assertEqual(aligned.shape, self.golden.shape)

    def test_good_part_passes_despite_displacement(self):
        result = inspect(self.golden, self.shifted)
        self.assertTrue(result.passed, result.reasons)
        self.assertEqual(result.defects, ())

    def test_defective_part_fails_and_every_defect_is_located(self):
        result = inspect(self.golden, self.defective, calibration=Calibration(0.1, "mm"))
        self.assertFalse(result.passed)
        self.assertEqual(len(result.defects), len(make_samples.PART_DEFECTS))
        for box in make_samples.PART_DEFECTS:
            self.assertTrue(any(overlaps(box, defect) for defect in result.defects), box)
        largest = result.defects[0]
        self.assertAlmostEqual(largest.area, largest.area_px * 0.01)
        self.assertIn("defects found", result.reasons[0]["message"])
        # The polygon in test coordinates is displaced like the part itself.
        self.assertAlmostEqual(largest.polygon[0][0] - largest.x, make_samples.PART_SHIFT[0], delta=12)

    def test_rules_tolerance_and_roi(self):
        lenient = InspectionSettings(max_defects=3, max_defect_area=5000)
        self.assertTrue(inspect(self.golden, self.defective, lenient).passed)
        strict_size = InspectionSettings(max_defects=3, max_defect_area=500)
        result = inspect(self.golden, self.defective, strict_size)
        self.assertFalse(result.passed)
        self.assertIn("Largest defect", result.reasons[-1]["message"])
        only_left = inspect(self.golden, self.defective, roi=(150, 110, 250, 420))
        self.assertTrue(only_left.passed)                                   # all defects are on the right
        blind = inspect(self.golden, self.defective, InspectionSettings(tolerance=254))
        self.assertTrue(blind.passed)

    def test_unaligned_comparison_never_passes_silently(self):
        noise = np.random.default_rng(1).integers(0, 256, (120, 160), dtype=np.uint8)
        flat = np.zeros((120, 160), np.uint8)
        result = inspect(flat, noise)
        self.assertFalse(result.passed)

    def test_visual_outputs_and_settings(self):
        result = inspect(self.golden, self.defective)
        self.assertEqual(heatmap(result).shape, self.golden.shape + (3,))
        self.assertEqual(draw_overlay(self.defective, result).shape, self.defective.shape + (3,))
        settings = InspectionSettings(tolerance=30, max_defects=2)
        self.assertEqual(InspectionSettings.from_dict(settings.to_dict()), settings)
        for bad in ({"tolerance": 0}, {"blur": 4}, {"min_defect_area": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                InspectionSettings(**bad)


if __name__ == "__main__":
    unittest.main()
