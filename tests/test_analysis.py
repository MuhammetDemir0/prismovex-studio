import json
import math
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import AnalysisSettings, Calibration, draw_overlay, measure, to_csv
from document import ImageDocument, RecipeStep, recipe_from_json, recipe_to_json, region_from_roi, roi_from_region, run_recipe
from engine import apply_operation, composite_roi, run_operation


def touching_pair(gap=105):
    mask = np.zeros((200, 320), np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, -1)
    cv2.circle(mask, (100 + gap, 100), 60, 255, -1)
    return mask


class MeasurementTests(unittest.TestCase):
    def test_disc_and_square_metrics_in_calibrated_units(self):
        image = np.zeros((300, 400), np.uint8)
        cv2.circle(image, (100, 150), 40, 255, -1)
        cv2.rectangle(image, (250, 100), (349, 199), 255, -1)
        result = measure(image, AnalysisSettings(min_area=10), Calibration(0.5, "mm"))
        disc, square = result.objects
        self.assertEqual((disc.id, square.id), (1, 2))                     # reading order
        self.assertAlmostEqual(disc.area, math.pi * 40 ** 2 * 0.25, delta=disc.area * 0.02)
        self.assertGreater(disc.circularity, 0.97)
        self.assertAlmostEqual(disc.equivalent_diameter, 40.0, delta=0.5)   # 80 px × 0.5 mm
        self.assertAlmostEqual(disc.aspect_ratio, 1.0, delta=0.05)
        self.assertEqual(square.area_px, 100 * 100)
        self.assertAlmostEqual(square.perimeter, 200.0, delta=3)            # 400 px × 0.5 mm
        self.assertAlmostEqual(square.circularity, math.pi / 4, delta=0.03)
        self.assertAlmostEqual(square.centroid_x, 299.5, delta=0.01)
        summary = result.summary()
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["area_fraction"], (disc.area + square.area) / (300 * 400 * 0.25) * 100, delta=0.01)

    def test_filters_dark_objects_and_border_exclusion(self):
        image = np.full((100, 100), 255, np.uint8)
        cv2.circle(image, (50, 50), 10, 0, -1)                              # dark object
        cv2.circle(image, (20, 20), 2, 0, -1)                               # tiny speck
        image[0:10, 80:100] = 0                                             # touches the border
        settings = AnalysisSettings(dark_objects=True, min_area=50)
        self.assertEqual(len(measure(image, settings).objects), 1)
        keep_border = AnalysisSettings(dark_objects=True, min_area=50, exclude_border=False)
        self.assertEqual(len(measure(image, keep_border).objects), 2)
        capped = AnalysisSettings(dark_objects=True, min_area=50, max_area=250, exclude_border=False)
        self.assertEqual([item.area_px for item in measure(image, capped).objects], [200])

    def test_watershed_split_separates_touching_objects(self):
        image = touching_pair()
        self.assertEqual(len(measure(image, AnalysisSettings(source="Otsu")).objects), 1)
        self.assertEqual(len(measure(image, AnalysisSettings(source="Watershed split")).objects), 2)

    def test_binary_source_and_roi(self):
        image = np.zeros((100, 200), np.uint8)
        image[20:40, 20:40] = 255
        image[20:40, 140:160] = 255
        result = measure(image, AnalysisSettings(source="Binary result"), roi=(100, 0, 100, 100))
        self.assertEqual(len(result.objects), 1)
        self.assertEqual(result.objects[0].x, 140)                          # image coordinates
        self.assertEqual(result.analyzed_area_px, 100 * 100)
        self.assertEqual(result.notes, ())
        gray = np.tile(np.arange(200, dtype=np.uint8), (100, 1))
        self.assertIn("not binary", measure(gray, AnalysisSettings(source="Binary result")).notes[0]["message"])

    def test_mean_intensity_comes_from_the_intensity_image(self):
        mask = np.zeros((50, 50), np.uint8)
        mask[10:30, 10:30] = 255
        original = np.full((50, 50), 77, np.uint8)
        self.assertEqual(measure(mask, intensity=original).objects[0].mean_intensity, 77.0)

    def test_csv_overlay_and_settings_roundtrip(self):
        image = np.zeros((60, 60), np.uint8)
        cv2.circle(image, (30, 30), 10, 255, -1)
        result = measure(image, calibration=Calibration(2.0, "µm"))
        lines = to_csv(result, {"file": "a.png"}).splitlines()
        self.assertTrue(lines[0].startswith("file,id,area_µm2,area_px"))
        self.assertTrue(lines[1].startswith("a.png,1,"))
        self.assertEqual(draw_overlay(image, result).shape, (60, 60, 3))
        settings = AnalysisSettings(source="Watershed split", min_area=5)
        self.assertEqual(AnalysisSettings.from_dict(json.loads(json.dumps(settings.to_dict()))), settings)
        calibration = Calibration.from_line(200, 10, "mm")
        self.assertAlmostEqual(calibration.units_per_pixel, 0.05)
        self.assertEqual(Calibration.from_dict(calibration.to_dict()), calibration)
        for bad in (lambda: Calibration(0, "mm"), lambda: Calibration(1, "furlong"),
                    lambda: AnalysisSettings(source="Magic"), lambda: AnalysisSettings(min_area=10, max_area=5)):
            with self.assertRaises(ValueError):
                bad()

    def test_measures_tens_of_thousands_of_objects_quickly(self):
        noise = np.random.default_rng(0).integers(0, 256, (2160, 3840), dtype=np.uint8)
        start = time.perf_counter()
        result = measure(noise, AnalysisSettings(min_area=1, exclude_border=False))
        self.assertLess(time.perf_counter() - start, 8.0)
        self.assertGreater(len(result.objects), 10000)


class RegionOfInterestTests(unittest.TestCase):
    def test_roi_changes_only_the_region(self):
        image = np.full((40, 60), 50, np.uint8)
        out = apply_operation(image, "negative", roi=(10, 5, 20, 10))
        self.assertTrue(np.all(out[5:15, 10:30] == 205))
        out[5:15, 10:30] = 50
        self.assertTrue(np.all(out == 50))

    def test_roi_promotes_pixel_format_and_ignores_size_changes(self):
        color = np.zeros((20, 20, 3), np.uint8)
        color[:, :, 2] = 200
        out = apply_operation(color, "gray", roi=(0, 0, 10, 20))
        self.assertEqual(out.shape, (20, 20, 3))
        self.assertTrue(np.all(out[:, 10:] == color[:, 10:]))               # untouched color
        self.assertTrue(np.all(out[:, :10, 0] == out[:, :10, 2]))           # gray inside
        resized = run_operation(color, "scale", {"sx": 2, "sy": 2}, roi=(0, 0, 10, 10))
        self.assertEqual(resized.image.shape[:2], (40, 40))
        self.assertIn("ignored", resized.info["message"])
        self.assertEqual(composite_roi(np.zeros((4, 4), np.uint8), np.zeros((4, 4, 4), np.uint8), (0, 0, 2, 2)).shape, (4, 4, 4))
        self.assertTrue(np.array_equal(apply_operation(color, "negative", roi=(50, 50, 10, 10)), 255 - color))

    def test_region_fractions_survive_recipes_and_other_resolutions(self):
        region = region_from_roi((10, 20, 30, 40), (100, 200))
        self.assertEqual(region, (0.05, 0.2, 0.15, 0.4))
        self.assertEqual(roi_from_region(region, (200, 400)), (20, 40, 60, 80))
        steps = [RecipeStep("negative", {}, region), RecipeStep("gamma", {"gamma": 0.5})]
        parsed = recipe_from_json(recipe_to_json(steps))
        self.assertEqual(parsed[0].region, region)
        self.assertIsNone(parsed[1].region)
        image = np.full((100, 200), 10, np.uint8)
        out = run_recipe(image, parsed[:1])[-1][1]
        self.assertEqual(int(np.count_nonzero(out == 245)), 30 * 40)
        legacy = '{"format": "prismovex.recipe", "version": 1, "steps": [{"operation": "negative", "parameters": {}}]}'
        self.assertIsNone(recipe_from_json(legacy)[0].region)
        for bad in ([0.5, 0.5, 0.6, 0.1], [0, 0, 0, 0.5], "x", [0, 0, 1]):
            text = json.dumps({"format": "prismovex.recipe", "version": 2,
                               "steps": [{"operation": "negative", "parameters": {}, "roi": bad}]})
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                recipe_from_json(text)

    def test_document_keeps_region_in_history_and_recipe(self):
        document = ImageDocument()
        document.open(np.zeros((10, 10), np.uint8))
        document.commit("negative", {}, np.full((10, 10), 255, np.uint8), region=(0.0, 0.0, 0.5, 0.5))
        self.assertEqual(document.recipe()[0].region, (0.0, 0.0, 0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
