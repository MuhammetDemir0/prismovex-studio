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
        settings = AnalysisSettings(tone="Dark objects", min_area=50)
        self.assertEqual(len(measure(image, settings).objects), 1)
        keep_border = AnalysisSettings(tone="Dark objects", min_area=50, exclude_border=False)
        self.assertEqual(len(measure(image, keep_border).objects), 2)
        capped = AnalysisSettings(tone="Dark objects", min_area=50, max_area=250, exclude_border=False)
        self.assertEqual([item.area_px for item in measure(image, capped).objects], [200])

    def test_watershed_split_separates_touching_objects(self):
        image = touching_pair()
        merged = measure(image, AnalysisSettings(source="Otsu"))
        self.assertEqual(len(merged.objects), 1)
        self.assertIn("touching pairs", " ".join(note["message"] for note in merged.notes))   # the user is told why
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

    def test_auto_tone_finds_dark_and_light_objects(self):
        light = np.zeros((120, 200), np.uint8)
        for x in (40, 100, 160):
            cv2.circle(light, (x, 60), 15, 255, -1)
        for image in (light, 255 - light):                                  # discs on black, then on white
            self.assertEqual(len(measure(image, AnalysisSettings(min_area=50)).objects), 3)
        self.assertEqual(AnalysisSettings.from_dict({"dark_objects": True}).tone, "Dark objects")   # old recipes

    def test_uneven_lighting_removes_a_shadow_gradient(self):
        yy, xx = np.mgrid[:300, :400]
        image = (40 + xx * 0.45).astype(np.float32)                         # light from the right
        for x, y in ((60, 80), (200, 150), (340, 220), (120, 240)):
            cv2.circle(image, (x, y), 18, float(image[y, x] + 60), -1)
        image = np.clip(image, 0, 255).astype(np.uint8)
        automatic = measure(image, AnalysisSettings(min_area=200))           # Otsu notices the gradient by itself
        forced = measure(image, AnalysisSettings(source="Uneven lighting", min_area=200, tone="Light objects"))
        self.assertEqual(len(automatic.objects), 4)
        self.assertIn("Uneven lighting was corrected", " ".join(note["message"] for note in automatic.notes))
        self.assertEqual(len(forced.objects), 4)
        _, global_mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        self.assertNotEqual(cv2.connectedComponents(global_mask)[0] - 1, 4)  # a plain global threshold fails here

    def test_watershed_skips_objects_cut_by_the_edge_and_ignores_noise(self):
        image = touching_pair()
        cv2.circle(image, (5, 190), 25, 255, -1)                            # cut by the frame
        rng = np.random.default_rng(0)
        noisy = image.copy()
        noisy[rng.random(image.shape) < 0.04] = 0                           # pepper inside the discs
        noisy[rng.random(image.shape) < 0.04] = 255                         # salt on the background
        for picture in (image, noisy):
            result = measure(picture, AnalysisSettings(source="Watershed split", min_area=100))
            self.assertEqual(len(result.objects), 2)
            self.assertIn("cut by the image edge", " ".join(note["message"] for note in result.notes))

    def test_rice_grains_under_uneven_light_and_touching(self):
        """Elongated grains (like rice.png) on a background that darkens downwards.

        A global threshold misses the dark half; the automatic lighting correction
        finds every grain, and the watershed separates grains that touch side by
        side without cutting single grains along their length.
        """
        yy, xx = np.mgrid[:470, :600]
        image = (170 - yy * 0.27).astype(np.float32)                       # 170 at the top, ~42 at the bottom
        grains = [(x, y) for y in range(50, 380, 80) for x in range(60, 560, 90)]
        mask = np.zeros((470, 600), np.uint8)
        for x, y in grains:
            cv2.ellipse(mask, (x, y), (30, 8), 25, 0, 360, 255, -1)
        cv2.ellipse(mask, (290, 425), (30, 8), 0, 0, 360, 255, -1)           # a pair touching tip to side (a "T")
        cv2.ellipse(mask, (327, 425), (30, 8), 90, 0, 360, 255, -1)
        image[mask > 0] += 55
        rng = np.random.default_rng(1)
        image = np.clip(image + rng.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
        otsu = measure(image, AnalysisSettings(min_area=100))
        self.assertIn("Uneven lighting was corrected", " ".join(note["message"] for note in otsu.notes))
        self.assertEqual(len(otsu.objects), len(grains) + 1)                # the touching pair is one blob
        split = measure(image, AnalysisSettings(source="Watershed split", min_area=100))
        self.assertEqual(len(split.objects), len(grains) + 2)              # pair separated, no grain cut in two

    def test_low_contrast_is_flagged_and_a_full_mask_does_not_break_the_split(self):
        rng = np.random.default_rng(2)
        faint = np.clip(128 + rng.normal(0, 12, (120, 160)), 0, 255).astype(np.uint8)
        notes = " ".join(note["message"] for note in measure(faint).notes)
        self.assertIn("close in brightness", notes)
        full = np.full((60, 60), 255, np.uint8)
        full[0, 0] = 254                                                    # Otsu: almost everything is object
        measure(full, AnalysisSettings(source="Watershed split", exclude_border=False))

    def test_colored_objects_are_found_when_brightness_cannot_tell_them(self):
        image = np.zeros((300, 480, 3), np.uint8)
        image[:] = (40, 90, 140)                                            # brown ground (BGR)
        colors = [(40, 40, 200), (200, 60, 40), (190, 60, 200), (60, 180, 60)]   # red, blue, magenta, green
        for index, color in enumerate(colors):
            cv2.circle(image, (70 + index * 110, 150), 32, color, -1)
        brightness = measure(image, AnalysisSettings(min_area=200))
        self.assertLess(len(brightness.objects), 4)
        self.assertIn("Colored objects", " ".join(note["message"] for note in brightness.notes))
        colored = measure(image, AnalysisSettings(source="Colored objects", min_area=200))
        self.assertEqual(len(colored.objects), 4)
        gray = measure(np.zeros((50, 50), np.uint8), AnalysisSettings(source="Colored objects"))
        self.assertIn("almost no color", gray.notes[0]["message"])

    def test_empty_result_explains_what_to_try(self):
        result = measure(np.full((50, 50), 128, np.uint8))
        self.assertEqual(result.objects, ())
        self.assertIn("No objects found", result.notes[-1]["message"])
        disc = np.zeros((60, 60), np.uint8)
        cv2.circle(disc, (30, 30), 10, 255, -1)
        self.assertIn("area limits", measure(disc, AnalysisSettings(min_area=5000)).notes[-1]["message"])

    def test_ruler_line_length_angle_and_csv(self):
        from analysis import RulerLine, angle_between, ruler_csv
        line = RulerLine(10, 10, 40, 50)
        self.assertAlmostEqual(line.length_px, 50.0)
        self.assertAlmostEqual(RulerLine(0, 0, 10, 0).angle, 0.0)
        self.assertAlmostEqual(RulerLine(0, 10, 0, 0).angle, 90.0)               # straight up
        self.assertAlmostEqual(RulerLine(0, 0, 10, 10).angle, 135.0)             # image y points down
        self.assertAlmostEqual(angle_between(RulerLine(0, 0, 10, 0), RulerLine(0, 0, 10, 10)), 45.0)
        self.assertAlmostEqual(angle_between(RulerLine(0, 0, 10, 0), RulerLine(10, 0, 0, 0)), 0.0)
        self.assertAlmostEqual(line.scaled(2, 2).length_px, 100.0)
        rows = ruler_csv([line], Calibration(0.5, "mm"), {"file": "x.png"}).splitlines()
        self.assertEqual(rows[0], "file,id,x1,y1,x2,y2,length_px,length_mm,angle_deg")
        self.assertTrue(rows[1].startswith("x.png,1,10,10,40,50,50,25,"))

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
