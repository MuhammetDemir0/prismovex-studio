import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engine import (BY_KEY, apply_operation, channel_histograms, histogram, load_image, resolve_parameters,
                    run_operation, save_image, transfer_curve, validate_image)


def disk_pair(gap: int = 105) -> np.ndarray:
    mask = np.zeros((200, 320), np.uint8)
    cv2.circle(mask, (100, 100), 60, 255, -1)
    cv2.circle(mask, (100 + gap, 100), 60, 255, -1)
    return mask


class EngineTests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[:13, :17]
        self.gray = ((xx * 9 + yy * 13) % 256).astype(np.uint8)
        self.color = np.dstack((self.gray, 255 - self.gray, self.gray // 2))
        self.rgba = np.dstack((self.color, np.full_like(self.gray, 177)))

    # ------------------------------------------------------------- contracts
    def test_every_operation_on_gray_color_and_alpha(self):
        for key in BY_KEY:
            for image in (self.gray, self.color, self.rgba):
                with self.subTest(key=key, channels=image.ndim if image.ndim == 2 else image.shape[2]):
                    before = image.copy()
                    result = apply_operation(image, key, original=self.color)
                    self.assertEqual(result.dtype, np.uint8)
                    self.assertGreater(result.size, 0)
                    self.assertTrue(np.array_equal(image, before), "Operation modified its input")

    def test_every_operation_survives_degenerate_images_and_extreme_settings(self):
        """Users open anything: 1-pixel, one-row, uniform and fully transparent images.

        Each tool must either work or refuse with a readable message, and never hang
        (a skeleton of an all-white mask used to loop forever).
        """
        images = {
            "1x1": np.full((1, 1), 128, np.uint8),
            "white": np.full((40, 60, 3), 255, np.uint8),
            "one row": np.tile(np.arange(0, 250, 5, dtype=np.uint8), (1, 6))[:, :300].reshape(1, -1),
            "one column": np.arange(256, dtype=np.uint8).reshape(-1, 1)[:200].repeat(2, axis=1),
            "transparent": np.zeros((30, 30, 4), np.uint8),
        }
        for key, op in BY_KEY.items():
            base = resolve_parameters(key)
            variants = [base]
            for parameter in op.parameters:
                if parameter.kind in ("int", "float"):
                    variants += [{**base, parameter.name: parameter.minimum}, {**base, parameter.name: parameter.maximum}]
                elif parameter.kind == "choice":
                    variants += [{**base, parameter.name: value} for value in parameter.choices]
                else:
                    variants.append({**base, parameter.name: not parameter.default})
            for name, image in images.items():
                for values in variants:
                    with self.subTest(key=key, image=name, values=values):
                        started = time.perf_counter()
                        try:
                            result = run_operation(image, key, values, original=image)
                            self.assertEqual(result.image.dtype, np.uint8)
                        except ValueError:
                            pass                              # a readable refusal is fine
                        self.assertLess(time.perf_counter() - started, 3.0)

    def test_parameter_validation(self):
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "gaussian", {"kernel": 4})
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "adaptive", {"block": 4})
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "gamma", {"gamma": 9})
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "gamma", {"gamma": float("nan")})
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "gamma", {"unknown": 1})
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "threshold", {"method": "Magic"})
        with self.assertRaises(ValueError):
            apply_operation(self.gray, "translate", {"dx": 1.5})
        self.assertEqual(resolve_parameters("box", {"kernel": 7.0})["kernel"], 7)

    # ------------------------------------------------------------- chapter 2
    def test_exact_flips_and_quarter_turns(self):
        self.assertTrue(np.array_equal(apply_operation(self.gray, "flip_h"), self.gray[:, ::-1]))
        self.assertTrue(np.array_equal(apply_operation(self.gray, "flip_v"), self.gray[::-1]))
        self.assertTrue(np.array_equal(apply_operation(self.gray, "rot_90_cw"), np.rot90(self.gray, -1)))
        self.assertTrue(np.array_equal(apply_operation(self.gray, "rot_90_ccw"), np.rot90(self.gray, 1)))

    def test_affine_geometry(self):
        self.assertEqual(apply_operation(self.gray, "scale", {"sx": 2, "sy": 1}).shape, (13, 34))
        nearest = apply_operation(self.gray, "scale", {"sx": 2, "sy": 2, "interpolation": "Nearest"})
        self.assertTrue(set(np.unique(nearest)) <= set(np.unique(self.gray)))
        self.assertGreater(apply_operation(self.gray, "rotate", {"angle": 45, "expand": True}).size, self.gray.size)
        self.assertEqual(apply_operation(self.gray, "translate", {"dx": -3, "dy": 5, "expand": True}).shape, (18, 20))
        shifted = apply_operation(self.gray, "translate", {"dx": 2, "dy": 1})
        self.assertTrue(np.array_equal(shifted[1:, 2:], self.gray[:-1, :-2]))
        self.assertGreater(apply_operation(self.gray, "shear", {"sx": 0.4, "sy": 0.2, "expand": True}).size, self.gray.size)
        # A centered shear keeps the center pixel in place.
        image = np.zeros((41, 41), np.uint8)
        image[20, 20] = 255
        sheared = apply_operation(image, "shear", {"sx": 0.5, "expand": False, "pivot": "Center", "interpolation": "Nearest"})
        self.assertEqual(int(sheared[20, 20]), 255)

    def test_arithmetic_and_logic(self):
        image = np.full((4, 4), 100, np.uint8)
        original = np.full((4, 4), 200, np.uint8)
        add = apply_operation(image, "arithmetic", {"operation": "Add"}, original=original)
        self.assertTrue(np.all(add == 255))                                    # saturates
        sub = apply_operation(image, "arithmetic", {"operation": "Subtract", "operand": "Constant", "constant": 30})
        self.assertTrue(np.all(sub == 70))
        diff = apply_operation(image, "arithmetic", {"operation": "Absolute difference"}, original=original)
        self.assertTrue(np.all(diff == 100))
        mul = apply_operation(image, "arithmetic", {"operation": "Multiply", "operand": "Constant", "factor": 2})
        self.assertTrue(np.all(mul == 200))
        blend = apply_operation(image, "arithmetic", {"operation": "Blend", "alpha": 0.25}, original=original)
        self.assertTrue(np.all(blend == 175))
        a = np.array([[0, 255, 0, 255]], np.uint8)
        b = np.array([[0, 0, 255, 255]], np.uint8)
        self.assertEqual(apply_operation(a, "logical", {"operation": "AND"}, original=b).tolist(), [[0, 0, 0, 255]])
        self.assertEqual(apply_operation(a, "logical", {"operation": "OR"}, original=b).tolist(), [[0, 255, 255, 255]])
        self.assertEqual(apply_operation(a, "logical", {"operation": "XOR"}, original=b).tolist(), [[0, 255, 255, 0]])
        self.assertEqual(apply_operation(a, "logical", {"operation": "NOT"}).tolist(), [[255, 0, 255, 0]])
        resized = apply_operation(np.zeros((8, 8), np.uint8), "arithmetic", {"operation": "Add"}, original=np.full((4, 4), 9, np.uint8))
        self.assertTrue(np.all(resized == 9))

    # ------------------------------------------------------------- chapter 3
    def test_intensity_transforms(self):
        ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.assertTrue(np.array_equal(apply_operation(ramp, "negative"), 255 - ramp))
        self.assertEqual(int(apply_operation(np.array([[64]], np.uint8), "gamma", {"gamma": 1.0})[0, 0]), 64)
        self.assertGreater(int(apply_operation(np.array([[64]], np.uint8), "gamma", {"gamma": 0.5})[0, 0]), 64)
        log = apply_operation(ramp, "log")
        self.assertEqual((int(log.min()), int(log.max())), (0, 255))
        self.assertGreater(int(log.ravel()[10]), 10)                          # expands dark values
        curve = transfer_curve(ramp, "piecewise", {"r1": 50, "s1": 10, "r2": 200, "s2": 240})
        self.assertEqual((int(curve[50]), int(curve[200]), int(curve[0]), int(curve[255])), (10, 240, 0, 255))
        with self.assertRaises(ValueError):
            apply_operation(ramp, "piecewise", {"r1": 200, "r2": 100})
        sliced = apply_operation(ramp, "level_slice", {"low": 100, "high": 150, "mode": "Binary"})
        self.assertEqual(int(sliced.ravel()[120]), 255)
        self.assertEqual(int(sliced.ravel()[99]), 0)
        highlight = apply_operation(ramp, "level_slice", {"low": 100, "high": 150, "mode": "Highlight"})
        self.assertEqual(int(highlight.ravel()[99]), 99)
        plane = apply_operation(ramp, "bitplane", {"plane": 7})
        self.assertTrue(np.array_equal(plane, np.where(ramp >= 128, 255, 0)))
        constant = np.full((20, 20), 91, np.uint8)
        self.assertTrue(np.array_equal(apply_operation(constant, "stretch"), constant))
        low_contrast = (ramp // 4 + 100).astype(np.uint8)
        stretched = apply_operation(low_contrast, "stretch", {"low": 0, "high": 100})
        self.assertEqual((int(stretched.min()), int(stretched.max())), (0, 255))
        self.assertIsNone(transfer_curve(ramp, "box"))

    def test_spatial_filters(self):
        noisy = np.full((21, 21), 100, np.uint8)
        noisy[10, 10] = 255
        self.assertEqual(int(apply_operation(noisy, "median", {"kernel": 3})[10, 10]), 100)
        box = apply_operation(noisy, "box", {"kernel": 3})
        self.assertEqual(int(box[10, 10]), round((8 * 100 + 255) / 9))
        step = np.zeros((20, 20), np.uint8)
        step[:, 10:] = 200
        sobel_x = apply_operation(step, "sobel_x")
        sobel_y = apply_operation(step, "sobel_y")
        self.assertGreater(int(sobel_x[:, 9:11].max()), 0)
        self.assertEqual(int(sobel_y.max()), 0)                                 # no horizontal edges
        normalized = apply_operation(step, "laplacian", {"kernel": 7, "scaling": "Normalized"})
        self.assertEqual(int(normalized.max()), 255)
        for operator in ("Sobel", "Prewitt", "Roberts"):
            magnitude = apply_operation(step, "gradient", {"operator": operator})
            self.assertGreater(int(magnitude[:, 9:11].max()), 0, operator)
            self.assertEqual(int(magnitude[:, :5].max()), 0, operator)
        flat = np.full((10, 10), 90, np.uint8)
        self.assertTrue(np.array_equal(apply_operation(flat, "unsharp"), flat))
        self.assertTrue(np.array_equal(apply_operation(flat, "laplacian_sharpen"), flat))
        soft = cv2.GaussianBlur(step, (5, 5), 0)
        sharpened = apply_operation(soft, "unsharp", {"amount": 2})
        self.assertGreater(int(np.ptp(sharpened[:, 8:12].astype(int))), int(np.ptp(soft[:, 8:12].astype(int))) - 1)

    def test_histogram_tools(self):
        low = (np.arange(256, dtype=np.uint8).reshape(16, 16) // 4 + 60).astype(np.uint8)
        equalized = apply_operation(low, "equalize")
        self.assertGreater(int(np.ptp(equalized)), int(np.ptp(low)))
        self.assertEqual(apply_operation(self.color, "clahe").shape, self.color.shape)
        self.assertEqual(histogram(self.gray).sum(), self.gray.size)
        channels = channel_histograms(self.rgba)
        self.assertEqual(set(channels), {"B", "G", "R"})
        self.assertEqual(int(channels["R"].sum()), self.gray.size)
        transparent = self.rgba.copy()
        transparent[0, :, 3] = 0
        self.assertEqual(int(histogram(transparent).sum()), self.gray.size - self.gray.shape[1])

    # ------------------------------------------------------------- chapter 4
    def test_threshold_and_gray_morphology(self):
        image = np.array([[0, 100, 200]], np.uint8)
        result = run_operation(image, "threshold", {"method": "Manual", "value": 127})
        self.assertEqual(result.image.tolist(), [[0, 0, 255]])
        self.assertEqual(result.info["t"], 127)
        self.assertIn("t", run_operation(self.gray, "threshold").info)
        square = np.zeros((15, 15), np.uint8)
        square[4:11, 4:11] = 255
        rect = {"shape": "Rectangle", "kernel": 3}
        self.assertEqual(int(np.count_nonzero(apply_operation(square, "erode", rect))), 25)
        self.assertEqual(int(np.count_nonzero(apply_operation(square, "dilate", rect))), 81)
        speck = square.copy()
        speck[1, 1] = 255
        self.assertEqual(int(apply_operation(speck, "open", rect)[1, 1]), 0)
        hole = square.copy()
        hole[7, 7] = 0
        self.assertEqual(int(apply_operation(hole, "close", rect)[7, 7]), 255)
        gradient = apply_operation(square, "morph_gradient", rect)
        self.assertEqual(int(gradient[7, 7]), 0)
        self.assertEqual(int(gradient[4, 7]), 255)
        tophat = apply_operation(speck, "tophat", {"shape": "Rectangle", "kernel": 3})
        self.assertEqual(int(tophat[1, 1]), 255)
        blackhat = apply_operation(hole, "blackhat", {"shape": "Rectangle", "kernel": 3})
        self.assertEqual(int(blackhat[7, 7]), 255)

    def test_binary_morphology_algorithms(self):
        square = np.zeros((15, 15), np.uint8)
        square[4:11, 4:11] = 255
        boundary = apply_operation(square, "boundary")
        self.assertEqual(int(np.count_nonzero(boundary)), 7 * 7 - 5 * 5)
        ring = square.copy()
        ring[6:9, 6:9] = 0
        self.assertTrue(np.array_equal(apply_operation(ring, "hole_fill"), square))
        corners = run_operation(square, "hit_or_miss", {"pattern": "Corners"})
        self.assertEqual(corners.info["count"], 4)
        isolated = np.zeros((9, 9), np.uint8)
        isolated[4, 4] = 255
        self.assertEqual(run_operation(isolated, "hit_or_miss", {"pattern": "Isolated points"}).info["count"], 1)
        line = np.zeros((9, 15), np.uint8)
        line[4, 2:13] = 255
        self.assertEqual(run_operation(line, "hit_or_miss", {"pattern": "End points"}).info["count"], 2)
        letter_l = np.zeros((20, 20), np.uint8)
        letter_l[2:18, 2:6] = 255
        letter_l[14:18, 2:16] = 255
        hull = run_operation(letter_l, "convex_hull")
        self.assertGreater(int(np.count_nonzero(hull.image)), int(np.count_nonzero(letter_l)))
        self.assertEqual(hull.info["count"], 1)
        bar = np.zeros((21, 41), np.uint8)
        bar[6:15, 4:37] = 255
        for key in ("skeleton", "thinning"):
            thin = apply_operation(bar, key)
            self.assertLess(int(np.count_nonzero(thin)), int(np.count_nonzero(bar)) // 4, key)
            self.assertGreater(int(np.count_nonzero(thin)), 0, key)
            self.assertTrue(np.all(bar[thin > 0] == 255), key)
        thin = apply_operation(bar, "thinning")
        self.assertEqual(cv2.connectedComponents(thin)[0] - 1, 1)            # stays connected

    # ------------------------------------------------------------- chapter 5
    def test_segmentation(self):
        adaptive = apply_operation(self.gray, "adaptive", {"block": 5})
        self.assertTrue(set(np.unique(adaptive)).issubset({0, 255}))
        for method in ("Niblack", "Sauvola"):
            local = apply_operation(self.gray, "local_threshold", {"method": method, "window": 5})
            self.assertTrue(set(np.unique(local)).issubset({0, 255}))
        clamped = apply_operation(np.pad(np.full((5, 5), 255, np.uint8), 5), "canny", {"low": 200, "high": 100})
        self.assertGreater(int(np.count_nonzero(clamped)), 0)
        mask = np.zeros((20, 20), np.uint8)
        mask[2:6, 2:6] = 255
        mask[12:17, 12:17] = 255
        mask[9, 9] = 255
        components = run_operation(mask, "components", {"method": "Manual", "value": 127, "min_area": 2})
        self.assertEqual(components.info["count"], 2)
        self.assertEqual(components.image.shape, (20, 20, 3))
        self.assertFalse(np.array_equal(components.image[3, 3], components.image[13, 13]))
        self.assertTrue(np.all(components.image[9, 9] == 0))                  # below minimum area
        self.assertTrue(np.all(components.image[0, 0] == 0))
        lines = np.zeros((200, 300), np.uint8)
        cv2.line(lines, (20, 30), (280, 170), 255, 3)
        hough = run_operation(lines, "hough_lines", {"votes": 40, "min_length": 60})
        self.assertGreaterEqual(hough.info["count"], 1)
        self.assertEqual(hough.image.shape, (200, 300, 3))
        self.assertEqual(run_operation(disk_pair(), "watershed").info["count"], 2)
        halves = np.zeros((50, 100), np.uint8)
        halves[:, 50:] = 200
        grown = run_operation(halves, "region_grow", {"seed_x": 10, "seed_y": 50, "tolerance": 5})
        self.assertEqual(grown.info["area"], 50 * 50)

    def test_connected_components_scale_to_4k_noise(self):
        noise = np.random.default_rng(0).integers(0, 256, (2160, 3840), dtype=np.uint8)
        start = time.perf_counter()
        result = run_operation(noise, "components", {"method": "Manual", "value": 128, "min_area": 1})
        self.assertLess(time.perf_counter() - start, 3.0)
        self.assertGreater(result.info["count"], 10000)

    # ------------------------------------------------------------- chapter 6
    def test_color_tools(self):
        red = np.zeros((4, 4, 3), np.uint8)
        red[:, :, 2] = 255
        hsi = apply_operation(red, "color_space", {"space": "HSI", "channel": "Channel 2"})
        self.assertTrue(np.all(hsi == 255))                                    # fully saturated
        intensity = apply_operation(red, "color_space", {"space": "HSI", "channel": "Channel 3"})
        self.assertTrue(np.all(intensity == 85))
        lab_l = apply_operation(red, "color_space", {"space": "Lab", "channel": "Channel 1"})
        self.assertEqual(lab_l.shape, (4, 4))
        balanced = apply_operation(self.rgba, "white_balance")
        self.assertTrue(np.array_equal(balanced[:, :, 3], self.rgba[:, :, 3]))
        mixed = np.zeros((1, 2, 3), np.uint8)
        mixed[0, 0] = (0, 0, 250)
        mixed[0, 1] = (250, 0, 0)
        sliced = apply_operation(mixed, "color_slice", {"red": 255, "green": 0, "blue": 0, "radius": 30})
        self.assertEqual(sliced[0, 0].tolist(), [0, 0, 250])
        self.assertEqual(sliced[0, 1].tolist(), [128, 128, 128])
        equal_brightness = np.zeros((20, 20, 3), np.uint8)
        equal_brightness[:, :10] = (0, 120, 0)
        equal_brightness[:, 10:] = (120, 0, 120)
        self.assertGreater(int(apply_operation(equal_brightness, "color_edges").max()), 0)
        skin = np.full((4, 4, 3), (120, 150, 200), np.uint8)                   # BGR skin tone
        self.assertTrue(np.any(apply_operation(skin, "skin") > 0))
        self.assertEqual(apply_operation(self.color, "hue_mask").shape, self.color.shape)
        self.assertEqual(apply_operation(self.gray, "pseudocolor").shape, self.color.shape)
        clustered = apply_operation(self.rgba, "kmeans", {"clusters": 3})
        self.assertEqual(clustered.shape, self.rgba.shape)
        self.assertTrue(np.array_equal(clustered[:, :, 3], self.rgba[:, :, 3]))
        self.assertLessEqual(len(np.unique(clustered[:, :, :3].reshape(-1, 3), axis=0)), 3)
        self.assertTrue(np.array_equal(clustered, apply_operation(self.rgba, "kmeans", {"clusters": 3})))

    # ------------------------------------------------------------- I/O
    def test_alpha_and_unicode_roundtrip(self):
        self.assertTrue(np.array_equal(apply_operation(self.rgba, "negative")[:, :, 3], self.rgba[:, :, 3]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "görüntü_çıkış.png"
            save_image(path, self.rgba)
            self.assertTrue(np.array_equal(load_image(path), self.rgba))
            with self.assertRaises(ValueError):
                save_image(path.with_suffix(".jpg"), self.rgba)
            webp = Path(folder) / "lossless.webp"
            save_image(webp, self.color, quality=101)
            self.assertEqual(load_image(webp).shape, self.color.shape)

    def test_exif_orientation_and_16_bit_input(self):
        from PIL import Image
        wide = np.zeros((20, 40, 3), np.uint8)
        wide[:, :20] = (0, 0, 255)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "phone.jpg"
            exif = Image.Exif()
            exif[0x0112] = 6                                                   # rotate 90 CW to display
            Image.fromarray(wide[:, :, ::-1]).save(path, quality=95, exif=exif.tobytes())
            self.assertEqual(load_image(path).shape[:2], (40, 20))
            deep = Path(folder) / "deep.png"
            cv2.imwrite(str(deep), np.full((5, 6), 65535, np.uint16))
            loaded = load_image(deep)
            self.assertEqual(loaded.dtype, np.uint8)
            self.assertEqual(int(loaded.max()), 255)
            broken = Path(folder) / "broken.png"
            broken.write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                load_image(broken)

    def test_failed_export_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "result.png"
            destination.write_bytes(b"previous version")
            with patch("engine.os.replace", side_effect=OSError("rename failed")):
                with self.assertRaises(OSError):
                    save_image(destination, self.gray)
            self.assertEqual(destination.read_bytes(), b"previous version")
            self.assertEqual([file.name for file in Path(folder).iterdir()], ["result.png"])

    def test_large_image_limit_preserves_4k_support(self):
        validate_image(np.broadcast_to(np.uint8(0), (2160, 3840)))
        with self.assertRaisesRegex(ValueError, "24 megapixel"):
            validate_image(np.broadcast_to(np.uint8(0), (5000, 5000)))


if __name__ == "__main__":
    unittest.main()
