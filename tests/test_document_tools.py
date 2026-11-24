import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_samples
from engine import apply_operation, run_operation
from metrics import mse, psnr, quality, ssim
from operations.document import estimate_skew


def corner_params(corners, width, height):
    params = {}
    for index, (x, y) in enumerate(corners, start=1):
        params[f"x{index}"] = x / (width - 1) * 100
        params[f"y{index}"] = y / (height - 1) * 100
    return params


class DocumentToolTests(unittest.TestCase):
    def test_perspective_flattens_a_known_quadrilateral(self):
        page = np.zeros((300, 200), np.uint8)
        page[100:200, 50:150] = 255                                         # white square on the page
        source = np.float32([[0, 0], [199, 0], [199, 299], [0, 299]])
        target = np.float32([[60, 30], [330, 70], [300, 380], [20, 340]])
        photo = cv2.warpPerspective(page, cv2.getPerspectiveTransform(source, target), (360, 420))
        flat = apply_operation(photo, "perspective", corner_params(target, 360, 420))
        # "Measured" uses the longest observed edges: the true aspect ratio cannot be
        # recovered from one photo, which is why A4 shapes are offered as well.
        sides = [np.linalg.norm(target[i] - target[(i + 1) % 4]) for i in range(4)]
        self.assertAlmostEqual(flat.shape[0] / flat.shape[1], max(sides[1], sides[3]) / max(sides[0], sides[2]), delta=0.02)
        restored = cv2.resize(flat, (200, 300))
        self.assertGreater(float(np.mean(np.abs(restored.astype(int) - page.astype(int)) < 60)), 0.95)
        a4 = apply_operation(photo, "perspective", {**corner_params(target, 360, 420), "output": "A4 portrait"})
        self.assertAlmostEqual(a4.shape[0] / a4.shape[1], math.sqrt(2), delta=0.01)
        collapsed = {f"x{i}": 50.0 for i in range(1, 5)} | {f"y{i}": 50.0 for i in range(1, 5)}
        with self.assertRaises(ValueError):
            apply_operation(photo, "perspective", collapsed)

    def test_document_sample_corners_produce_an_upright_page(self):
        photo = make_samples.document_skewed()
        h, w = photo.shape[:2]
        corners = [(fx * w, fy * h) for fx, fy in make_samples.DOCUMENT_CORNERS]
        flat = apply_operation(photo, "perspective", {**corner_params(corners, w, h), "output": "A4 portrait"})
        self.assertGreater(flat.shape[0], flat.shape[1])
        self.assertLess(abs(estimate_skew(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY), 10)), 0.6)

    def test_deskew_recovers_a_known_angle(self):
        page = make_samples.document_page()
        for angle in (-6.0, 4.0):
            matrix = cv2.getRotationMatrix2D((425, 550), angle, 1.0)
            tilted = cv2.warpAffine(page, matrix, (850, 1100), borderValue=246)
            self.assertAlmostEqual(estimate_skew(tilted, 15), -angle, delta=0.5)
            result = run_operation(tilted, "deskew")
            self.assertIn("angle", result.info)
            self.assertLess(abs(estimate_skew(result.image, 15)), 0.5)

    def test_document_cleanup_removes_shading(self):
        page = make_samples.document_page().astype(np.float32)
        shade = np.linspace(0.45, 1.0, page.shape[1], dtype=np.float32)[None, :]
        shaded = np.clip(page * shade, 0, 255).astype(np.uint8)
        clean = apply_operation(shaded, "document_clean", {"mode": "Grayscale"})
        paper = shaded > 200
        self.assertLess(float(clean[paper].std()), float(shaded[paper].std()))
        binary = apply_operation(shaded, "document_clean")
        self.assertTrue(set(np.unique(binary)) <= {0, 255})
        background_left = binary[300:900, 40:55]
        self.assertGreater(float(np.mean(background_left == 255)), 0.97)     # shadow not turned black


class RestorationAndMetricTests(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[:96, :128]
        self.image = ((xx * 2 + yy) % 256).astype(np.uint8)
        self.image[30:60, 40:90] = 200

    def test_noise_is_reproducible_and_filters_restore_quality(self):
        noisy = apply_operation(self.image, "add_noise", {"noise": "Gaussian", "sigma": 20})
        self.assertTrue(np.array_equal(noisy, apply_operation(self.image, "add_noise", {"noise": "Gaussian", "sigma": 20})))
        self.assertFalse(np.array_equal(noisy, apply_operation(self.image, "add_noise", {"noise": "Gaussian", "sigma": 20, "seed": 1})))
        for key in ("bilateral", "nl_means"):
            restored = apply_operation(noisy, key)
            self.assertGreater(psnr(self.image, restored), psnr(self.image, noisy), key)
        salted = apply_operation(self.image, "add_noise", {"noise": "Salt & pepper", "amount": 10})
        changed = float(np.mean(salted != self.image))
        self.assertAlmostEqual(changed, 0.10, delta=0.03)
        self.assertGreater(psnr(self.image, apply_operation(salted, "median", {"kernel": 3})),
                           psnr(self.image, apply_operation(salted, "box", {"kernel": 3})))   # median wins on impulses

    def test_metrics(self):
        self.assertEqual(mse(self.image, self.image), 0.0)
        self.assertEqual(psnr(self.image, self.image), math.inf)
        self.assertAlmostEqual(ssim(self.image, self.image), 1.0, places=6)
        shifted = np.clip(self.image.astype(int) + 10, 0, 255).astype(np.uint8)
        self.assertAlmostEqual(mse(self.image, shifted), float(np.mean((shifted.astype(float) - self.image) ** 2)))
        noisy = apply_operation(self.image, "add_noise", {"sigma": 30})
        self.assertLess(ssim(self.image, noisy), ssim(self.image, apply_operation(self.image, "add_noise", {"sigma": 5})))
        result = quality(self.image, noisy)
        self.assertGreater(result.psnr, 10)
        with self.assertRaises(ValueError):
            quality(self.image, self.image[:10])


if __name__ == "__main__":
    unittest.main()
