import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import make_samples
from engine import apply_operation
from operations.document import corners_to_params, detect_page, order_corners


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


def max_error(found, truth, shape):
    scale = np.array([shape[1], shape[0]], np.float32)
    return float(np.max(np.abs((np.asarray(found) - np.asarray(truth)) / scale)))


class PageDetectionTests(unittest.TestCase):
    def test_finds_the_sample_page(self):
        photo = make_samples.document_skewed()
        h, w = photo.shape[:2]
        truth = [(fx * w, fy * h) for fx, fy in make_samples.DOCUMENT_CORNERS]
        result = detect_page(photo)
        self.assertTrue(result.found)
        self.assertFalse(result.touches_edge)
        self.assertLess(max_error(result.corners, truth, photo.shape), 0.02)

    def test_finds_a_rotated_page_on_a_desk(self):
        truth = [(210, 120), (640, 190), (560, 900), (110, 820)]
        photo = photo_of_page(truth)
        result = detect_page(photo)
        self.assertTrue(result.found)
        self.assertLess(max_error(result.corners, truth, photo.shape), 0.02)
        self.assertGreater(result.confidence, 0.5)

    def test_page_cut_by_the_frame_is_flagged(self):
        truth = [(300, 150), (900, 260), (760, 1150), (120, 980)]     # two corners outside 800 × 1000
        photo = photo_of_page(truth)
        result = detect_page(photo)
        self.assertTrue(result.found)
        self.assertTrue(result.touches_edge)
        self.assertEqual(result.corners.shape, (4, 2))
        params = corners_to_params(result.corners, photo.shape[1], photo.shape[0])
        flat = apply_operation(photo, "perspective", params)           # still produces a page
        self.assertGreater(flat.shape[0], 100)

    def test_diamond_page_keeps_four_corners_and_finds_the_hidden_one(self):
        # A page turned about 40 degrees whose bottom corner lies below the frame
        # and whose left corner touches the left edge (like a phone photo on a desk).
        truth = [(560, 250), (930, 560), (480, 1080), (40, 720)]
        photo = photo_of_page(truth, size=(1000, 900))
        result = detect_page(photo)
        self.assertTrue(result.found)
        self.assertTrue(result.touches_edge)
        corners = result.corners
        distances = [np.linalg.norm(corners[i] - corners[j]) for i in range(4) for j in range(i + 1, 4)]
        self.assertGreater(min(distances), 200)                       # no corner is used twice
        self.assertLess(max_error(corners, truth, photo.shape), 0.03)  # the hidden corner is extrapolated
        self.assertGreater(corners[2][1], photo.shape[0])

    def test_corner_order_is_rotation_safe(self):
        diamond = np.float32([[50, 0], [100, 50], [50, 100], [0, 50]])
        for shift in range(4):
            ordered = order_corners(np.roll(diamond, shift, axis=0))
            self.assertEqual(len({tuple(point) for point in ordered.tolist()}), 4)
            self.assertEqual(ordered[0][1] + ordered[1][1], 50.0)     # the top edge is one of the two upper edges
            self.assertTrue(np.array_equal(ordered, order_corners(diamond)))   # same answer for any input order

    def test_automatic_perspective_finds_each_photos_own_page(self):
        # One recipe step, two photos with the page in different places (a batch run).
        for truth in ([(210, 120), (640, 190), (560, 900), (110, 820)], [(120, 300), (600, 220), (700, 930), (180, 960)]):
            photo = photo_of_page(truth)
            flat = apply_operation(photo, "perspective", {"auto": True, "output": "A4 portrait"})
            self.assertAlmostEqual(flat.shape[0] / flat.shape[1], 2 ** 0.5, delta=0.02)
            # The flattened page is mostly paper: the desk colour must not leak in.
            self.assertGreater(float(np.mean(flat)), 180)

    def test_flat_image_has_no_page(self):
        result = detect_page(np.full((300, 400, 3), 128, np.uint8))
        self.assertFalse(result.found)
        np.testing.assert_allclose(result.corners, [[0, 0], [399, 0], [399, 299], [0, 299]])

    def test_corner_helpers(self):
        shuffled = np.float32([[90, 95], [10, 5], [5, 90], [95, 10]])
        np.testing.assert_allclose(order_corners(shuffled), [[10, 5], [95, 10], [90, 95], [5, 90]])
        params = corners_to_params(np.float32([[-50, 0], [99, 0], [99, 99], [0, 99]]), 100, 100)
        self.assertEqual(params["x1"], -25.0)                           # clamped to the allowed range
        self.assertEqual(params["x3"], 100.0)


if __name__ == "__main__":
    unittest.main()
