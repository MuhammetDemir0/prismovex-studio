"""Document digitization: perspective correction, deskew and background cleanup."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from operations.common import as_bgr, checked_size, luminance
from operations.registry import OperationResult, register
from operations.segmentation import local_threshold_mask

A4_RATIO = math.sqrt(2)
DETECT_SIZE = 900            # longest side used for page detection


@dataclass(frozen=True)
class PageDetection:
    """Where the page lies in a photo.

    ``corners`` are TL, TR, BR, BL in image pixels and may lie slightly outside
    the image when the page runs past the frame (``touches_edge``).
    ``found`` is False when no page-like region exists; corners then frame the
    whole image so the user can still place them by hand.
    """

    corners: np.ndarray
    found: bool
    touches_edge: bool
    confidence: float


def order_corners(points: np.ndarray) -> np.ndarray:
    """Sort four points into TL, TR, BR, BL.

    The points are put in clockwise order around their centre (so every point
    is kept, whatever the rotation), then rotated so the edge nearest the top
    of the photo becomes the top edge. Sorting by x + y and y − x instead picks
    the same point twice for a page turned about 45 degrees.
    """
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    clockwise = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    top_edge = min(range(4), key=lambda k: (clockwise[k, 1] + clockwise[(k + 1) % 4, 1], clockwise[k, 0]))
    return np.roll(clockwise, -top_edge, axis=0)


def _intersect(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> np.ndarray | None:
    """Intersection of two lines given as (point, direction)."""
    (p, r), (q, s) = a, b
    cross = r[0] * s[1] - r[1] * s[0]
    if abs(cross) < 1e-6:
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / cross
    return p + t * r


def _refine_corners(quad: np.ndarray, outline: np.ndarray, shape: tuple[int, int], margin: float) -> np.ndarray:
    """Fit a straight line to each side of the page and intersect neighbouring sides.

    Outline points on the image frame are ignored, so a corner that lies
    outside the photo is found where the two paper edges meet, not where the
    page leaves the frame.
    """
    height, width = shape
    points = outline.reshape(-1, 2).astype(np.float32)
    on_frame = ((points[:, 0] <= margin) | (points[:, 1] <= margin)
                | (points[:, 0] >= width - 1 - margin) | (points[:, 1] >= height - 1 - margin))
    points = points[~on_frame]
    diagonal = math.hypot(width, height)
    lines = []
    for index in range(4):
        start, end = quad[index], quad[(index + 1) % 4]
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1:
            return quad
        unit = direction / length
        offset = points - start
        along = offset @ unit
        across = np.abs(offset[:, 0] * unit[1] - offset[:, 1] * unit[0])
        near = (across < 0.02 * diagonal) & (along > 0.1 * length) & (along < 0.9 * length)
        if near.sum() >= 8:
            vx, vy, x0, y0 = cv2.fitLine(points[near], cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0], np.float32), np.array([vx, vy], np.float32)))
        else:
            lines.append((start, unit))
    refined = quad.copy()
    for index in range(4):
        corner = _intersect(lines[index - 1], lines[index])
        if corner is not None and np.linalg.norm(corner - quad[index]) < 0.15 * diagonal:
            refined[index] = corner
    return refined


def _quad_is_degenerate(quad: np.ndarray, diagonal: float) -> bool:
    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
    return min(sides) < 0.05 * diagonal or abs(cv2.contourArea(quad)) < 1e-3 * diagonal ** 2


def detect_page(image: np.ndarray) -> PageDetection:
    """Find a sheet of paper: bright, low-saturation region → largest blob → four corners.

    Paper is brighter and less saturated than desks, hands and cables, so the
    score L(Lab) − S(HSV)/2 is thresholded with Otsu and cleaned with closing
    (text and shadows inside the page) and opening (thin cables). The convex
    hull of the largest blob is simplified to four corners; when only three
    corners are visible (page cut by the frame) a rotated bounding rectangle is
    used instead and ``touches_edge`` warns the user to check the corners.
    """
    height, width = image.shape[:2]
    whole = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    factor = min(1.0, DETECT_SIZE / max(height, width))
    small = cv2.resize(as_bgr(image), None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else as_bgr(image)
    lightness = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    score = cv2.GaussianBlur(cv2.subtract(lightness, saturation // 2), (7, 7), 0)
    if int(score.max()) - int(score.min()) < 20:
        return PageDetection(whole, False, False, 0.0)          # flat image: nothing to separate
    _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    size = max(3, round(min(small.shape[:2]) / 60)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (size * 2 + 1, size * 2 + 1)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return PageDetection(whole, False, False, 0.0)
    blob = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(blob)
    fraction = area / (small.shape[0] * small.shape[1])
    if fraction < 0.05 or fraction > 0.995:
        return PageDetection(whole, False, False, 0.0)
    hull = cv2.convexHull(blob)
    solidity = area / max(cv2.contourArea(hull), 1.0)
    diagonal = math.hypot(*small.shape[:2])
    perimeter = cv2.arcLength(hull, True)
    quad = None
    for epsilon in np.linspace(0.01, 0.08, 15):
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4 and not _quad_is_degenerate(approx.reshape(4, 2).astype(np.float32), diagonal):
            quad = approx.reshape(4, 2).astype(np.float32)
            break
    margin = 2
    points = hull.reshape(-1, 2)
    touches = bool((points[:, 0] <= margin).any() or (points[:, 1] <= margin).any()
                   or (points[:, 0] >= small.shape[1] - 1 - margin).any() or (points[:, 1] >= small.shape[0] - 1 - margin).any())
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
        touches = True
    quad = order_corners(quad)
    if touches:
        quad = order_corners(_refine_corners(quad, blob, small.shape[:2], margin))
    corners = quad / factor
    # Corners may extend past the frame by up to a quarter of the image (see the perspective parameters).
    corners[:, 0] = np.clip(corners[:, 0], -0.25 * width, 1.25 * width)
    corners[:, 1] = np.clip(corners[:, 1], -0.25 * height, 1.25 * height)
    return PageDetection(corners, True, touches, float(min(1.0, solidity) * min(1.0, fraction / 0.2)))


def corners_to_params(corners: np.ndarray, width: int, height: int) -> dict[str, float]:
    """Perspective parameters (percent of the image) for TL, TR, BR, BL corners."""
    params = {}
    for index, (x, y) in enumerate(np.asarray(corners, np.float64), start=1):
        params[f"x{index}"] = round(float(np.clip(x / max(width - 1, 1) * 100, -25, 125)), 2)
        params[f"y{index}"] = round(float(np.clip(y / max(height - 1, 1) * 100, -25, 125)), 2)
    return params


def corners_from_params(p, width: int, height: int) -> np.ndarray:
    """Four (x, y) image points from percentage parameters, in TL, TR, BR, BL order."""
    return np.float32([[p[f"x{i}"] / 100.0 * (width - 1), p[f"y{i}"] / 100.0 * (height - 1)] for i in range(1, 5)])


@register("perspective")
def perspective(image, p, _context):
    height, width = image.shape[:2]
    if p.get("auto"):
        detection = detect_page(image)            # every photo of a batch gets its own corners
        source = detection.corners.astype(np.float32)
    else:
        source = corners_from_params(p, width, height)
    if abs(cv2.contourArea(source)) < 0.001 * width * height:
        raise ValueError("The four corners must enclose an area.")
    top, bottom = np.linalg.norm(source[1] - source[0]), np.linalg.norm(source[2] - source[3])
    left, right = np.linalg.norm(source[3] - source[0]), np.linalg.norm(source[2] - source[1])
    out_w, out_h = max(top, bottom), max(left, right)
    if p["output"] == "A4 portrait":
        out_w = out_h / A4_RATIO
    elif p["output"] == "A4 landscape":
        out_h = out_w / A4_RATIO
    out_w, out_h = checked_size(max(2, round(out_w)), max(2, round(out_h)))
    target = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def estimate_skew(gray: np.ndarray, max_angle: float) -> float:
    """Angle (degrees, counterclockwise positive) that levels the text lines.

    Text pixels are summed per row after trial rotations; level lines give the
    sharpest row profile (highest variance). A coarse 1° search is refined to 0.1°.
    """
    scale = min(1.0, 1000 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    height, width = ink.shape
    center = (width / 2, height / 2)

    def sharpness(angle: float) -> float:
        rotated = cv2.warpAffine(ink, cv2.getRotationMatrix2D(center, angle, 1.0), (width, height), flags=cv2.INTER_NEAREST)
        return float(np.var(rotated.sum(axis=1, dtype=np.float64)))

    coarse = max(np.arange(-max_angle, max_angle + 0.5, 1.0), key=sharpness)
    fine = max(np.arange(coarse - 1.0, coarse + 1.05, 0.1), key=sharpness)
    return float(round(fine, 2))


@register("deskew")
def deskew(image, p, _context):
    angle = estimate_skew(luminance(image), float(p["max_angle"]))
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    out_w, out_h = checked_size(round(height * sin + width * cos), round(height * cos + width * sin))
    matrix[:, 2] += ((out_w - width) / 2, (out_h - height) / 2)
    if p["fill"] == "Edge":
        border, value = cv2.BORDER_REPLICATE, 0
    else:
        border = cv2.BORDER_CONSTANT
        level = 255 if p["fill"] == "White" else 0
        value = (level, level, level, 255) if image.ndim == 3 and image.shape[2] == 4 else (level,) * 3
    out = cv2.warpAffine(image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=border, borderValue=value)
    return OperationResult(out, {"message": "Corrected skew: {angle}°", "angle": f"{angle:+.1f}"})


def paper_background(gray: np.ndarray, size: int) -> np.ndarray:
    """Large-scale paper brightness (shadows, lamp falloff) via a downsampled median."""
    factor = 4 if min(gray.shape) >= 400 else 1
    small = cv2.resize(gray, None, fx=1 / factor, fy=1 / factor, interpolation=cv2.INTER_AREA) if factor > 1 else gray
    kernel = max(3, (size // factor) | 1)
    background = cv2.medianBlur(small, min(kernel, 255))
    if factor > 1:
        background = cv2.resize(background, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.maximum(background, 1)


@register("document_clean")
def document_clean(image, p, _context):
    gray = luminance(image)
    normalized = np.clip(gray.astype(np.float32) / paper_background(gray, int(p["background"])) * 255.0, 0, 255).astype(np.uint8)
    if p["mode"] == "Grayscale":
        return normalized
    return local_threshold_mask(normalized, 25, float(p["k"]), "Sauvola")



