"""Chapter 5: threshold, edge and region based segmentation."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import as_bgr, label_palette, luminance
from operations.registry import OperationResult, register

HIGHLIGHT = np.array((235, 95, 165), np.float32)   # BGR overlay used for selected regions


@register("adaptive")
def adaptive(image, p, _context):
    method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if p["method"] == "Gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(luminance(image), 255, method, cv2.THRESH_BINARY, int(p["block"]), float(p["offset"]))


def local_threshold_mask(gray: np.ndarray, window: int, k: float, method: str = "Sauvola") -> np.ndarray:
    """Niblack (m + kσ) or Sauvola (m(1 + k(σ/128 − 1))) threshold; 255 = bright."""
    source = gray.astype(np.float64)
    size = (int(window), int(window))
    mean = cv2.blur(source, size)
    deviation = np.sqrt(np.maximum(cv2.blur(source * source, size) - mean * mean, 0))
    if method == "Niblack":
        limit = mean + k * deviation
    else:
        limit = mean * (1 + k * (deviation / 128.0 - 1))
    return np.where(source > limit, 255, 0).astype(np.uint8)


@register("local_threshold")
def local_threshold(image, p, _context):
    return local_threshold_mask(luminance(image), int(p["window"]), float(p["k"]), p["method"])


def canny_edges(gray: np.ndarray, low: int, high: int, kernel: int = 5) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (kernel, kernel), 0)
    return cv2.Canny(blurred, low, max(high, low + 1))


@register("canny")
def canny(image, p, _context):
    return canny_edges(luminance(image), int(p["low"]), int(p["high"]), int(p["kernel"]))


@register("hough_lines")
def hough_lines(image, p, _context):
    gray = luminance(image)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    edges = canny_edges(gray, int(otsu * 0.5), int(max(otsu, 1)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, int(p["votes"]), minLineLength=int(p["min_length"]), maxLineGap=int(p["max_gap"]))
    out = as_bgr(image)
    thickness = max(1, min(gray.shape) // 400)
    # OpenCV 4 returns (N, 1, 4) and OpenCV 5 returns (N, 4); normalize both.
    segments = np.zeros((0, 4), np.int32) if lines is None else np.asarray(lines).reshape(-1, 4)
    found = len(segments)
    for x1, y1, x2, y2 in segments:
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 255), thickness, cv2.LINE_AA)
    return OperationResult(out, {"message": "{count} lines", "count": found})


@register("components")
def components(image, p, _context):
    flags = cv2.THRESH_BINARY | (cv2.THRESH_OTSU if p["method"] == "Otsu" else 0)
    _, mask = cv2.threshold(luminance(image), int(p["value"]), 255, flags)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    palette = label_palette(count)
    small = stats[:, cv2.CC_STAT_AREA] < p["min_area"]
    small[0] = True                       # background
    palette[small] = 0
    kept = int(count - small.sum())
    return OperationResult(palette[labels], {"message": "{count} regions", "count": kept})


def _overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = as_bgr(image).astype(np.float32)
    selected = mask > 0
    out[selected] = out[selected] * 0.45 + HIGHLIGHT * 0.55
    out = out.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), max(1, min(mask.shape) // 500), cv2.LINE_AA)
    return out


@register("region_grow")
def region_grow(image, p, _context):
    gray = luminance(image)
    h, w = gray.shape
    x = min(w - 1, int(round(float(p["seed_x"]) / 100.0 * (w - 1))))
    y = min(h - 1, int(round(float(p["seed_y"]) / 100.0 * (h - 1))))
    mask = np.zeros((h + 2, w + 2), np.uint8)
    tolerance = int(p["tolerance"])
    flags = int(p["connectivity"]) | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    area, *_ = cv2.floodFill(gray.copy(), mask, (x, y), 0, tolerance, tolerance, flags)
    region = mask[1:-1, 1:-1]
    out = _overlay(image, region)
    radius = max(4, min(h, w) // 120)
    cv2.circle(out, (x, y), radius, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.circle(out, (x, y), radius, (0, 255, 255), 1, cv2.LINE_AA)
    return OperationResult(out, {"message": "Region area: {area} px", "area": int(area)})


def watershed_markers(image: np.ndarray, level: float, invert: bool, mask: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Marker-controlled watershed.

    Returns ``(markers, objects)`` where markers is int32 with -1 on dams,
    1 for background and 2..objects+1 for the separated objects. ``mask``
    (0/255) replaces the default Otsu foreground when given.
    """
    gray = luminance(image)
    if mask is None:
        flags = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
        _, mask = cv2.threshold(gray, 0, 255, flags)
    element = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element, iterations=2)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # Markers: pixels deeper than `level` × the deepest point of their own blob,
    # so small objects get markers even next to large ones.
    blob_count, blobs = cv2.connectedComponents(mask)
    deepest = np.zeros(blob_count, np.float32)
    np.maximum.at(deepest, blobs.ravel(), distance.ravel())
    sure_foreground = ((distance > float(level) * deepest[blobs]) & (mask > 0)).astype(np.uint8) * 255
    count, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1                 # background marker becomes 1
    markers[(mask > 0) & (sure_foreground == 0)] = 0   # unknown: inside objects only
    # OpenCV floods by neighbor differences, so object edges act as dams. A light
    # blur keeps sensor noise from making the meeting lines ragged.
    markers = cv2.watershed(cv2.GaussianBlur(as_bgr(image), (5, 5), 0), markers)
    return markers, int(max(count - 1, 0))


@register("watershed")
def watershed(image, p, _context):
    markers, count = watershed_markers(image, float(p["foreground"]), bool(p["invert"]))
    color = as_bgr(image)
    palette = label_palette(count + 3).astype(np.float32)
    out = color.astype(np.float32)
    regions = markers > 1
    out[regions] = out[regions] * 0.45 + palette[markers[regions]] * 0.55
    out = out.astype(np.uint8)
    dams = markers == -1
    dams[0, :] = dams[-1, :] = False      # OpenCV also marks the image frame
    dams[:, 0] = dams[:, -1] = False
    out[dams] = (40, 40, 255)
    return OperationResult(out, {"message": "{count} regions", "count": count})
