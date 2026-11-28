"""Chapter 4: thresholding, gray-level morphology and binary algorithms."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import binary_mask, luminance, otsu_note, structuring_element
from operations.registry import OperationResult, register


@register("threshold")
def threshold(image, p, _context):
    flags = cv2.THRESH_BINARY_INV if p["invert"] else cv2.THRESH_BINARY
    if p["method"] == "Otsu":
        flags |= cv2.THRESH_OTSU
    value, mask = cv2.threshold(luminance(image), int(p["value"]), 255, flags)
    return OperationResult(mask, {"message": "Threshold T = {t}", "t": int(value)})


MORPH = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE, "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE,
         "morph_gradient": cv2.MORPH_GRADIENT, "tophat": cv2.MORPH_TOPHAT, "blackhat": cv2.MORPH_BLACKHAT}


def _register_gray_morphology(key: str, operation: int) -> None:
    @register(key)
    def handler(image, p, _context):
        element = structuring_element(p["shape"], int(p["kernel"]))
        return cv2.morphologyEx(luminance(image), operation, element, iterations=int(p.get("iterations", 1)))


for _key, _operation in MORPH.items():
    _register_gray_morphology(_key, _operation)


def _rotations(kernel: np.ndarray) -> list[np.ndarray]:
    return [np.rot90(kernel, turn).copy() for turn in range(4)]


HIT_OR_MISS = {
    # 1 = foreground, -1 = background, 0 = don't care.
    "Corners": _rotations(np.array([[-1, -1, 0], [-1, 1, 1], [0, 1, 0]], np.int32)),
    "End points": _rotations(np.array([[-1, -1, -1], [-1, 1, -1], [-1, 1, -1]], np.int32))
    + _rotations(np.array([[-1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.int32)),
    "Isolated points": [np.array([[-1, -1, -1], [-1, 1, -1], [-1, -1, -1]], np.int32)],
}


@register("hit_or_miss")
def hit_or_miss(image, p, _context):
    mask, _ = binary_mask(image)
    hits = np.zeros_like(mask)
    for kernel in HIT_OR_MISS[p["pattern"]]:
        hits |= cv2.morphologyEx(mask, cv2.MORPH_HITMISS, kernel)
    # Dim the mask and mark every hit with a red ring so single pixels stay visible.
    out = cv2.cvtColor((mask // 3).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    out[hits > 0] = (0, 0, 255)
    points = np.column_stack(np.nonzero(hits))
    radius = max(3, min(mask.shape) // 160)
    for y, x in points[:5000]:
        cv2.circle(out, (int(x), int(y)), radius, (0, 0, 255), 1, cv2.LINE_AA)
    return OperationResult(out, {"message": "{count} matches", "count": int(len(points))})


@register("boundary")
def boundary(image, p, _context):
    mask, otsu = binary_mask(image)
    element = structuring_element("Rectangle", int(p["kernel"]))
    return OperationResult(cv2.subtract(mask, cv2.erode(mask, element)), otsu_note(otsu))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background components that do not touch the border."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    canvas = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, canvas, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(mask, holes)


@register("hole_fill")
def hole_fill(image, _params, _context):
    mask, otsu = binary_mask(image)
    return OperationResult(fill_holes(mask), otsu_note(otsu))


@register("convex_hull")
def convex_hull(image, p, _context):
    mask, otsu = binary_mask(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    count = 0
    for contour in contours:
        if cv2.contourArea(contour) < p["min_area"]:
            continue
        hull = cv2.convexHull(contour)
        count += 1
        if p["mode"] == "Filled":
            cv2.fillPoly(out, [hull], 255)
        else:
            cv2.polylines(out, [hull], True, 255, 1)
    if p["mode"] == "Outline":
        out = np.maximum(out, mask // 3)
    return OperationResult(out, {"message": "{count} objects", "count": count})


@register("skeleton")
def skeleton(image, _params, _context):
    mask, otsu = binary_mask(image)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    result = np.zeros_like(mask)
    current = mask
    # Pixels outside the image count as background. With OpenCV's default border
    # an all-white mask never erodes away and the loop would never end; the
    # iteration cap is a second guard (an erosion removes at least one ring).
    for _ in range(max(mask.shape) // 2 + 2):
        if not cv2.countNonZero(current):
            break
        eroded = cv2.erode(current, element, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        result |= cv2.subtract(current, cv2.dilate(eroded, element, borderType=cv2.BORDER_CONSTANT, borderValue=0))
        current = eroded
    return OperationResult(result, otsu_note(otsu))


def zhang_suen(mask: np.ndarray, max_iterations: int = 500) -> np.ndarray:
    """Vectorized Zhang-Suen thinning of a 0/255 mask."""
    image = np.pad((mask > 0).astype(np.uint8), 1)
    for _ in range(max_iterations):
        changed = False
        for step in (0, 1):
            p2 = image[:-2, 1:-1]; p3 = image[:-2, 2:]; p4 = image[1:-1, 2:]; p5 = image[2:, 2:]
            p6 = image[2:, 1:-1]; p7 = image[2:, :-2]; p8 = image[1:-1, :-2]; p9 = image[:-2, :-2]
            ring = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = sum(((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                order = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                order = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (image[1:-1, 1:-1] == 1) & (neighbours >= 2) & (neighbours <= 6) & (transitions == 1) & order
            if remove.any():
                image[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            break
    return (image[1:-1, 1:-1] * 255).astype(np.uint8)


@register("thinning")
def thinning(image, _params, _context):
    mask, otsu = binary_mask(image)
    return OperationResult(zhang_suen(mask), otsu_note(otsu))
