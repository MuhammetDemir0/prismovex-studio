"""Document digitization: perspective correction, deskew and background cleanup."""

from __future__ import annotations

import math

import cv2
import numpy as np

from operations.common import checked_size, luminance
from operations.registry import OperationResult, register
from operations.segmentation import local_threshold_mask

A4_RATIO = math.sqrt(2)


def corners_from_params(p, width: int, height: int) -> np.ndarray:
    """Four (x, y) image points from percentage parameters, in TL, TR, BR, BL order."""
    return np.float32([[p[f"x{i}"] / 100.0 * (width - 1), p[f"y{i}"] / 100.0 * (height - 1)] for i in range(1, 5)])


@register("perspective")
def perspective(image, p, _context):
    height, width = image.shape[:2]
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



