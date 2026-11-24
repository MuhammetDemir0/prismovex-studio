"""Chapter 2: basic pixel rearrangements and affine transforms."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import checked_size, luminance
from operations.registry import register

INTERPOLATION = {"Nearest": cv2.INTER_NEAREST, "Bilinear": cv2.INTER_LINEAR, "Bicubic": cv2.INTER_CUBIC}


@register("gray")
def gray(image, _params, _context):
    return luminance(image).copy()


@register("flip_h")
def flip_h(image, _params, _context):
    return cv2.flip(image, 1)


@register("flip_v")
def flip_v(image, _params, _context):
    return cv2.flip(image, 0)


@register("rot_90_cw")
def rotate_cw(image, _params, _context):
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)


@register("rot_90_ccw")
def rotate_ccw(image, _params, _context):
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def warp(image: np.ndarray, matrix: np.ndarray, width: int, height: int, interpolation: str = "Bilinear") -> np.ndarray:
    checked_size(width, height)
    border = (0, 0, 0, 0) if image.ndim == 3 and image.shape[2] == 4 else 0
    return cv2.warpAffine(image, matrix, (width, height), flags=INTERPOLATION[interpolation],
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def expand_to_fit(matrix: np.ndarray, width: int, height: int) -> tuple[np.ndarray, int, int]:
    """Shift an affine map so that the whole transformed image is visible."""
    corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]], dtype=np.float64)
    mapped = corners @ matrix.T
    low = np.floor(mapped.min(axis=0))
    high = np.ceil(mapped.max(axis=0))
    matrix = matrix.copy()
    matrix[:, 2] -= low
    return matrix, int(high[0] - low[0]), int(high[1] - low[1])


@register("rotate")
def rotate(image, p, _context):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), float(p["angle"]), 1)
    width, height = w, h
    if p["expand"]:
        matrix, width, height = expand_to_fit(matrix, w, h)
    return warp(image, matrix, width, height, p["interpolation"])


@register("scale")
def scale(image, p, _context):
    h, w = image.shape[:2]
    width, height = checked_size(max(1, round(w * p["sx"])), max(1, round(h * p["sy"])))
    method = p["interpolation"]
    if method == "Auto":
        flag = cv2.INTER_AREA if p["sx"] <= 1 and p["sy"] <= 1 else cv2.INTER_LINEAR
    else:
        flag = INTERPOLATION[method]
    return cv2.resize(image, (width, height), interpolation=flag)


@register("translate")
def translate(image, p, _context):
    h, w = image.shape[:2]
    dx, dy = int(p["dx"]), int(p["dy"])
    matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float64)
    width, height = w, h
    if p["expand"]:
        matrix[:, 2] -= (min(dx, 0), min(dy, 0))
        width, height = w + abs(dx), h + abs(dy)
    return warp(image, matrix, width, height)


@register("shear")
def shear(image, p, _context):
    h, w = image.shape[:2]
    sx, sy = float(p["sx"]), float(p["sy"])
    matrix = np.array([[1, sx, 0], [sy, 1, 0]], dtype=np.float64)
    width, height = w, h
    if p["expand"]:
        matrix, width, height = expand_to_fit(matrix, w, h)
    elif p["pivot"] == "Center":
        # Keep the image center fixed: x' = x + sx (y - cy), y' = y + sy (x - cx).
        matrix[:, 2] = (-sx * h / 2, -sy * w / 2)
    return warp(image, matrix, width, height, p["interpolation"])
