"""Pixel-format helpers shared by every operation module."""

from __future__ import annotations

import cv2
import numpy as np

MAX_PIXELS = 24_000_000


def luminance(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)


def split_alpha(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    if image.ndim == 3 and image.shape[2] == 4:
        return image[:, :, :3], image[:, :, 3]
    return image, None


def join_alpha(color: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    if alpha is None:
        return color
    if color.ndim == 2:
        color = cv2.cvtColor(color, cv2.COLOR_GRAY2BGR)
    return np.dstack((color, alpha))


def as_bgr(image: np.ndarray) -> np.ndarray:
    color, _ = split_alpha(image)
    return cv2.cvtColor(color, cv2.COLOR_GRAY2BGR) if color.ndim == 2 else color.copy()


def apply_lut(image: np.ndarray, lut: np.ndarray) -> np.ndarray:
    color, alpha = split_alpha(image)
    return join_alpha(cv2.LUT(color, lut), alpha)


def lut_from(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def per_channel_float(image: np.ndarray, function) -> np.ndarray:
    """Run a float32 function on the color channels, saturate, keep alpha."""
    color, alpha = split_alpha(image)
    mapped = function(color.astype(np.float32))
    return join_alpha(np.clip(np.rint(mapped), 0, 255).astype(np.uint8), alpha)


def is_binary(gray: np.ndarray) -> bool:
    values = np.unique(gray)
    return values.size <= 2 and set(values.tolist()) <= {0, 255}


def binary_mask(image: np.ndarray) -> tuple[np.ndarray, int | None]:
    """Return a 0/255 mask; non-binary input is thresholded with Otsu."""
    gray = luminance(image)
    if is_binary(gray):
        return gray.copy(), None
    threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask, int(threshold)


def otsu_note(threshold: int | None) -> dict:
    return {} if threshold is None else {"message": "Binarized with Otsu threshold T = {t}", "t": threshold}


def display_scale(response: np.ndarray, mode: str) -> np.ndarray:
    """Convert a signed float response into an 8-bit display image."""
    magnitude = np.abs(response)
    if mode == "Normalized":
        peak = float(magnitude.max())
        return np.zeros(magnitude.shape, np.uint8) if peak <= 0 else np.clip(np.rint(magnitude * (255.0 / peak)), 0, 255).astype(np.uint8)
    return cv2.convertScaleAbs(response)


def structuring_element(shape: str, size: int) -> np.ndarray:
    kinds = {"Ellipse": cv2.MORPH_ELLIPSE, "Rectangle": cv2.MORPH_RECT, "Cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(kinds[shape], (size, size))


def checked_size(width: int, height: int) -> tuple[int, int]:
    if width < 1 or height < 1 or width * height > MAX_PIXELS:
        raise ValueError("Transform would produce an empty or oversized image.")
    return width, height


def label_palette(count: int) -> np.ndarray:
    """Deterministic, well-separated colors for label images; label 0 is black."""
    labels = np.arange(count, dtype=np.int64)
    palette = np.stack(((labels * 53) % 192 + 63, (labels * 97) % 192 + 63, (labels * 131) % 192 + 63), axis=1).astype(np.uint8)
    if count:
        palette[0] = 0
    return palette


def match_operand(operand: np.ndarray, like: np.ndarray) -> np.ndarray:
    """Resize and convert an operand image so it can be combined with ``like``."""
    if operand.shape[:2] != like.shape[:2]:
        operand = cv2.resize(operand, (like.shape[1], like.shape[0]), interpolation=cv2.INTER_LINEAR)
    color, _ = split_alpha(like)
    operand_color, _ = split_alpha(operand)
    if color.ndim == 2:
        return luminance(operand_color)
    return cv2.cvtColor(operand_color, cv2.COLOR_GRAY2BGR) if operand_color.ndim == 2 else operand_color
