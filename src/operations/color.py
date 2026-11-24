"""Chapter 6: color models and full-color / pseudo-color processing."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import as_bgr, display_scale, join_alpha, luminance, split_alpha
from operations.registry import register


def bgr_to_hsi(bgr: np.ndarray) -> np.ndarray:
    """HSI as in Gonzalez & Woods, each channel scaled to 0-255."""
    b, g, r = (channel.astype(np.float64) / 255.0 for channel in cv2.split(bgr))
    intensity = (r + g + b) / 3.0
    total = r + g + b
    saturation = np.where(total > 0, 1.0 - 3.0 * np.minimum(np.minimum(r, g), b) / np.maximum(total, 1e-12), 0.0)
    numerator = 0.5 * ((r - g) + (r - b))
    denominator = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-12
    theta = np.arccos(np.clip(numerator / denominator, -1.0, 1.0))
    hue = np.where(b <= g, theta, 2 * np.pi - theta) / (2 * np.pi)
    hue = np.where(saturation > 0, hue, 0.0)
    return np.clip(np.rint(np.dstack((hue, saturation, intensity)) * 255), 0, 255).astype(np.uint8)


SPACES = {"HSV": cv2.COLOR_BGR2HSV_FULL, "Lab": cv2.COLOR_BGR2LAB, "YCrCb": cv2.COLOR_BGR2YCrCb}


@register("color_space")
def color_space(image, p, _context):
    bgr = as_bgr(image)
    converted = bgr_to_hsi(bgr) if p["space"] == "HSI" else cv2.cvtColor(bgr, SPACES[p["space"]])
    index = ("Channel 1", "Channel 2", "Channel 3").index(p["channel"])
    return np.ascontiguousarray(converted[:, :, index])


@register("white_balance")
def white_balance(image, _params, _context):
    color, alpha = split_alpha(image)
    if color.ndim == 2:
        return image.copy()
    means = color.reshape(-1, 3).mean(axis=0)
    gains = np.divide(means.mean(), means, out=np.ones(3), where=means > 0)
    mapped = np.clip(np.rint(color.astype(np.float32) * gains), 0, 255).astype(np.uint8)
    return join_alpha(mapped, alpha)


@register("hue_mask")
def hue_mask(image, p, _context):
    _, alpha = split_alpha(image)
    bgr = as_bgr(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low, high = int(p["hue_low"]), int(p["hue_high"])
    hue = hsv[:, :, 0]
    inside = ((hue >= low) & (hue <= high)) if low <= high else ((hue >= low) | (hue <= high))
    inside &= hsv[:, :, 1] >= p["saturation"]
    return join_alpha(np.where(inside[:, :, None], bgr, 0).astype(np.uint8), alpha)


@register("color_slice")
def color_slice(image, p, _context):
    _, alpha = split_alpha(image)
    bgr = as_bgr(image)
    reference = np.array((p["blue"], p["green"], p["red"]), np.float32)
    distance = np.linalg.norm(bgr.astype(np.float32) - reference, axis=2)
    out = np.where((distance <= p["radius"])[:, :, None], bgr, np.uint8(128)).astype(np.uint8)
    return join_alpha(out, alpha)


@register("skin")
def skin(image, p, _context):
    _, alpha = split_alpha(image)
    bgr = as_bgr(image)
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycc, (0, int(p["cr_low"]), int(p["cb_low"])), (255, int(p["cr_high"]), int(p["cb_high"])))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return join_alpha(cv2.bitwise_and(bgr, bgr, mask=mask), alpha)


@register("color_edges")
def color_edges(image, p, _context):
    bgr = as_bgr(image).astype(np.float32)
    gx = cv2.Sobel(bgr, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(bgr, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx * gx + gy * gy).max(axis=2)
    return display_scale(magnitude, p["scaling"])


PALETTES = {"Turbo": cv2.COLORMAP_TURBO, "Viridis": cv2.COLORMAP_VIRIDIS, "Inferno": cv2.COLORMAP_INFERNO,
            "Jet": cv2.COLORMAP_JET, "Bone": cv2.COLORMAP_BONE}


@register("pseudocolor")
def pseudocolor(image, p, _context):
    _, alpha = split_alpha(image)
    return join_alpha(cv2.applyColorMap(luminance(image), PALETTES[p["palette"]]), alpha)


@register("kmeans")
def kmeans(image, p, _context):
    color, alpha = split_alpha(image)
    lab = cv2.cvtColor(as_bgr(image), cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3).astype(np.float32)
    clusters = min(int(p["clusters"]), len(pixels))
    if clusters < 2:
        return image.copy()
    sample = pixels[::max(1, len(pixels) // 20000)][:20000]
    cv2.setRNGSeed(4360)                  # reproducible clusters for the same input
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, _, centers = cv2.kmeans(sample, clusters, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    mapped = np.empty_like(pixels, dtype=np.uint8)
    for start in range(0, len(pixels), 50000):
        batch = pixels[start:start + 50000]
        distances = np.sum((batch[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        mapped[start:start + len(batch)] = np.clip(np.rint(centers[np.argmin(distances, axis=1)]), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(mapped.reshape(lab.shape), cv2.COLOR_LAB2BGR)
    return join_alpha(out, alpha) if color.ndim == 3 else join_alpha(luminance(out), alpha)
