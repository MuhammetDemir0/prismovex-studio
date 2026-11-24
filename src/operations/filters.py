"""Chapter 3: smoothing, derivative and sharpening spatial filters."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import display_scale, join_alpha, luminance, per_channel_float, split_alpha
from operations.registry import register


@register("box")
def box(image, p, _context):
    color, alpha = split_alpha(image)
    k = int(p["kernel"])
    return join_alpha(cv2.blur(color, (k, k)), alpha)


@register("gaussian")
def gaussian(image, p, _context):
    color, alpha = split_alpha(image)
    k = int(p["kernel"])
    return join_alpha(cv2.GaussianBlur(color, (k, k), float(p["sigma"])), alpha)


@register("median")
def median(image, p, _context):
    color, alpha = split_alpha(image)
    return join_alpha(cv2.medianBlur(color, int(p["kernel"])), alpha)


@register("laplacian")
def laplacian(image, p, _context):
    response = cv2.Laplacian(luminance(image), cv2.CV_32F, ksize=int(p["kernel"]))
    return display_scale(response, p["scaling"])


@register("sobel_x")
def sobel_x(image, p, _context):
    response = cv2.Sobel(luminance(image), cv2.CV_32F, 1, 0, ksize=int(p["kernel"]))
    return display_scale(response, p["scaling"])


@register("sobel_y")
def sobel_y(image, p, _context):
    response = cv2.Sobel(luminance(image), cv2.CV_32F, 0, 1, ksize=int(p["kernel"]))
    return display_scale(response, p["scaling"])


GRADIENT_KERNELS = {
    "Prewitt": (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32),
                np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)),
    "Roberts": (np.array([[1, 0], [0, -1]], np.float32),
                np.array([[0, 1], [-1, 0]], np.float32)),
}


def gradient_magnitude(gray: np.ndarray, operator: str) -> np.ndarray:
    source = gray.astype(np.float32)
    if operator == "Sobel":
        gx = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
    else:
        kx, ky = GRADIENT_KERNELS[operator]
        gx = cv2.filter2D(source, cv2.CV_32F, kx)
        gy = cv2.filter2D(source, cv2.CV_32F, ky)
    return cv2.magnitude(gx, gy)


@register("gradient")
def gradient(image, p, _context):
    return display_scale(gradient_magnitude(luminance(image), p["operator"]), p["scaling"])


@register("laplacian_sharpen")
def laplacian_sharpen(image, p, _context):
    strength = float(p["strength"])
    # The 4-neighbour Laplacian has a negative center, so g = f - c * lap(f).
    return per_channel_float(image, lambda f: f - strength * cv2.Laplacian(f, cv2.CV_32F, ksize=1))


@register("unsharp")
def unsharp(image, p, _context):
    sigma, amount = float(p["sigma"]), float(p["amount"])
    return per_channel_float(image, lambda f: f + amount * (f - cv2.GaussianBlur(f, (0, 0), sigma)))
