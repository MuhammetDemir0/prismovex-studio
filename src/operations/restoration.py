"""Noise models and restoration filters (filter benchmarking for imaging engineers)."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import join_alpha, split_alpha
from operations.registry import register


@register("add_noise")
def add_noise(image, p, _context):
    color, alpha = split_alpha(image)
    rng = np.random.default_rng(int(p["seed"]))          # same seed → same noise, so recipes repeat
    if p["noise"] == "Gaussian":
        noisy = color.astype(np.float32) + rng.normal(0, float(p["sigma"]), color.shape).astype(np.float32)
        out = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
    else:
        out = color.copy()
        draw = rng.random(color.shape[:2])
        fraction = float(p["amount"]) / 100.0
        out[draw < fraction / 2] = 0
        out[(draw >= fraction / 2) & (draw < fraction)] = 255
    return join_alpha(out, alpha)


@register("bilateral")
def bilateral(image, p, _context):
    color, alpha = split_alpha(image)
    out = cv2.bilateralFilter(color, int(p["diameter"]), float(p["sigma_color"]), float(p["sigma_space"]))
    return join_alpha(out, alpha)


@register("nl_means")
def nl_means(image, p, _context):
    color, alpha = split_alpha(image)
    strength = float(p["strength"])
    if color.ndim == 2:
        out = cv2.fastNlMeansDenoising(color, None, strength, 7, 21)
    else:
        out = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(color), None, strength, strength, 7, 21)
    return join_alpha(out, alpha)
