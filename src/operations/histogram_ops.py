"""Chapter 3: histogram processing."""

from __future__ import annotations

import cv2

from operations.common import join_alpha, split_alpha
from operations.registry import register


def _on_luminance(image, function):
    """Apply a gray-level function to Y of YCrCb so chroma is preserved."""
    color, alpha = split_alpha(image)
    if color.ndim == 2:
        return join_alpha(function(color), alpha)
    ycc = cv2.cvtColor(color, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = function(ycc[:, :, 0])
    return join_alpha(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), alpha)


@register("equalize")
def equalize(image, _params, _context):
    return _on_luminance(image, cv2.equalizeHist)


@register("clahe")
def clahe(image, p, _context):
    tiles = int(p["tiles"])
    engine = cv2.createCLAHE(clipLimit=float(p["clip"]), tileGridSize=(tiles, tiles))
    return _on_luminance(image, engine.apply)
