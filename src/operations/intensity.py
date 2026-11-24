"""Chapter 3: intensity (point) transformations defined by lookup tables."""

from __future__ import annotations

import numpy as np

from operations.common import lut_from, luminance, split_alpha
from operations.registry import register_lut

LEVELS = np.arange(256, dtype=np.float64)


@register_lut("negative")
def negative(_image, _params):
    return lut_from(255 - LEVELS)


@register_lut("log")
def log_transform(_image, _params):
    return lut_from(255.0 / np.log(256.0) * np.log1p(LEVELS))


@register_lut("gamma")
def gamma(_image, p):
    return lut_from(255.0 * (LEVELS / 255.0) ** float(p["gamma"]))


@register_lut("stretch")
def stretch(image, p):
    color, _ = split_alpha(image)
    low, high = np.percentile(luminance(color), [float(p["low"]), float(p["high"])])
    if high <= low:
        return lut_from(LEVELS)            # constant image: identity
    return lut_from((LEVELS - low) * (255.0 / (high - low)))


@register_lut("piecewise")
def piecewise(_image, p):
    r1, s1, r2, s2 = (float(p[name]) for name in ("r1", "s1", "r2", "s2"))
    if r1 >= r2:
        raise ValueError("r1 must be smaller than r2.")
    return lut_from(np.interp(LEVELS, [0, r1, r2, 255], [0, s1, s2, 255]))


@register_lut("level_slice", gray_only=True)
def level_slice(_image, p):
    low, high = int(p["low"]), int(p["high"])
    inside = (LEVELS >= low) & (LEVELS <= high) if low <= high else (LEVELS >= low) | (LEVELS <= high)
    background = LEVELS if p["mode"] == "Highlight" else np.zeros(256)
    return lut_from(np.where(inside, 255, background))


@register_lut("bitplane", gray_only=True)
def bitplane(_image, p):
    bit = 1 << int(p["plane"])
    return lut_from(np.where(LEVELS.astype(np.int64) & bit, 255, 0))
