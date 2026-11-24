"""Chapter 2: arithmetic and logical operations between images."""

from __future__ import annotations

import cv2
import numpy as np

from operations.common import binary_mask, join_alpha, match_operand, split_alpha
from operations.registry import register


def _operand(image: np.ndarray, context) -> np.ndarray:
    return context.original if context.original is not None else image


@register("arithmetic")
def arithmetic(image, p, context):
    color, alpha = split_alpha(image)
    a = color.astype(np.float32)
    operation = p["operation"]
    if p["operand"] == "Constant":
        if operation in ("Multiply", "Divide"):
            factor = float(p["factor"])
            mapped = a * factor if operation == "Multiply" else a / factor
        else:
            b = np.full_like(a, float(p["constant"]))
            mapped = _combine(a, b, operation, float(p["alpha"]))
    else:
        b = match_operand(_operand(image, context), image).astype(np.float32)
        mapped = _combine(a, b, operation, float(p["alpha"]))
    return join_alpha(np.clip(np.rint(mapped), 0, 255).astype(np.uint8), alpha)


def _combine(a: np.ndarray, b: np.ndarray, operation: str, alpha: float) -> np.ndarray:
    if operation == "Add":
        return a + b
    if operation == "Subtract":
        return a - b
    if operation == "Absolute difference":
        return np.abs(a - b)
    if operation == "Multiply":
        return a * b / 255.0          # normalized product keeps the 0-255 range
    if operation == "Divide":
        return a * 255.0 / np.maximum(b, 1.0)   # shading correction style g = f / h
    return alpha * a + (1.0 - alpha) * b        # Blend


@register("logical")
def logical(image, p, context):
    mask, _ = binary_mask(image)
    operation = p["operation"]
    if operation == "NOT":
        return cv2.bitwise_not(mask)
    other, _ = binary_mask(match_operand(_operand(image, context), mask))
    function = {"AND": cv2.bitwise_and, "OR": cv2.bitwise_or, "XOR": cv2.bitwise_xor}[operation]
    return function(mask, other)
