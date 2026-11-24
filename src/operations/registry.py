"""Handler registry that connects catalogue keys to processing functions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from operations.common import apply_lut, luminance


@dataclass(frozen=True)
class Context:
    """Read-only data a handler may combine with the current image."""

    original: np.ndarray | None = None


@dataclass(frozen=True)
class OperationResult:
    image: np.ndarray
    # Optional facts about the run: a translatable "message" template plus its values.
    info: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[np.ndarray, dict[str, Any], Context], "np.ndarray | OperationResult"]
LutBuilder = Callable[[np.ndarray, dict[str, Any]], np.ndarray]

HANDLERS: dict[str, Handler] = {}
# Point operations are defined by a 256-entry lookup table. The same table is
# what the UI draws as the transformation curve s = T(r).
LUTS: dict[str, LutBuilder] = {}


def register(key: str):
    def decorate(function: Handler) -> Handler:
        if key in HANDLERS:
            raise ValueError(f"Handler already registered: {key}")
        HANDLERS[key] = function
        return function
    return decorate


def register_lut(key: str, gray_only: bool = False):
    """Register a point operation from a function that builds its lookup table.

    ``gray_only`` operations work on luminance (e.g. bit planes); the others are
    applied to every color channel and keep transparency.
    """

    def decorate(builder: LutBuilder) -> LutBuilder:
        LUTS[key] = builder

        def handler(image: np.ndarray, params: dict[str, Any], _context: Context) -> np.ndarray:
            lut = builder(image, params)
            return cv2.LUT(luminance(image), lut) if gray_only else apply_lut(image, lut)

        register(key)(handler)
        return builder
    return decorate
