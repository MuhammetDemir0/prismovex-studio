"""Image document state and reusable recipes. No Qt or file dialogs live here."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from engine import resolve_parameters, run_operation, validate_image

RECIPE_FORMAT = "prismovex.recipe"
RECIPE_VERSION = 1


@dataclass(frozen=True)
class HistoryStep:
    """One state of the result. ``key`` is None for the original image."""

    key: str | None
    params: dict[str, Any]
    image: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecipeStep:
    key: str
    params: dict[str, Any]


def _frozen(image: np.ndarray) -> np.ndarray:
    validate_image(image)
    image = np.ascontiguousarray(image.copy())
    image.flags.writeable = False
    return image


class ImageDocument:
    """Own the immutable original and a bounded, reversible result history."""

    def __init__(self, max_states: int = 15, max_bytes: int = 500_000_000):
        self.max_states = max_states
        self.max_bytes = max_bytes
        self.original: np.ndarray | None = None
        self.history: list[HistoryStep] = []
        self.cursor = 0
        self.path: Path | None = None
        # Steps pruned from the bounded history still belong to the recipe.
        self._pruned: list[RecipeStep] = []
        self._saved_cursor_token: object | None = None

    @property
    def current(self) -> np.ndarray | None:
        return self.history[self.cursor].image if self.history else None

    @property
    def current_step(self) -> HistoryStep | None:
        return self.history[self.cursor] if self.history else None

    @property
    def is_modified(self) -> bool:
        """True when the visible result differs from the original and was not exported."""
        if not self.history or self.cursor == 0:
            return False
        return self._saved_cursor_token is not self.history[self.cursor]

    def mark_saved(self) -> None:
        self._saved_cursor_token = self.history[self.cursor] if self.history else None

    def open(self, image: np.ndarray, path: str | Path | None = None) -> None:
        image = _frozen(image)
        self.original = image
        self.history = [HistoryStep(None, {}, image)]
        self.cursor = 0
        self.path = Path(path) if path is not None else None
        self._pruned = []
        self._saved_cursor_token = None

    def commit(self, key: str, params: dict[str, Any], image: np.ndarray, info: dict[str, Any] | None = None) -> None:
        if self.current is None:
            raise ValueError("Open an image before applying an operation.")
        step = HistoryStep(key, dict(params), _frozen(image), dict(info or {}))
        self.history = self.history[:self.cursor + 1]
        self.history.append(step)
        self.cursor = len(self.history) - 1
        memory = sum(item.image.nbytes for item in self.history)
        while len(self.history) > self.max_states or (memory > self.max_bytes and len(self.history) > 2):
            removed = self.history.pop(1)
            self._pruned.append(RecipeStep(removed.key, removed.params))
            memory -= removed.image.nbytes
            self.cursor -= 1

    def jump(self, index: int) -> bool:
        if not 0 <= index < len(self.history):
            return False
        self.cursor = index
        return True

    def undo(self) -> bool:
        return self.jump(self.cursor - 1) if self.cursor > 0 else False

    def redo(self) -> bool:
        return self.jump(self.cursor + 1) if self.cursor < len(self.history) - 1 else False

    def reset(self) -> None:
        if self.original is not None:
            self.history = [HistoryStep(None, {}, self.original)]
            self.cursor = 0
            self._pruned = []

    def close(self) -> None:
        self.original = None
        self.history = []
        self.cursor = 0
        self.path = None
        self._pruned = []
        self._saved_cursor_token = None

    def recipe(self) -> list[RecipeStep]:
        """Every operation from the original up to the current step, in order."""
        if self.cursor == 0:
            return []
        # Pruned steps happened between the original and history[1].
        return list(self._pruned) + [RecipeStep(step.key, step.params) for step in self.history[1:self.cursor + 1]]


# --------------------------------------------------------------------------- recipes

def recipe_to_json(steps: list[RecipeStep]) -> str:
    payload = {"format": RECIPE_FORMAT, "version": RECIPE_VERSION,
               "steps": [{"operation": step.key, "parameters": step.params} for step in steps]}
    return json.dumps(payload, indent=2, ensure_ascii=False)


def recipe_from_json(text: str) -> list[RecipeStep]:
    """Parse and validate a recipe; unknown operations or values are rejected."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("The recipe file is not valid JSON.") from exc
    if not isinstance(payload, dict) or payload.get("format") != RECIPE_FORMAT:
        raise ValueError("This file is not a Prismovex recipe.")
    if payload.get("version") != RECIPE_VERSION:
        raise ValueError("This recipe was made by an unsupported version.")
    raw_steps = payload.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("The recipe has no steps.")
    steps = []
    for raw in raw_steps:
        if not isinstance(raw, dict) or not isinstance(raw.get("parameters", {}), dict):
            raise ValueError("The recipe has an invalid step.")
        key = raw.get("operation")
        steps.append(RecipeStep(key, resolve_parameters(key, raw.get("parameters", {}))))
    return steps


def run_recipe(image: np.ndarray, steps: list[RecipeStep],
               progress: Callable[[int], bool] | None = None) -> list[tuple[RecipeStep, np.ndarray, dict]]:
    """Apply steps in order; ``progress(i)`` may return False to cancel."""
    original = image
    outputs = []
    current = image
    for index, step in enumerate(steps):
        if progress is not None and progress(index) is False:
            raise InterruptedError("Cancelled")
        result = run_operation(current, step.key, step.params, original=original)
        current = result.image
        outputs.append((step, current, result.info))
    return outputs
