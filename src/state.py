"""Shared application state with Qt signals (observer pattern).

Workspaces never reach into each other: they read and change the session
through ``AppState`` and react to its signals. The Qt-free ``ImageDocument``
still owns the images and the history; this class only adds notifications and
the cross-workspace settings (region of interest, scale, golden reference).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from analysis import AnalysisSettings, Calibration
from document import ImageDocument, Region, region_from_roi
from engine import Roi, clip_roi, load_image
from i18n import translate
from inspection import InspectionSettings
from jobs import JobRunner


class AppState(QObject):
    image_changed = Signal()          # opened, closed, committed, undone … (the current image object changed)
    roi_changed = Signal()
    calibration_changed = Signal()
    settings_changed = Signal()       # measurement or inspection settings replaced (e.g. by a solution)
    reference_changed = Signal()
    preferences_changed = Signal()    # language or theme
    status = Signal(str, object, object)   # template, info dict, values dict

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.document = ImageDocument()
        self.jobs = JobRunner(self)
        self.roi: Roi | None = None
        self.roi_shape: tuple[int, int] | None = None
        self.calibration = Calibration()
        self.analysis = AnalysisSettings()
        self.inspection = InspectionSettings()
        self.reference: np.ndarray | None = None
        self.reference_name = ""
        self.language = "en"
        self.theme = "dark"

    # ------------------------------------------------------------------ helpers
    def t(self, text: str) -> str:
        return translate(text, self.language)

    def notify(self, template: str, info: dict[str, Any] | None = None, **values) -> None:
        self.status.emit(template, info or {}, values)

    @property
    def original(self) -> np.ndarray | None:
        return self.document.original

    @property
    def current(self) -> np.ndarray | None:
        return self.document.current

    @property
    def path(self) -> Path | None:
        return self.document.path

    @property
    def has_image(self) -> bool:
        return self.document.original is not None

    # ------------------------------------------------------------------ document
    def open_path(self, path: str | Path) -> None:
        """Load an image (raises ValueError with a translatable message on failure)."""
        self.open_image(load_image(path), path)

    def open_image(self, image: np.ndarray, path: str | Path | None = None) -> None:
        self.document.open(image, path)
        self._clear_roi()
        self.image_changed.emit()

    def close(self) -> None:
        self.document.close()
        self._clear_roi()
        self.image_changed.emit()

    def commit(self, key: str, params: dict, image: np.ndarray, info: dict | None = None,
               region: Region | None = None) -> None:
        self.document.commit(key, params, image, info, region)
        self._after_history_move()

    def undo(self) -> bool:
        return self._move(self.document.undo())

    def redo(self) -> bool:
        return self._move(self.document.redo())

    def jump(self, index: int) -> bool:
        return self._move(self.document.jump(index))

    def reset(self) -> None:
        self.document.reset()
        self._after_history_move()

    def _move(self, moved: bool) -> bool:
        if moved:
            self._after_history_move()
        return moved

    def _after_history_move(self) -> None:
        if self.roi is not None and (self.current is None or self.roi_shape != self.current.shape[:2]):
            self._clear_roi()
            self.roi_changed.emit()
        self.image_changed.emit()

    # ------------------------------------------------------------------ region of interest
    def set_roi(self, roi: Roi | None) -> None:
        current = self.current
        self.roi = clip_roi(roi, current.shape) if current is not None else None
        self.roi_shape = current.shape[:2] if self.roi else None
        self.roi_changed.emit()

    def clear_roi(self) -> None:
        if self.roi is not None:
            self._clear_roi()
            self.roi_changed.emit()

    def _clear_roi(self) -> None:
        self.roi, self.roi_shape = None, None

    def roi_for(self, shape) -> Roi | None:
        """The region if it belongs to an image of ``shape`` (else None)."""
        return self.roi if self.roi is not None and self.roi_shape == tuple(shape[:2]) else None

    def region_for(self, shape) -> Region | None:
        roi = self.roi_for(shape)
        return region_from_roi(roi, shape) if roi else None

    # ------------------------------------------------------------------ settings shared by workspaces
    def set_calibration(self, calibration: Calibration) -> None:
        self.calibration = calibration
        self.calibration_changed.emit()

    def set_settings(self, analysis: AnalysisSettings | None = None, inspection: InspectionSettings | None = None) -> None:
        """Replace measurement/inspection settings and tell the workspaces to show them."""
        self.analysis = analysis or self.analysis
        self.inspection = inspection or self.inspection
        self.settings_changed.emit()

    def set_reference(self, image: np.ndarray | None, name: str = "") -> None:
        self.reference, self.reference_name = image, name if image is not None else ""
        self.reference_changed.emit()

    def set_preferences(self, language: str | None = None, theme: str | None = None) -> None:
        self.language = language or self.language
        self.theme = theme or self.theme
        self.preferences_changed.emit()
