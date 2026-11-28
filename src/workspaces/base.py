"""The contract between the window shell and a workspace.

A workspace is one job (edit, measure, inspect, flatten a document, batch).
It owns its controls (left panel), an optional results drawer (below the
viewer) and the overlays it draws on the shared viewer. It talks to other
workspaces only through ``AppState``; the shell calls the hooks below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QMessageBox, QWidget

if TYPE_CHECKING:          # pragma: no cover
    from shell import MainWindow


class Workspace(QObject):
    key = ""
    title = ""
    glyph = ""
    tip = ""
    modes: tuple[str, ...] = ("compare", "split", "original", "result")
    default_mode = "compare"
    headings = ("Original", "Result")
    roi_enabled = True          # the ROI tool makes sense here
    full_page = False           # replaces the whole work area (Home, Batch)
    needs_image = True
    save_suffix = "_result"     # suggested file name: <photo>_result.png

    def __init__(self, host: "MainWindow"):
        super().__init__(host)
        self.host = host
        self.state = host.state
        self.viewer = host.viewer
        self.active = False
        self.controls: QWidget = self.build_controls()
        self.drawer: QWidget | None = self.build_drawer()

    # ------------------------------------------------------------------ building
    def build_controls(self) -> QWidget:
        raise NotImplementedError

    def build_drawer(self) -> QWidget | None:
        return None

    # ------------------------------------------------------------------ helpers
    def t(self, text: str) -> str:
        return self.state.t(text)

    def warn(self, title: str, message: str) -> None:
        QMessageBox.warning(self.host, self.t(title), self.t(message))

    def images(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """What the viewer shows on the left and on the right."""
        return self.state.original, self.state.current

    # ------------------------------------------------------------------ hooks called by the shell
    def activate(self) -> None:
        """The workspace became visible: draw overlays, start background work."""

    def deactivate(self) -> None:
        """Leaving: stop background work and remove every overlay this workspace drew."""

    def image_changed(self) -> None:
        """The session image changed (opened, closed, committed, undone). Called on every workspace."""

    def roi_changed(self) -> None:
        """The region of interest changed (every workspace)."""

    def settings_changed(self) -> None:
        """Shared settings (scale, measurement, inspection, reference) were replaced."""

    def redraw(self) -> None:
        """Draw this workspace's overlays again (after the viewer got new images)."""

    def retranslate(self) -> None:
        """Language changed."""

    def set_theme(self, theme: str) -> None:
        """Theme changed (charts paint their own colours)."""

    def point_clicked(self, name: str, fx: float, fy: float) -> None:
        """A click on an image in pan mode (fractions of that image)."""

    def line_drawn(self, name: str, x1: float, y1: float, x2: float, y2: float) -> None:
        """A line finished in line mode."""

    def apply(self) -> None:
        """Ctrl+Enter: the workspace's main action."""

    def unapplied(self) -> bool:
        """A visible result that is not in the history yet (asked before saving)."""
        return False

    def commit_visible(self, done) -> None:
        """Put the result shown on the right into the history, then call ``done(True)``.

        Save uses this so it always writes what the user sees. Workspaces that
        compute the full-resolution result in the background call ``done``
        later; ``done(False)`` means it failed or was cancelled.
        """
        done(True)

    def tool_cancelled(self) -> None:
        """Esc ended a drawing mode (line or region) this workspace may have started."""

    def discard(self) -> bool:
        """Esc: drop the unapplied result. True if something was discarded."""
        return False

    def busy(self) -> bool:
        return False
