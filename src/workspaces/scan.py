"""Document: find the page in a photo, adjust its corners, flatten and clean it.

The page is detected automatically (``operations.document.detect_page``) and
its corners become draggable handles on the photo. Every drag updates a
flattened preview computed on a reduced copy; Apply runs the full-resolution
perspective correction (and the optional cleanup) and adds both steps to the
history, so the result can be saved, undone or reused as a recipe.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from engine import resolve_parameters, run_operation
from operations.document import corners_to_params, detect_page
from widgets.common import Debouncer, StepHeader, column, scrolling
from workspaces.base import Workspace

PREVIEW_SIZE = 1400                    # longest side of the copy used for the live preview
OUTPUTS = ("A4 portrait", "A4 landscape", "Measured")
CLEANUPS = (("Keep colors", None), ("Clean background (gray)", "Grayscale"), ("Black and white text", "Binary"))


def flatten(image: np.ndarray, params: dict, cleanup: str | None):
    """Worker thread: perspective correction, then the optional cleanup."""
    steps = [("perspective", resolve_parameters("perspective", params))]
    if cleanup:
        steps.append(("document_clean", resolve_parameters("document_clean", {"mode": cleanup})))
    outputs = []
    for key, values in steps:
        result = run_operation(image, key, values)
        outputs.append((key, values, result.image, result.info))
        image = result.image
    return outputs


def reduced(image: np.ndarray) -> np.ndarray:
    scale = PREVIEW_SIZE / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


class DocumentWorkspace(Workspace):
    key, title, glyph = "document", "Document", "▤"
    tip = "Straighten a photographed page to A4 and clean it"
    modes = ("compare", "original", "result")
    default_mode = "compare"
    headings = ("Photo", "Flattened page")
    roi_enabled = False
    save_suffix = "_page"

    def __init__(self, host):
        self.detection = None
        self.detected_for = None          # the image the handles belong to
        self.preview: np.ndarray | None = None
        self.preview_for = None
        self.small: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
        self.applied_image = None
        self.committing = False
        self.after_apply: list = []       # commit_visible callbacks waiting for the full-resolution page
        self.edited = False               # the user moved a corner away from the detected position
        super().__init__(host)
        self.debounce = Debouncer(self, 60, self.run_preview, throttle=True)   # follows a corner while it is dragged
        self.viewer.quad.changed.connect(self._corners_moved)
        self.viewer.quad.released.connect(self._corners_released)

    # ================================================================== controls
    def build_controls(self) -> QWidget:
        content, layout = column()
        self.step_page = StepHeader(1)
        layout.addWidget(self.step_page)
        self.page_status = QLabel()
        self.page_status.setWordWrap(True)
        layout.addWidget(self.page_status)
        row = QHBoxLayout()
        self.detect_button = QPushButton()
        self.detect_button.clicked.connect(lambda: self.detect(force=True))
        self.whole_button = QPushButton()
        self.whole_button.setObjectName("quiet")
        self.whole_button.clicked.connect(self.use_whole_image)
        row.addWidget(self.detect_button, 1)
        row.addWidget(self.whole_button, 1)
        layout.addLayout(row)

        self.step_output = StepHeader(2)
        layout.addWidget(self.step_output)
        self.output = QComboBox()
        for value in OUTPUTS:
            self.output.addItem(value, value)
        self.output.currentIndexChanged.connect(self.queue_preview)
        layout.addWidget(self.output)

        self.step_cleanup = StepHeader(3)
        layout.addWidget(self.step_cleanup)
        self.cleanup = QComboBox()
        for label, value in CLEANUPS:
            self.cleanup.addItem(label, value)
        self.cleanup.setCurrentIndex(1)
        self.cleanup.currentIndexChanged.connect(self.queue_preview)
        layout.addWidget(self.cleanup)
        layout.addSpacing(10)
        self.apply_button = QPushButton()
        self.apply_button.setObjectName("primary")
        self.apply_button.clicked.connect(self.apply)
        layout.addWidget(self.apply_button)
        self.done_label = QLabel()
        self.done_label.setObjectName("success")
        self.done_label.setWordWrap(True)
        layout.addWidget(self.done_label)
        self.again_button = QPushButton()
        self.again_button.setObjectName("quiet")
        self.again_button.clicked.connect(self.adjust_again)
        layout.addWidget(self.again_button)
        layout.addStretch()
        return scrolling(content)

    # ================================================================== state helpers
    @property
    def applied(self) -> bool:
        return self.applied_image is not None and self.applied_image is self.state.current

    def params(self) -> dict:
        image = self.state.current
        corners = self.viewer.quad.corners() if self.viewer.quad.active else self.detection.corners
        params = corners_to_params(corners, image.shape[1], image.shape[0])
        params["output"] = self.output.currentData()
        return params

    def images(self):
        if self.applied:
            history = self.state.document.history
            before = history[max(0, self.state.document.cursor - len(self._applied_steps))].image
            return before, self.state.current
        return self.state.current, self.preview

    # ================================================================== shell hooks
    def activate(self):
        if self.state.current is not None and not self.applied:
            self.detect()
        self.refresh_panel()

    def deactivate(self):
        for lane in ("detect", "document", "document-apply"):
            self.state.jobs.cancel(lane)
        self._finish_apply(False)
        self.debounce.stop()
        self.viewer.quad.clear()
        self.viewer.set_updating(False)

    def image_changed(self):
        if self.committing:
            return
        self.preview, self.preview_for = None, None
        if self.state.current is not self.detected_for:
            self.detection, self.detected_for = None, None
            self.viewer.quad.clear()
        if self.active and self.state.current is not None and not self.applied:
            self.detect()
        self.refresh_panel()

    def redraw(self):
        if self.applied or self.detection is None or self.state.current is None:
            self.viewer.quad.clear()
            return
        if not self.viewer.quad.active:
            self.viewer.quad.set_corners(self.detection.corners)

    def point_clicked(self, name, fx, fy):
        """A click on the photo moves the nearest corner there."""
        if name != "Original" or not self.viewer.quad.active or self.applied:
            return
        image = self.state.current
        point = np.array([fx * image.shape[1], fy * image.shape[0]], np.float32)
        corners = self.viewer.quad.corners()
        corners[int(np.argmin(np.linalg.norm(corners - point, axis=1)))] = point
        self.viewer.quad.set_corners(corners)
        self.edited = True
        self.run_preview()

    def unapplied(self) -> bool:
        """The right side shows (or is about to show) a flattened page that is not in the history."""
        image = self.state.current
        if image is None or self.applied:
            return False
        return self.preview is not None or self.detected_for is image or self.state.jobs.busy("detect")

    def busy(self) -> bool:
        return self.state.jobs.busy("document-apply")

    # ================================================================== detection
    def detect(self, force: bool = False):
        image = self.state.current
        if image is None or (not force and self.detected_for is image):
            return
        self.page_status.setText(self.t("Looking for the page…"))
        self.page_status.setObjectName("muted")
        self._repolish(self.page_status)
        self.state.jobs.submit("detect", lambda: detect_page(image), lambda result, error: self._detected(image, result, error))

    def _detected(self, image, detection, error):
        if image is not self.state.current or error:
            if error:
                self.state.notify("Preview: {error}", error=error)
                self._finish_apply(False)
            return
        self.detection, self.detected_for, self.edited = detection, image, False
        self.viewer.quad.set_corners(detection.corners)
        if detection.found and self.output.currentData() != "Measured":
            # Pick A4 portrait or landscape from the page's own proportions.
            c = detection.corners
            across = np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
            down = np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])
            self.output.blockSignals(True)
            self.output.setCurrentIndex(OUTPUTS.index("A4 landscape" if across > 1.1 * down else "A4 portrait"))
            self.output.blockSignals(False)
        self.refresh_panel()
        self.run_preview()
        if self.after_apply:
            self.apply()

    def use_whole_image(self):
        image = self.state.current
        if image is None:
            return
        h, w = image.shape[:2]
        self.viewer.quad.set_corners([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        self.edited = True
        self.run_preview()

    # ================================================================== preview
    def _corners_moved(self):
        if self.active:
            self.queue_preview()

    def _corners_released(self):
        if self.active:
            self.edited = True
            self.run_preview()

    def queue_preview(self, *_args):
        if self.active and self.detected_for is not None and not self.applied:
            self.viewer.set_updating(True)
            self.debounce()

    def run_preview(self):
        image = self.state.current
        if image is None or self.detected_for is not image or not self.viewer.quad.active:
            return
        self.debounce.stop()
        if self.small[0] is not image:
            self.small = (image, reduced(image))
        small, params, cleanup = self.small[1], self.params(), self.cleanup.currentData()
        self.viewer.set_updating(True)
        self.state.jobs.submit("document", lambda: flatten(small, params, cleanup),
                               lambda outputs, error: self._previewed(image, outputs, error))

    def _previewed(self, image, outputs, error):
        self.viewer.set_updating(False)
        if image is not self.state.current or self.applied:
            return
        if error:
            self.preview = None
            self.state.notify("Preview: {error}", error=error)
        else:
            self.preview, self.preview_for = outputs[-1][2], image
        self.host.refresh_views()
        self.refresh_panel()

    # ================================================================== apply
    _applied_steps: tuple = ()

    def apply(self):
        image = self.state.current
        if image is None or self.applied or self.detected_for is not image or self.busy():
            self._finish_apply(self.applied)
            return
        params, cleanup = self.params(), self.cleanup.currentData()
        self.apply_button.setEnabled(False)
        self.state.notify("Flattening the page…")
        self.state.jobs.submit("document-apply", lambda: flatten(image, params, cleanup),
                               lambda outputs, error: self._applied(image, outputs, error))

    def commit_visible(self, done):
        """Save writes the flattened page: run the full-resolution flatten first if needed."""
        if not self.unapplied():
            done(True)
            return
        self.after_apply.append(done)
        if not self.busy() and not self.state.jobs.busy("detect"):
            self.apply()                  # otherwise _detected or _applied continues

    def _finish_apply(self, ok: bool):
        callbacks, self.after_apply = self.after_apply, []
        for callback in callbacks:
            callback(ok)

    def _applied(self, image, outputs, error):
        self.refresh_panel()
        if error:
            self.warn("Operation failed", error)
            self._finish_apply(False)
            return
        if image is not self.state.current:
            self._finish_apply(False)
            return
        self.committing = True
        try:
            for key, values, result, info in outputs:
                if key == "perspective":
                    # Detected corners are stored as "find automatically", so a recipe saved
                    # from here flattens every photo of a batch with its own corners.
                    values = {**values, "auto": not self.edited and self.detection is not None and self.detection.found}
                self.state.commit(key, values, result, info)
        finally:
            self.committing = False
        if self.viewer.quad.active and self.detection is not None:
            self.detection = type(self.detection)(self.viewer.quad.corners(), self.detection.found,
                                                  self.detection.touches_edge, self.detection.confidence)
        self.applied_image, self._applied_steps = self.state.current, tuple(outputs)
        self.preview = None
        self.viewer.quad.clear()
        self.viewer.set_mode("result")
        self.host.refresh_views()
        self.refresh_panel()
        page = self.state.current
        self.state.notify("Page flattened · {w} × {h} px. Save it, or open the next photo.", w=page.shape[1], h=page.shape[0])
        self._finish_apply(True)

    def adjust_again(self):
        """Step back to the photo before the flatten, with the same corners."""
        if self.applied:
            target = self.state.document.cursor - len(self._applied_steps)
            corners = self.detection.corners if self.detection is not None else None
            self.applied_image = None
            self.state.jump(max(0, target))
            self.viewer.set_mode("compare")
            if corners is not None and self.state.current is self.detected_for:
                self.viewer.quad.set_corners(corners)
                self.run_preview()

    def discard(self) -> bool:
        return False

    # ================================================================== panel
    def refresh_panel(self):
        has_image = self.state.current is not None
        applied = self.applied
        for widget in (self.step_page, self.page_status, self.detect_button, self.whole_button, self.step_output,
                       self.output, self.step_cleanup, self.cleanup, self.apply_button):
            widget.setVisible(not applied)
        self.done_label.setVisible(applied)
        self.again_button.setVisible(applied)
        ready = has_image and self.detected_for is self.state.current and not self.busy()
        self.apply_button.setEnabled(ready)
        self.detect_button.setEnabled(has_image)
        self.whole_button.setEnabled(ready)
        detection = self.detection if self.detected_for is self.state.current else None
        if not has_image:
            text, style = self.t("Open a photo of a page."), "muted"
        elif detection is None:
            text, style = self.t("Looking for the page…"), "muted"
        elif not detection.found:
            text, style = self.t("No page found. Drag the corners to the page edges."), "warning"
        elif detection.touches_edge:
            text, style = self.t("Part of the page is outside the photo. Check the corners."), "warning"
        else:
            text, style = self.t("Page found. Drag a corner to fine-tune it."), "success"
        if not applied:
            self.page_status.setText(text)
            self.page_status.setObjectName(style)
            self._repolish(self.page_status)

    @staticmethod
    def _repolish(widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def retranslate(self):
        t = self.t
        self.step_page.set_text(t("Page"), t("The page is found automatically. Drag the round handles, or click the photo "
                                             "to move the nearest corner."))
        self.detect_button.setText(t("Find again"))
        self.whole_button.setText(t("Whole image"))
        self.whole_button.setToolTip(t("Use the whole photo (for scans that are already straight)"))
        self.step_output.set_text(t("Output"), t("A4 keeps the paper proportions; Measured keeps the page's own shape."))
        for index, value in enumerate(OUTPUTS):
            self.output.setItemText(index, t(value))
        self.step_cleanup.set_text(t("Cleanup"), t("Removes shadows and uneven light. Black and white gives the crispest text."))
        for index, (label, _value) in enumerate(CLEANUPS):
            self.cleanup.setItemText(index, t(label))
        self.apply_button.setText(t("Flatten page"))
        self.apply_button.setToolTip("Ctrl+Enter")
        self.done_label.setText(t("Page flattened. Save it, or open the next photo."))
        self.again_button.setText(t("← Adjust the corners again"))
        self.refresh_panel()
