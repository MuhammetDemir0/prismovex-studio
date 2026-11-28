"""Batch: repeat a recipe, a measurement or an inspection on a whole folder."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar,
    QPushButton, QVBoxLayout, QWidget,
)

from batch import FORMATS, BatchReport, InspectJob, MeasureJob, image_files, process_folder
from diagnostics import LOGGER
from document import recipe_from_json
from report import ItemResult
from widgets.common import StepHeader, column, scrolling
from workspaces.base import Workspace


class _Signals(QObject):
    progress = Signal(int, str)
    finished = Signal(object)


class _Worker(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self):
        try:
            report = self.function(lambda index, path: self.signals.progress.emit(index, path.name))
        except Exception as exc:  # the page reports it like a failed image
            LOGGER.exception("Batch failed")
            report = BatchReport(items=[ItemResult(Path("."), error=str(exc))])
        self.signals.finished.emit(report)


class BatchWorkspace(Workspace):
    key, title, glyph = "batch", "Batch", "≣"
    tip = "Repeat a job on every image in a folder"
    full_page = True
    needs_image = False
    roi_enabled = False

    def __init__(self, host):
        self.recipe_file_steps: list | None = None
        self.recipe_file_name = ""
        self.cancel_event = Event()
        self.running = False
        self.report: BatchReport | None = None
        super().__init__(host)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)

    # ================================================================== page
    def build_controls(self) -> QWidget:
        content, outer = column((24, 18, 24, 18), 8)
        page = QWidget()
        page.setMaximumWidth(760)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.heading = QLabel()
        self.heading.setObjectName("pageTitle")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("muted")
        self.subtitle.setWordWrap(True)
        layout.addWidget(self.heading)
        layout.addWidget(self.subtitle)

        self.step_images = StepHeader(1)
        layout.addWidget(self.step_images)
        self.input_edit, row = self._folder_row()
        self.input_edit.textChanged.connect(self._count_images)
        layout.addLayout(row)
        self.count_label = QLabel()
        self.count_label.setObjectName("muted")
        layout.addWidget(self.count_label)

        self.step_actions = StepHeader(2)
        layout.addWidget(self.step_actions)
        recipe_row = QHBoxLayout()
        self.recipe_label = QLabel()
        self.recipe_combo = QComboBox()
        self.recipe_combo.addItem("", "current")
        self.recipe_combo.addItem("", "file")
        self.recipe_combo.addItem("", "none")
        self.recipe_combo.activated.connect(self._recipe_chosen)
        recipe_row.addWidget(self.recipe_label)
        recipe_row.addWidget(self.recipe_combo, 1)
        layout.addLayout(recipe_row)
        self.save_check, self.measure_check, self.inspect_check = QCheckBox(), QCheckBox(), QCheckBox()
        for box in (self.save_check, self.measure_check, self.inspect_check):
            layout.addWidget(box)

        self.step_output = StepHeader(3)
        layout.addWidget(self.step_output)
        self.output_edit, row = self._folder_row()
        layout.addLayout(row)
        form = QFormLayout()
        self.format_combo = QComboBox()
        for label, extension in FORMATS:
            self.format_combo.addItem(label, extension)
        self.suffix_edit = QLineEdit("_processed")
        self.format_label, self.suffix_label = QLabel(), QLabel()
        form.addRow(self.format_label, self.format_combo)
        form.addRow(self.suffix_label, self.suffix_edit)
        layout.addLayout(form)
        self.report_check = QCheckBox()
        self.report_check.setChecked(True)
        layout.addWidget(self.report_check)

        layout.addSpacing(8)
        run_row = QHBoxLayout()
        self.start_button = QPushButton()
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setVisible(False)
        self.report_button = QPushButton()
        self.report_button.clicked.connect(self.open_report)
        self.report_button.setVisible(False)
        self.folder_button = QPushButton()
        self.folder_button.setObjectName("quiet")
        self.folder_button.clicked.connect(self.open_output)
        self.folder_button.setVisible(False)
        for button in (self.start_button, self.cancel_button, self.report_button, self.folder_button):
            run_row.addWidget(button)
        run_row.addStretch()
        layout.addLayout(run_row)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        layout.addStretch()
        holder = QHBoxLayout()
        holder.addWidget(page, 1)
        holder.addStretch(0)
        outer.addLayout(holder)
        outer.addStretch()
        return scrolling(content)

    def _folder_row(self):
        row = QHBoxLayout()
        edit = QLineEdit()
        browse = QPushButton()
        browse.setObjectName("quiet")
        browse.clicked.connect(lambda: self._browse(edit))
        row.addWidget(edit, 1)
        row.addWidget(browse)
        self._browse_buttons = getattr(self, "_browse_buttons", []) + [browse]
        return edit, row

    def _browse(self, edit: QLineEdit):
        folder = QFileDialog.getExistingDirectory(self.host, self.t("Choose folder"), edit.text() or str(Path.home()))
        if folder:
            edit.setText(folder)

    # ================================================================== state
    def current_steps(self) -> list:
        return self.state.document.recipe() if self.state.document.history else []

    def steps(self) -> list:
        choice = self.recipe_combo.currentData()
        if choice == "current":
            return self.current_steps()
        if choice == "file":
            return self.recipe_file_steps or []
        return []

    def _recipe_chosen(self, _index: int):
        if self.recipe_combo.currentData() == "file":
            folder = self.state.path.parent if self.state.path else Path.home()
            path, _ = QFileDialog.getOpenFileName(self.host, self.t("Apply recipe…"), str(folder), self.t("Recipe") + " (*.json)")
            if path:
                try:
                    self.recipe_file_steps = recipe_from_json(Path(path).read_text(encoding="utf-8"))
                    self.recipe_file_name = Path(path).name
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    QMessageBox.critical(self.host, self.t("Recipe"), self.t(str(exc)))
            if not self.recipe_file_steps:
                self.recipe_combo.setCurrentIndex(0 if self.current_steps() else 2)
        self.save_check.setChecked(bool(self.steps()))
        self.retranslate()

    def _count_images(self, *_args):
        folder = Path(self.input_edit.text().strip())
        count = len(image_files(folder)) if folder.is_dir() else 0
        self.count_label.setText(self.t("{count} images").format(count=count) if folder.is_dir() else self.t("Choose an existing input folder."))

    def activate(self):
        folder = self.state.path.parent if self.state.path else Path.home()
        if not self.input_edit.text():
            self.input_edit.setText(str(folder))
            self.output_edit.setText(str(folder / "prismovex_output"))
        if self.recipe_combo.currentData() == "current" and not self.current_steps():
            self.recipe_combo.setCurrentIndex(2)
        elif self.recipe_combo.currentData() == "none" and self.current_steps():
            self.recipe_combo.setCurrentIndex(0)
        self.save_check.setChecked(bool(self.steps()))
        self.inspect_check.setEnabled(self.state.reference is not None)
        if self.state.reference is None:
            self.inspect_check.setChecked(False)
        self._count_images()
        self.retranslate()

    # ================================================================== run
    def start(self):
        source, target = Path(self.input_edit.text().strip()), Path(self.output_edit.text().strip())
        if not source.is_dir():
            self.warn("Batch process", "Choose an existing input folder.")
            return
        files = image_files(source)
        if not files:
            self.warn("Batch process", "The input folder has no supported images.")
            return
        steps, save = self.steps(), self.save_check.isChecked()
        current = self.state.current
        region = self.state.region_for(current.shape) if current is not None else None
        measure_job = MeasureJob(self.state.analysis, self.state.calibration, region) if self.measure_check.isChecked() else None
        inspect_job = None
        if self.inspect_check.isChecked() and self.state.reference is not None:
            reference = self.state.reference
            inspect_job = InspectJob(reference, self.state.inspection, self.state.calibration,
                                     self.state.region_for(reference.shape), self.state.reference_name)
        if not ((save and steps) or measure_job or inspect_job):
            self.warn("Batch process", "Choose at least one action for the images.")
            return
        self.running = True
        self.cancel_event.clear()
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        for button in (self.report_button, self.folder_button):
            button.setVisible(False)
        self.start_button.setEnabled(False)
        self.cancel_button.setVisible(True)
        extension, suffix, write_report, language = (self.format_combo.currentData(), self.suffix_edit.text(),
                                                     self.report_check.isChecked(), self.state.language)
        self.output_folder = target
        worker = _Worker(lambda progress: process_folder(steps, files, target, extension, suffix, self.cancel_event, progress,
                                                         measure_job, inspect_job, save, write_report, language))
        worker.signals.progress.connect(self._progress)
        worker.signals.finished.connect(self._finished)
        self.pool.start(worker)

    def _progress(self, index: int, name: str):
        self.progress.setValue(index)
        self.status.setText(self.t("Processing {name}…").format(name=name))

    def _finished(self, report: BatchReport):
        self.running = False
        self.report = report
        self.progress.setValue(self.progress.maximum())
        self.start_button.setEnabled(True)
        self.cancel_button.setVisible(False)
        processed = sum(1 for item in report.items if item.ok)
        text = self.t("{processed} images processed, {failed} failed.").format(processed=processed, failed=len(report.failed))
        inspected = [item for item in report.items if item.inspection is not None]
        if inspected:
            passed = sum(1 for item in inspected if item.inspection.passed)
            text += " " + self.t("{passed} of {total} passed inspection.").format(passed=passed, total=len(inspected))
        if report.cancelled:
            text = self.t("Cancelled.") + " " + text
        if report.failed:
            text += "\n" + "\n".join(f"• {path.name}: {self.t(error)}" for path, error in report.failed[:5])
        self.status.setText(text)
        self.report_button.setVisible(any(path.suffix == ".html" for path in report.report_files))
        self.folder_button.setVisible(True)
        self.state.notify("Batch finished.")

    def cancel(self):
        if self.running:
            self.cancel_event.set()
            self.status.setText(self.t("Cancelling after the current image…"))

    def busy(self) -> bool:
        return self.running

    def wait(self):
        if self.running:
            self.cancel_event.set()
        self.pool.waitForDone()

    def open_report(self):
        for path in self.report.report_files if self.report else []:
            if path.suffix == ".html":
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_output(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(getattr(self, "output_folder", self.output_edit.text()))))

    # ================================================================== language
    def retranslate(self):
        t = self.t
        self.heading.setText(t("Batch processing"))
        self.subtitle.setText(t("Repeat a job on every image in a folder. Originals are never changed."))
        self.step_images.set_text(t("Images"), t("PNG, JPEG, BMP, TIFF and WebP files directly inside the folder."))
        self.step_actions.set_text(t("What to do"), t("Counting and comparing use the settings of the Measure and Find differences "
                                                      "workspaces, including the scale and the reference."))
        self.recipe_label.setText(t("Recipe"))
        count = len(self.current_steps())
        self.recipe_combo.setItemText(0, t("Current edits ({count} steps)").format(count=count))
        self.recipe_combo.setItemText(1, (t("Recipe file") + f": {self.recipe_file_name}") if self.recipe_file_name else t("Recipe file…"))
        self.recipe_combo.setItemText(2, t("No edits"))
        self.save_check.setText(t("Save processed images"))
        self.measure_check.setText(t("Measure objects"))
        self.inspect_check.setText(t("Find differences from the reference (PASS / FAIL)"))
        self.inspect_check.setToolTip("" if self.state.reference is not None else t("Load a reference in the Find differences workspace first."))
        self.step_output.set_text(t("Results"), t("Processed images and the report are written to this folder."))
        for index, (label, _extension) in enumerate(FORMATS):
            self.format_combo.setItemText(index, t(label))
        self.format_label.setText(t("Format"))
        self.suffix_label.setText(t("File name suffix"))
        self.report_check.setText(t("Write a report (summary.csv, objects.csv, report.html)"))
        self.start_button.setText(t("Start"))
        self.cancel_button.setText(t("Cancel"))
        self.report_button.setText(t("Open report"))
        self.folder_button.setText(t("Open folder"))
        for button in self._browse_buttons:
            button.setText(t("Browse…"))
        self._count_images()
