"""Dialog that runs ``batch.process_folder`` on a worker thread with progress and cancel."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from batch import FORMATS, BatchReport, InspectJob, MeasureJob, image_files, process_folder
from diagnostics import LOGGER
from document import RecipeStep
from i18n import translate
from report import ItemResult


class _Signals(QObject):
    progress = Signal(int, str)
    finished = Signal(object)


class _BatchWorker(QRunnable):
    def __init__(self, function):
        super().__init__()
        self.function = function
        self.signals = _Signals()

    def run(self):
        try:
            report = self.function(lambda index, path: self.signals.progress.emit(index, path.name))
        except Exception as exc:
            LOGGER.exception("Batch failed")
            report = BatchReport(items=[ItemResult(Path("."), error=str(exc))])
        self.signals.finished.emit(report)


class BatchDialog(QDialog):
    """Choose folders, what to do with each image, and run the batch."""

    def __init__(self, parent: QWidget, steps: list[RecipeStep], language: str, start_folder: Path,
                 measure_job: MeasureJob | None = None, inspect_job: InspectJob | None = None):
        super().__init__(parent)
        self.steps, self.language = steps, language
        self.measure_job, self.inspect_job = measure_job, inspect_job
        self.cancel_event = Event()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.running = False
        self.report: BatchReport | None = None
        self.setWindowTitle(self.t("Batch process"))
        self.setMinimumWidth(600)
        layout = QVBoxLayout(self)
        intro = self.t("Apply {count} recipe steps to every image in a folder. Originals are never modified.").format(count=len(steps))
        summary = QLabel(intro)
        summary.setWordWrap(True)
        layout.addWidget(summary)
        form = QFormLayout()
        self.input_edit, input_row = self._folder_row(start_folder)
        self.output_edit, output_row = self._folder_row(start_folder / "prismovex_output")
        form.addRow(self.t("Input folder"), input_row)
        form.addRow(self.t("Output folder"), output_row)
        self.format_combo = QComboBox()
        for label, extension in FORMATS:
            self.format_combo.addItem(self.t(label), extension)
        form.addRow(self.t("Format"), self.format_combo)
        self.suffix_edit = QLineEdit("_processed")
        form.addRow(self.t("File name suffix"), self.suffix_edit)
        layout.addLayout(form)
        self.save_check = QCheckBox(self.t("Save processed images"))
        self.save_check.setChecked(bool(steps))
        self.measure_check = QCheckBox(self.t("Measure objects (current Measure settings)"))
        self.measure_check.setEnabled(measure_job is not None)
        self.inspect_check = QCheckBox(self.t("Inspect against the reference (current Inspect settings)"))
        self.inspect_check.setEnabled(inspect_job is not None)
        if inspect_job is None:
            self.inspect_check.setToolTip(self.t("Load a reference image in the Inspect tab first."))
        self.report_check = QCheckBox(self.t("Write a report (summary.csv, objects.csv, report.html)"))
        self.report_check.setChecked(True)
        for box in (self.save_check, self.measure_check, self.inspect_check, self.report_check):
            layout.addWidget(box)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox()
        self.open_report_button = self.buttons.addButton(self.t("Open report"), QDialogButtonBox.ActionRole)
        self.open_report_button.setVisible(False)
        self.open_report_button.clicked.connect(self.open_report)
        self.start_button = self.buttons.addButton(self.t("Start"), QDialogButtonBox.AcceptRole)
        self.close_button = self.buttons.addButton(self.t("Done"), QDialogButtonBox.RejectRole)
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        self.close_button.clicked.connect(self.close_or_cancel)
        layout.addWidget(self.buttons)

    def t(self, text: str) -> str:
        return translate(text, self.language)

    def _folder_row(self, folder: Path):
        row = QWidget()
        box = QHBoxLayout(row)
        box.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(str(folder))
        browse = QPushButton(self.t("Browse…"))
        browse.clicked.connect(lambda: self._browse(edit))
        box.addWidget(edit, 1)
        box.addWidget(browse)
        return edit, row

    def _browse(self, edit: QLineEdit):
        folder = QFileDialog.getExistingDirectory(self, self.t("Choose folder"), edit.text())
        if folder:
            edit.setText(folder)

    def start(self):
        source = Path(self.input_edit.text().strip())
        target = Path(self.output_edit.text().strip())
        if not source.is_dir():
            QMessageBox.warning(self, self.t("Batch process"), self.t("Choose an existing input folder."))
            return
        files = image_files(source)
        if not files:
            QMessageBox.warning(self, self.t("Batch process"), self.t("The input folder has no supported images."))
            return
        measure_job = self.measure_job if self.measure_check.isChecked() else None
        inspect_job = self.inspect_job if self.inspect_check.isChecked() else None
        save = self.save_check.isChecked()
        if not (save or measure_job or inspect_job):
            QMessageBox.warning(self, self.t("Batch process"), self.t("Choose at least one action for the images."))
            return
        self.running = True
        self.cancel_event.clear()
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.open_report_button.setVisible(False)
        self.start_button.setEnabled(False)
        self.close_button.setText(self.t("Cancel"))
        extension, suffix, write_report = self.format_combo.currentData(), self.suffix_edit.text(), self.report_check.isChecked()
        worker = _BatchWorker(lambda progress: process_folder(
            self.steps, files, target, extension, suffix, self.cancel_event, progress, measure_job, inspect_job,
            save, write_report, self.language))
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
        self.close_button.setText(self.t("Done"))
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
        self.open_report_button.setVisible(any(path.suffix == ".html" for path in report.report_files))

    def open_report(self):
        for path in self.report.report_files if self.report else []:
            if path.suffix == ".html":
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def close_or_cancel(self):
        if self.running:
            self.cancel_event.set()
            self.status.setText(self.t("Cancelling after the current image…"))
        else:
            self.reject()

    def reject(self):
        if self.running:
            self.cancel_event.set()
            self.pool.waitForDone()
        super().reject()
