"""Batch processing: apply a recipe to every image in a folder."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from diagnostics import LOGGER
from document import RecipeStep, run_recipe
from engine import OPEN_EXTENSIONS, load_image, save_image
from i18n import translate

FORMATS = (("Same as input", None), ("PNG", ".png"), ("JPEG", ".jpg"), ("TIFF", ".tif"), ("WebP", ".webp"))


@dataclass
class BatchReport:
    written: list[Path] = field(default_factory=list)
    failed: list[tuple[Path, str]] = field(default_factory=list)
    cancelled: bool = False


def image_files(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in OPEN_EXTENSIONS)


def output_path(source: Path, output_folder: Path, extension: str | None, suffix: str) -> Path:
    return output_folder / f"{source.stem}{suffix}{extension or source.suffix.lower()}"


def process_folder(steps: list[RecipeStep], files: list[Path], output_folder: Path, extension: str | None,
                   suffix: str, cancel: Event | None = None, progress=None) -> BatchReport:
    """Qt-independent batch loop; one broken file never stops the batch."""
    report = BatchReport()
    output_folder.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(files):
        if cancel is not None and cancel.is_set():
            report.cancelled = True
            break
        if progress is not None:
            progress(index, source)
        try:
            image = load_image(source)
            result = run_recipe(image, steps)[-1][1]
            destination = output_path(source, output_folder, extension, suffix)
            if destination.resolve() == source.resolve():
                raise ValueError("Output would overwrite the input file.")
            if destination.suffix in (".jpg", ".jpeg") and result.ndim == 3 and result.shape[2] == 4:
                destination = destination.with_suffix(".png")
            save_image(destination, result)
            report.written.append(destination)
        except Exception as exc:  # report and continue with the next file
            LOGGER.warning("Batch item failed: %s (%s)", source, exc)
            report.failed.append((source, str(exc)))
    return report


class _Signals(QObject):
    progress = Signal(int, str)
    finished = Signal(object)


class _BatchWorker(QRunnable):
    def __init__(self, steps, files, output_folder, extension, suffix, cancel):
        super().__init__()
        self.args = (steps, files, output_folder, extension, suffix, cancel)
        self.signals = _Signals()

    def run(self):
        steps, files, output_folder, extension, suffix, cancel = self.args
        try:
            report = process_folder(steps, files, output_folder, extension, suffix, cancel,
                                    lambda index, path: self.signals.progress.emit(index, path.name))
        except Exception as exc:
            LOGGER.exception("Batch failed")
            report = BatchReport(failed=[(output_folder, str(exc))])
        self.signals.finished.emit(report)


class BatchDialog(QDialog):
    """Choose folders and run a recipe on every supported image inside one."""

    def __init__(self, parent: QWidget, steps: list[RecipeStep], language: str, start_folder: Path):
        super().__init__(parent)
        self.steps = steps
        self.language = language
        self.cancel_event = Event()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.running = False
        self.setWindowTitle(self.t("Batch process"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)
        summary = QLabel(self.t("Apply {count} recipe steps to every image in a folder. Originals are never modified.").format(count=len(steps)))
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
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox()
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
        self.running = True
        self.cancel_event.clear()
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.start_button.setEnabled(False)
        self.close_button.setText(self.t("Cancel"))
        worker = _BatchWorker(self.steps, files, target, self.format_combo.currentData(), self.suffix_edit.text(), self.cancel_event)
        worker.signals.progress.connect(self._progress)
        worker.signals.finished.connect(self._finished)
        self.pool.start(worker)

    def _progress(self, index: int, name: str):
        self.progress.setValue(index)
        self.status.setText(self.t("Processing {name}…").format(name=name))

    def _finished(self, report: BatchReport):
        self.running = False
        self.progress.setValue(self.progress.maximum())
        self.start_button.setEnabled(True)
        self.close_button.setText(self.t("Done"))
        text = self.t("{written} images written, {failed} failed.").format(written=len(report.written), failed=len(report.failed))
        if report.cancelled:
            text = self.t("Cancelled.") + " " + text
        if report.failed:
            text += "\n" + "\n".join(f"• {path.name}: {self.t(error)}" for path, error in report.failed[:5])
        self.status.setText(text)
        self.report = report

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
