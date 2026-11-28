"""Batch processing core: recipe, measurement and inspection over a folder (Qt-free).

The page lives in ``workspaces/batch.py``. One broken file never stops a batch;
every input yields an ``ItemResult`` and, when requested, the batch writes
``summary.csv``, ``objects.csv`` and ``report.html`` into the output folder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Callable

import numpy as np

from analysis import AnalysisSettings, Calibration, draw_overlay as draw_measurement, measure
from diagnostics import LOGGER
from document import Region, RecipeStep, roi_from_region, run_recipe
from engine import OPEN_EXTENSIONS, load_image, save_image
from inspection import InspectionSettings, draw_overlay as draw_inspection, inspect
from report import ItemResult, ReportContext, thumbnail_png, write_reports

FORMATS = (("Same as input", None), ("PNG", ".png"), ("JPEG", ".jpg"), ("TIFF", ".tif"), ("WebP", ".webp"))


@dataclass(frozen=True)
class MeasureJob:
    settings: AnalysisSettings
    calibration: Calibration
    region: Region | None = None


@dataclass(frozen=True)
class InspectJob:
    reference: np.ndarray
    settings: InspectionSettings
    calibration: Calibration
    region: Region | None = None
    reference_name: str = ""


@dataclass
class BatchReport:
    items: list[ItemResult] = field(default_factory=list)
    report_files: list[Path] = field(default_factory=list)
    cancelled: bool = False

    @property
    def written(self) -> list[Path]:
        return [item.output for item in self.items if item.output is not None]

    @property
    def failed(self) -> list[tuple[Path, str]]:
        return [(item.source, item.error) for item in self.items if item.error]


def image_files(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in OPEN_EXTENSIONS)


def output_path(source: Path, output_folder: Path, extension: str | None, suffix: str) -> Path:
    return output_folder / f"{source.stem}{suffix}{extension or source.suffix.lower()}"


def process_one(source: Path, steps: list[RecipeStep], output_folder: Path, extension: str | None, suffix: str,
                save: bool, measure_job: MeasureJob | None, inspect_job: InspectJob | None) -> ItemResult:
    item = ItemResult(source)
    image = load_image(source)
    result = run_recipe(image, steps)[-1][1] if steps else image
    if save:
        destination = output_path(source, output_folder, extension, suffix)
        if destination.resolve() == source.resolve():
            raise ValueError("Output would overwrite the input file.")
        if destination.suffix in (".jpg", ".jpeg") and result.ndim == 3 and result.shape[2] == 4:
            destination = destination.with_suffix(".png")
        save_image(destination, result)
        item.output = destination
    preview = result
    if measure_job is not None:
        item.measurement = measure(result, measure_job.settings, measure_job.calibration,
                                   roi_from_region(measure_job.region, result.shape), intensity=image)
        preview = draw_measurement(result, item.measurement)
    if inspect_job is not None:
        item.inspection = inspect(inspect_job.reference, result, inspect_job.settings, inspect_job.calibration,
                                  roi_from_region(inspect_job.region, inspect_job.reference.shape))
        preview = draw_inspection(preview, item.inspection)
    item.thumbnail = thumbnail_png(preview)
    return item


def process_folder(steps: list[RecipeStep], files: list[Path], output_folder: Path, extension: str | None,
                   suffix: str, cancel: Event | None = None, progress: Callable[[int, Path], None] | None = None,
                   measure_job: MeasureJob | None = None, inspect_job: InspectJob | None = None,
                   save_images: bool = True, write_report: bool = False, language: str = "en") -> BatchReport:
    """Run the batch; see the module docstring."""
    report = BatchReport()
    output_folder.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(files):
        if cancel is not None and cancel.is_set():
            report.cancelled = True
            break
        if progress is not None:
            progress(index, source)
        try:
            report.items.append(process_one(source, steps, output_folder, extension, suffix, save_images,
                                            measure_job, inspect_job))
        except Exception as exc:  # report and continue with the next file
            LOGGER.warning("Batch item failed: %s (%s)", source, exc)
            report.items.append(ItemResult(source, error=str(exc) or type(exc).__name__))
    if write_report and report.items:
        calibration = (measure_job.calibration if measure_job else inspect_job.calibration if inspect_job else Calibration())
        context = ReportContext(list(steps), calibration, measure_job is not None, inspect_job is not None,
                                inspect_job.reference_name if inspect_job else "", language)
        report.report_files = write_reports(output_folder, report.items, context)
    return report
