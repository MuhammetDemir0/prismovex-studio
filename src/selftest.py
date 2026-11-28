"""Headless self-test used by the release smoke test: ``DIP_Midterm.exe --self-test``.

It proves that the frozen bundle still contains every native piece the tools
need (OpenCV codecs, NumPy, every handler) after unused DLLs were excluded.
The exit code is 0 on success; details go to the application log.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from catalog import OPERATIONS
from diagnostics import LOGGER, setup_logging
from engine import load_image, run_operation, save_image


def _samples() -> list[np.ndarray]:
    yy, xx = np.mgrid[:96, :128]
    gray = ((xx * 2 + yy * 3) % 256).astype(np.uint8)
    gray[30:60, 40:90] = 255
    color = np.dstack((gray, 255 - gray, (xx * 2).astype(np.uint8)))
    rgba = np.dstack((color, np.full_like(gray, 200)))
    return [gray, color, rgba]


def run_self_test() -> int:
    setup_logging()
    failures = []
    for image in _samples():
        for op in OPERATIONS:
            try:
                run_operation(image, op.key, original=image)
            except Exception as exc:  # collect every failure, not only the first
                failures.append(f"{op.key}/{image.ndim}: {exc}")
    with tempfile.TemporaryDirectory() as folder:
        for extension in (".png", ".jpg", ".bmp", ".tif", ".webp"):
            try:
                path = Path(folder) / f"self_test{extension}"
                save_image(path, _samples()[1])
                if load_image(path).shape != _samples()[1].shape:
                    failures.append(f"codec {extension}: shape changed")
            except Exception as exc:
                failures.append(f"codec {extension}: {exc}")
        failures += _workflow_checks(Path(folder))
    if failures:
        LOGGER.error("Self-test failed: %s", "; ".join(failures))
        return 1
    LOGGER.info("Self-test passed (%d operations, 5 codecs, workflows)", len(OPERATIONS))
    return 0


def _workflow_checks(folder: Path) -> list[str]:
    """Measurement, inspection, metrics, reports and the bundled solution samples."""
    from analysis import measure
    from batch import InspectJob, MeasureJob, process_folder
    from inspection import inspect
    from metrics import quality
    from operations.document import detect_page
    from presets import SOLUTIONS, sample_path

    failures = []
    try:
        for solution in SOLUTIONS:
            image = load_image(sample_path(solution.sample))
            if solution.analysis is not None and not measure(image, solution.analysis, solution.calibration).objects:
                failures.append(f"{solution.key}: no objects measured")
            if solution.reference and inspect(load_image(sample_path(solution.reference)), image).passed:
                failures.append(f"{solution.key}: defective sample passed")
            if solution.workspace == "document" and not detect_page(image).found:
                failures.append(f"{solution.key}: page not found")
        gray = _samples()[0]
        quality(gray, gray)
        source = folder / "batch_in"
        source.mkdir()
        save_image(source / "a.png", gray)
        job = MeasureJob(SOLUTIONS[0].analysis, SOLUTIONS[0].calibration)
        reference = InspectJob(gray, SOLUTIONS[1].inspection, SOLUTIONS[0].calibration)
        report = process_folder([], [source / "a.png"], folder / "batch_out", None, "", measure_job=job,
                                inspect_job=reference, save_images=False, write_report=True)
        if len(report.report_files) != 3 or report.failed:
            failures.append(f"batch report: {report.failed or report.report_files}")
    except Exception as exc:
        failures.append(f"workflows: {exc}")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_self_test())
