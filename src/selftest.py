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
    if failures:
        LOGGER.error("Self-test failed: %s", "; ".join(failures))
        return 1
    LOGGER.info("Self-test passed (%d operations, 5 codecs)", len(OPERATIONS))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_self_test())
