"""Built-in solutions: ready workflows for the product's target sectors (Qt-free).

A solution bundles a recipe with measurement or inspection settings and a
generated sample, so a new user reaches a meaningful result with one click
("Count cells", "Inspect a part", "Clean a document"). The same recipes can be
applied to the user's own images or run as a batch.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from analysis import AnalysisSettings, Calibration
from document import RecipeStep
from engine import resolve_parameters
from inspection import InspectionSettings
import make_samples


def sample_folder() -> Path:
    """Samples ship inside the executable; from source they live in ../samples."""
    bundle = getattr(sys, "_MEIPASS", None)
    return Path(bundle) / "samples" if bundle else Path(__file__).resolve().parents[1] / "samples"


def sample_path(name: str) -> Path:
    return sample_folder() / name


def _step(key: str, **params) -> RecipeStep:
    return RecipeStep(key, resolve_parameters(key, params))


def _corner_params() -> dict[str, float]:
    params = {}
    for index, (fx, fy) in enumerate(make_samples.DOCUMENT_CORNERS, start=1):
        params[f"x{index}"], params[f"y{index}"] = round(fx * 100, 2), round(fy * 100, 2)
    return params


@dataclass(frozen=True)
class Solution:
    key: str
    title: str
    sector: str
    description: str
    sample: str
    steps: tuple[RecipeStep, ...] = ()
    analysis: AnalysisSettings | None = None
    calibration: Calibration | None = None
    inspection: InspectionSettings | None = None
    reference: str | None = None          # golden sample for inspection
    tab: str = "histogram"                # bottom tab to open: histogram, measure, inspect, quality
    view: str = "compare"
    tool: str | None = None               # tool to select after loading
    on_card: bool = True                  # shown on the welcome screen
    tags: tuple[str, ...] = field(default_factory=tuple)


SOLUTIONS: tuple[Solution, ...] = (
    Solution(
        "count_cells", "Count and measure cells", "Life-science lab",
        "Split touching cells, count them and export area, diameter and shape in micrometres.",
        "cells.png", steps=(_step("median", kernel=3),),
        analysis=AnalysisSettings(source="Watershed split", min_area=80, exclude_border=True, split_level=0.6),
        calibration=Calibration(make_samples.CELL_UNITS_PER_PIXEL, "µm"), tab="measure"),
    Solution(
        "inspect_part", "Inspect a machined part", "Manufacturing QC",
        "Align a new photo to the golden sample, find scratches and missing features, decide PASS or FAIL.",
        "part_defect.png", inspection=InspectionSettings(), reference="part_golden.png", tab="inspect"),
    Solution(
        "clean_document", "Flatten and clean a document", "Document digitization",
        "Correct the perspective of a photographed page to A4 and remove shadows for crisp, printable text.",
        "document_skewed.jpg",
        steps=(_step("perspective", output="A4 portrait", **_corner_params()), _step("document_clean")),
        view="split"),
    Solution(
        "explore", "Explore 64 tools", "Education and photography",
        "Every technique from basics to color processing with live preview, histograms and curves.",
        "color_scene.jpg", tab="histogram", tool="gamma"),
    Solution(
        "enhance_photo", "Enhance a low-contrast photo", "Photography",
        "Local contrast with CLAHE, a gentle gamma lift and unsharp masking.",
        "low_contrast.jpg", steps=(_step("clahe", clip=2.5), _step("gamma", gamma=0.85), _step("unsharp", sigma=1.5, amount=0.8)),
        tab="histogram", on_card=False),
)
BY_SOLUTION = {solution.key: solution for solution in SOLUTIONS}
