"""Built-in solutions: ready workflows for the product's target sectors (Qt-free).

A solution names the workspace that does the job and bundles a recipe,
measurement or inspection settings and a generated sample, so a new user
reaches a meaningful result with one click ("Count cells", "Inspect a part",
"Flatten a document") — with the sample or with their own image.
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
    workspace: str = "edit"               # workspace that opens: edit, measure, inspect, document
    tool: str | None = None               # tool to select after loading (Edit)
    mode: str = ""                        # workspace mode, e.g. "game" or "check" in Find differences
    on_card: bool = True                  # shown on the welcome screen
    tags: tuple[str, ...] = field(default_factory=tuple)
    # "Try the sample" picks one of these at random (never the same twice in a row).
    # Each entry is (image, reference); the main ``sample`` is always one of them and
    # is the only one the solution's calibration belongs to. PUZZLE draws a new game.
    alternatives: tuple[tuple[str, str | None], ...] = ()

    def choices(self) -> tuple[tuple[str, str | None], ...]:
        return ((self.sample, self.reference),) + self.alternatives


PUZZLE = "puzzle"                        # a generated spot-the-difference pair (puzzles.py)


SOLUTIONS: tuple[Solution, ...] = (
    Solution(
        "count_cells", "Count and measure cells", "Life-science lab",
        "Split touching cells, count them and export area, diameter and shape in micrometres.",
        "cells.png", steps=(_step("median", kernel=3),),
        analysis=AnalysisSettings(source="Watershed split", min_area=80, exclude_border=True, split_level=0.6),
        calibration=Calibration(make_samples.CELL_UNITS_PER_PIXEL, "µm"), workspace="measure",
        alternatives=(("rice.png", None), ("rice2.jpg", None))),
    Solution(
        "spot_differences", "Find the differences", "Game · image comparison",
        "Two versions of a picture side by side: click every difference you spot. Counter, timer and hints; "
        "the same comparison checks parts for quality control.",
        "v2.jpg", inspection=InspectionSettings(), reference="v1.jpg", workspace="inspect", mode="game",
        alternatives=((PUZZLE, None), (PUZZLE, None), (PUZZLE, None))),
    Solution(
        "inspect_part", "Find differences from a good part", "Manufacturing QC",
        "Compare a photo with one of a flawless part: scratches, missing holes and stains are circled; "
        "optional PASS / FAIL rules for quality control.",
        "part_defect.png", inspection=InspectionSettings(decide=True), reference="part_golden.png", workspace="inspect",
        mode="check", on_card=False),
    Solution(
        "clean_document", "Flatten and clean a document", "Document digitization",
        "Find the page in a photo, straighten it to A4 and remove shadows for crisp, printable text.",
        "document_skewed.jpg", workspace="document", alternatives=(("document_photo.jpg", None),)),
    Solution(
        "explore", "Explore 64 tools", "Education and photography",
        "Every technique from basics to color processing with live preview, histograms and curves.",
        "color_scene.jpg", tool="gamma", alternatives=(("lena.png", None),)),
    Solution(
        "enhance_photo", "Enhance a low-contrast photo", "Photography",
        "Local contrast with CLAHE, a gentle gamma lift and unsharp masking.",
        "low_contrast.jpg", steps=(_step("clahe", clip=2.5), _step("gamma", gamma=0.85), _step("unsharp", sigma=1.5, amount=0.8)),
        on_card=False),
)
BY_SOLUTION = {solution.key: solution for solution in SOLUTIONS}
