"""Golden-sample inspection: align a test image to a reference and find defects.

Used for visual quality control: a known-good ("golden") part is photographed
once; every production part is aligned to it, differences above a tolerance
become defect candidates, and simple rules decide PASS or FAIL.
Qt-independent so the same code serves the UI, batch runs and tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import cv2
import numpy as np

from analysis import Calibration
from engine import Roi, clip_roi
from operations.common import as_bgr, luminance

ALIGN_SIZE = 900          # longest side used for the alignment search


@dataclass(frozen=True)
class InspectionSettings:
    tolerance: int = 45            # gray-level difference that counts as a change
    min_defect_area: int = 25      # pixels; smaller differences are noise
    max_defects: int = 0           # allowed number of defects
    max_defect_area: int = 0       # pixels; 0 = any accepted defect may be large
    align: bool = True
    blur: int = 3                  # odd smoothing size before differencing
    decide: bool = False           # show a PASS / FAIL verdict (quality control); otherwise list the differences only

    def __post_init__(self):
        if not 1 <= self.tolerance <= 254 or self.min_defect_area < 1 or self.max_defects < 0 \
                or self.max_defect_area < 0 or self.blur < 1 or self.blur % 2 == 0:
            raise ValueError("A parameter is outside its allowed range.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InspectionSettings":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass(frozen=True)
class Defect:
    id: int
    x: int                 # bounding box in reference coordinates
    y: int
    width: int
    height: int
    area_px: int
    area: float            # calibrated
    mean_difference: float
    polygon: np.ndarray    # the box corners mapped into the test image (4×2 float)


@dataclass(frozen=True)
class InspectionResult:
    passed: bool
    defects: tuple[Defect, ...]
    difference: np.ndarray         # uint8, reference frame
    aligned: np.ndarray            # test image resampled into the reference frame
    matrix: np.ndarray             # 2×3 affine: reference coordinates → test coordinates
    alignment_score: float         # ECC correlation, 1 = perfect; NaN when not aligned
    aligned_ok: bool
    reasons: tuple[dict[str, Any], ...]   # translatable {"message": …} entries
    calibration: Calibration
    roi: Roi | None = None

    @property
    def largest_defect_px(self) -> int:
        return max((item.area_px for item in self.defects), default=0)


def align(reference: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Estimate the affine map from reference to test with ECC and resample the test.

    Returns (aligned test in the reference frame, 2×3 matrix, score, success).
    A different test size is first scaled to the reference size.
    """
    height, width = reference.shape[:2]
    scale_x, scale_y = test.shape[1] / width, test.shape[0] / height
    resized = test if (scale_x, scale_y) == (1.0, 1.0) else cv2.resize(test, (width, height), interpolation=cv2.INTER_AREA)
    factor = min(1.0, ALIGN_SIZE / max(height, width))
    small = (max(8, round(width * factor)), max(8, round(height * factor)))
    template = cv2.resize(luminance(reference), small, interpolation=cv2.INTER_AREA).astype(np.float32)
    moving = cv2.resize(luminance(resized), small, interpolation=cv2.INTER_AREA).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-6)
    try:
        score, warp = cv2.findTransformECC(template, moving, warp, cv2.MOTION_AFFINE, criteria, None, 5)
        ok = bool(np.isfinite(warp).all())
    except cv2.error:
        score, ok, warp = float("nan"), False, np.eye(2, 3, dtype=np.float32)
    warp = warp.astype(np.float64)
    warp[:, 2] /= factor                                  # translation back to full resolution
    aligned = cv2.warpAffine(resized, warp, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    # Map reference coordinates into the original (unscaled) test image.
    to_test = np.diag([scale_x, scale_y]) @ warp
    return aligned, to_test, float(score), ok


def difference_map(reference: np.ndarray, aligned: np.ndarray, blur: int) -> np.ndarray:
    """Largest per-channel absolute difference after light smoothing (catches color defects)."""
    a = cv2.GaussianBlur(as_bgr(reference), (blur, blur), 0) if blur > 1 else as_bgr(reference)
    b = cv2.GaussianBlur(as_bgr(aligned), (blur, blur), 0) if blur > 1 else as_bgr(aligned)
    return cv2.absdiff(a, b).max(axis=2)


def inspect(reference: np.ndarray, test: np.ndarray, settings: InspectionSettings | None = None,
            calibration: Calibration | None = None, roi: Roi | None = None) -> InspectionResult:
    """Compare ``test`` with the golden ``reference``; ``roi`` is in reference coordinates."""
    settings = settings or InspectionSettings()
    calibration = calibration or Calibration()
    if settings.align:
        aligned, matrix, score, ok = align(reference, test)
    else:
        aligned = test if test.shape[:2] == reference.shape[:2] else cv2.resize(test, reference.shape[1::-1], interpolation=cv2.INTER_AREA)
        matrix = np.diag([test.shape[1] / reference.shape[1], test.shape[0] / reference.shape[0]]) @ np.eye(2, 3)
        score, ok = float("nan"), True
    difference = difference_map(reference, aligned, settings.blur)
    mask = (difference > settings.tolerance).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    region = clip_roi(roi, reference.shape)
    if region is not None:
        x, y, w, h = region
        inside = np.zeros_like(mask)
        inside[y:y + h, x:x + w] = 255
        mask &= inside
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # Mean difference of every component in one pass (a mask per defect would
    # scan the whole image once per defect).
    sums = np.bincount(labels.ravel(), weights=difference.ravel(), minlength=count)
    defects = []
    for label in sorted(range(1, count), key=lambda item: -stats[item, cv2.CC_STAT_AREA]):
        x, y, w, h, area = (int(value) for value in stats[label])
        if area < settings.min_defect_area:
            continue
        corners = np.array([[x, y, 1], [x + w, y, 1], [x + w, y + h, 1], [x, y + h, 1]], np.float64)
        defects.append(Defect(len(defects) + 1, x, y, w, h, area, calibration.area(area),
                              float(sums[label] / area), corners @ matrix.T))
    reasons: list[dict[str, Any]] = []
    rule_failed = False
    if not ok:
        reasons.append({"message": "Alignment failed; images were compared without alignment."})
    if len(defects) > settings.max_defects:
        rule_failed = True
        reasons.append({"message": "{count} differences found; at most {limit} allowed.", "count": len(defects), "limit": settings.max_defects})
    largest = max((item.area_px for item in defects), default=0)
    if settings.max_defect_area and largest > settings.max_defect_area:
        rule_failed = True
        reasons.append({"message": "Largest difference is {area} px; the limit is {limit} px.", "area": largest, "limit": settings.max_defect_area})
    # An unaligned comparison is not trustworthy, so it can never PASS.
    passed = ok and not rule_failed
    return InspectionResult(passed, tuple(defects), difference, aligned, matrix, score, ok, tuple(reasons), calibration, region)


def heatmap(result: InspectionResult) -> np.ndarray:
    """Difference map as a false-color image with defect boxes (reference frame)."""
    scaled = cv2.convertScaleAbs(result.difference, alpha=255.0 / max(1, int(result.difference.max())))
    out = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)
    for defect in result.defects:
        cv2.rectangle(out, (defect.x, defect.y), (defect.x + defect.width, defect.y + defect.height), (255, 255, 255), 2)
    return out


def draw_overlay(test: np.ndarray, result: InspectionResult) -> np.ndarray:
    """Test image with defect outlines and the verdict banner (for reports)."""
    out = as_bgr(test)
    thickness = max(2, min(out.shape[:2]) // 300)
    for defect in result.defects:
        polygon = np.round(defect.polygon).astype(np.int32)
        cv2.polylines(out, [polygon], True, (40, 40, 255), thickness, cv2.LINE_AA)
        cv2.putText(out, str(defect.id), tuple(int(v) for v in polygon[0] - [0, 6]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * thickness, (40, 40, 255), thickness, cv2.LINE_AA)
    label = "PASS" if result.passed else "FAIL"
    color = (60, 170, 60) if result.passed else (40, 40, 220)
    size = 0.9 * thickness
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, size, thickness)
    cv2.rectangle(out, (8, 8), (24 + text_w, 24 + text_h), color, -1)
    cv2.putText(out, label, (16, 16 + text_h), cv2.FONT_HERSHEY_DUPLEX, size, (255, 255, 255), thickness, cv2.LINE_AA)
    return out


# ============================================================================ spot-the-difference game

@dataclass(frozen=True)
class Spot:
    """One difference as a player sees it: nearby pieces of one change merged (reference coordinates)."""

    x: int
    y: int
    width: int
    height: int
    area_px: int

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.width / 2, self.y + self.height / 2

    @property
    def radius(self) -> float:
        return max(self.width, self.height) / 2


def group_differences(result: InspectionResult, gap: float | None = None) -> tuple[Spot, ...]:
    """Merge differences that lie within ``gap`` pixels of each other into spots.

    A changed object usually produces several pieces (outline, fill, shadow);
    a player counts it once. ``gap`` defaults to 2 % of the image diagonal.
    """
    defects = list(result.defects)
    if not defects:
        return ()
    height, width = result.difference.shape[:2]
    gap = max(6.0, 0.02 * float(np.hypot(width, height))) if gap is None else gap
    parent = list(range(len(defects)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, a in enumerate(defects):
        for j in range(i + 1, len(defects)):
            b = defects[j]
            if (a.x - gap <= b.x + b.width and b.x - gap <= a.x + a.width
                    and a.y - gap <= b.y + b.height and b.y - gap <= a.y + a.height):
                parent[find(i)] = find(j)
    groups: dict[int, list[Defect]] = {}
    for index, defect in enumerate(defects):
        groups.setdefault(find(index), []).append(defect)
    spots = []
    for members in groups.values():
        x0 = min(item.x for item in members)
        y0 = min(item.y for item in members)
        x1 = max(item.x + item.width for item in members)
        y1 = max(item.y + item.height for item in members)
        spots.append(Spot(x0, y0, x1 - x0, y1 - y0, sum(item.area_px for item in members)))
    # Reading order (top to bottom, left to right) so numbering is stable.
    return tuple(sorted(spots, key=lambda spot: (round(spot.center[1] / max(gap * 4, 1)), spot.center[0])))


def to_test(result: InspectionResult, x: float, y: float) -> tuple[float, float]:
    """A reference point in the test image."""
    tx, ty = result.matrix @ np.array([x, y, 1.0])
    return float(tx), float(ty)


def to_reference(result: InspectionResult, x: float, y: float) -> tuple[float, float]:
    """A test-image point in the reference image (inverse of the alignment)."""
    full = np.vstack([result.matrix, [0.0, 0.0, 1.0]])
    rx, ry, _ = np.linalg.inv(full) @ np.array([x, y, 1.0])
    return float(rx), float(ry)


def test_scale(result: InspectionResult) -> float:
    """How much larger a reference length appears in the test image."""
    return float(np.sqrt(abs(np.linalg.det(result.matrix[:, :2]))))


def spot_at(spots: tuple[Spot, ...], x: float, y: float, tolerance: float) -> int | None:
    """Index of the spot a click at (x, y) (reference coordinates) hits, the nearest one if several."""
    best, best_distance = None, None
    for index, spot in enumerate(spots):
        dx = max(spot.x - x, 0.0, x - (spot.x + spot.width))
        dy = max(spot.y - y, 0.0, y - (spot.y + spot.height))
        distance = float(np.hypot(dx, dy))
        if distance <= tolerance and (best_distance is None or distance < best_distance):
            best, best_distance = index, distance
    return best
