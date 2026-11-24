"""Object measurement and counting ("analyze particles"), independent of Qt.

Typical use in labs (cells, particles, grains) and in quality control (holes,
parts, defects): segment the image into objects, measure each object in
calibrated units, summarize the population and export the table.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import cv2
import numpy as np

from engine import Roi, clip_roi
from operations.common import as_bgr, is_binary, label_palette, luminance
from operations.segmentation import watershed_markers

UNITS = ("px", "µm", "mm", "cm", "in")
SOURCES = ("Otsu", "Binary result", "Watershed split")
MAX_LABELS_DRAWN = 3000


# ============================================================================ settings

@dataclass(frozen=True)
class Calibration:
    """Physical size of one pixel. ``unit == "px"`` means uncalibrated."""

    units_per_pixel: float = 1.0
    unit: str = "px"

    def __post_init__(self):
        if self.unit not in UNITS:
            raise ValueError("Unknown unit.")
        if not math.isfinite(self.units_per_pixel) or self.units_per_pixel <= 0:
            raise ValueError("The scale must be a positive number.")

    @property
    def calibrated(self) -> bool:
        return self.unit != "px"

    @classmethod
    def from_line(cls, length_px: float, known_length: float, unit: str) -> "Calibration":
        if length_px <= 0 or known_length <= 0:
            raise ValueError("The scale must be a positive number.")
        return cls(known_length / length_px, unit)

    def length(self, pixels: float) -> float:
        return pixels * self.units_per_pixel

    def area(self, pixels: float) -> float:
        return pixels * self.units_per_pixel ** 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibration":
        return cls(float(data.get("units_per_pixel", 1.0)), str(data.get("unit", "px")))


@dataclass(frozen=True)
class AnalysisSettings:
    source: str = "Otsu"
    dark_objects: bool = False       # objects darker than the background
    min_area: int = 20               # pixels
    max_area: int = 0                # pixels; 0 = no upper limit
    exclude_border: bool = True
    split_level: float = 0.7         # watershed marker level (fraction of each blob's depth)

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError("Unknown object source.")
        if self.min_area < 0 or self.max_area < 0 or (self.max_area and self.max_area < self.min_area):
            raise ValueError("Invalid area limits.")
        if not 0.05 <= self.split_level <= 0.95:
            raise ValueError("A parameter is outside its allowed range.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisSettings":
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


# ============================================================================ results

@dataclass(frozen=True)
class ObjectMetrics:
    id: int
    area_px: int
    area: float
    perimeter: float
    circularity: float          # 4πA / P², 1 for a perfect disc
    equivalent_diameter: float
    aspect_ratio: float         # major / minor axis of the fitted ellipse
    centroid_x: float
    centroid_y: float
    x: int
    y: int
    width: int
    height: int
    mean_intensity: float


@dataclass(frozen=True)
class Measurement:
    objects: tuple[ObjectMetrics, ...]
    contours: tuple[np.ndarray, ...]          # one outline per object, image coordinates
    calibration: Calibration
    settings: AnalysisSettings
    analyzed_area_px: int
    roi: Roi | None = None
    notes: tuple[dict[str, Any], ...] = field(default_factory=tuple)   # {"message": template, ...}

    def summary(self) -> dict[str, float]:
        areas = np.array([item.area for item in self.objects], np.float64)
        diameters = np.array([item.equivalent_diameter for item in self.objects], np.float64)
        circularity = np.array([item.circularity for item in self.objects], np.float64)
        count = len(self.objects)
        analyzed = self.calibration.area(self.analyzed_area_px)
        return {
            "count": count,
            "total_area": float(areas.sum()) if count else 0.0,
            "mean_area": float(areas.mean()) if count else 0.0,
            "median_area": float(np.median(areas)) if count else 0.0,
            "std_area": float(areas.std()) if count else 0.0,
            "min_area": float(areas.min()) if count else 0.0,
            "max_area": float(areas.max()) if count else 0.0,
            "mean_diameter": float(diameters.mean()) if count else 0.0,
            "mean_circularity": float(circularity.mean()) if count else 0.0,
            "area_fraction": float(areas.sum() / analyzed * 100.0) if count and analyzed else 0.0,
        }

    def size_histogram(self, bins: int = 12) -> tuple[np.ndarray, np.ndarray]:
        diameters = np.array([item.equivalent_diameter for item in self.objects], np.float64)
        if not len(diameters):
            return np.zeros(bins, np.int64), np.linspace(0, 1, bins + 1)
        return np.histogram(diameters, bins=bins)


# ============================================================================ segmentation

def _crop(image: np.ndarray, roi: Roi | None) -> np.ndarray:
    if roi is None:
        return image
    x, y, w, h = roi
    return image[y:y + h, x:x + w]


def segment(image: np.ndarray, settings: AnalysisSettings) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Label image (int32, 0 = background) and notes about the segmentation."""
    gray = luminance(image)
    notes: list[dict[str, Any]] = []
    if settings.source == "Binary result" and is_binary(gray):
        mask = gray if not settings.dark_objects else cv2.bitwise_not(gray)
    else:
        if settings.source == "Binary result":
            notes.append({"message": "The result is not binary; Otsu was used."})
        flags = (cv2.THRESH_BINARY_INV if settings.dark_objects else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
        threshold, mask = cv2.threshold(gray, 0, 255, flags)
        notes.append({"message": "Binarized with Otsu threshold T = {t}", "t": int(threshold)})
    if settings.source == "Watershed split":
        markers, _ = watershed_markers(image, settings.split_level, settings.dark_objects, mask=mask)
        labels = np.where(markers > 1, markers - 1, 0).astype(np.int32)
    else:
        _, labels = cv2.connectedComponents(mask, connectivity=8, ltype=cv2.CV_32S)
    return labels, notes


# ============================================================================ measurement

def _label_boxes(labels: np.ndarray, count: int):
    """Per-label pixel count, bounding box, centroid sums (vectorized)."""
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    areas = np.bincount(ids, minlength=count)
    x0 = np.full(count, np.iinfo(np.int64).max); y0 = x0.copy()
    x1 = np.full(count, -1); y1 = x1.copy()
    np.minimum.at(x0, ids, xs); np.minimum.at(y0, ids, ys)
    np.maximum.at(x1, ids, xs); np.maximum.at(y1, ids, ys)
    cx = np.bincount(ids, weights=xs, minlength=count)
    cy = np.bincount(ids, weights=ys, minlength=count)
    return areas, x0, y0, x1, y1, cx, cy, ids, ys, xs


def _reading_order(labels: list[int], cx: np.ndarray, cy: np.ndarray, heights: np.ndarray) -> list[int]:
    """Sort labels top-to-bottom in rows, left-to-right within a row, so IDs are stable.

    Objects whose centers lie within half the median object height of a row's
    first object belong to that row.
    """
    if not labels:
        return labels
    tolerance = max(2.0, 0.5 * float(np.median(heights[labels])))
    rows: list[list[int]] = []
    for label in sorted(labels, key=lambda item: cy[item]):
        if rows and cy[label] - cy[rows[-1][0]] <= tolerance:
            rows[-1].append(label)
        else:
            rows.append([label])
    return [label for row in rows for label in sorted(row, key=lambda item: cx[item])]


def measure(image: np.ndarray, settings: AnalysisSettings | None = None, calibration: Calibration | None = None,
            roi: Roi | None = None, intensity: np.ndarray | None = None) -> Measurement:
    """Segment ``image`` (inside ``roi``) and measure every object.

    ``intensity`` (e.g. the untouched original) supplies the mean gray value of
    each object; it defaults to the analyzed image itself.
    """
    settings = settings or AnalysisSettings()
    calibration = calibration or Calibration()
    roi = clip_roi(roi, image.shape)
    region = _crop(image, roi)
    source = intensity if intensity is not None and intensity.shape[:2] == image.shape[:2] else image
    gray_values = luminance(_crop(source, roi)).astype(np.float64)
    labels, notes = segment(region, settings)
    count = int(labels.max()) + 1
    offset_x, offset_y = (roi[0], roi[1]) if roi else (0, 0)
    if count <= 1:
        return Measurement((), (), calibration, settings, region.shape[0] * region.shape[1], roi, tuple(notes))
    areas, x0, y0, x1, y1, cx, cy, ids, ys, xs = _label_boxes(labels, count)
    sums = np.bincount(ids, weights=gray_values[ys, xs], minlength=count)
    height, width = labels.shape
    candidates = []
    for label in range(1, count):
        area = int(areas[label])
        if area == 0 or area < settings.min_area or (settings.max_area and area > settings.max_area):
            continue
        if settings.exclude_border and (x0[label] == 0 or y0[label] == 0 or x1[label] == width - 1 or y1[label] == height - 1):
            continue
        candidates.append(label)
    candidates = _reading_order(candidates, cx / np.maximum(areas, 1), cy / np.maximum(areas, 1), y1 - y0 + 1)
    objects, contours = [], []
    for number, label in enumerate(candidates, start=1):
        bx, by = int(x0[label]), int(y0[label])
        bw, bh = int(x1[label] - bx + 1), int(y1[label] - by + 1)
        crop = (labels[by:by + bh, bx:bx + bw] == label).astype(np.uint8)
        found, _ = cv2.findContours(np.pad(crop, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(found, key=cv2.contourArea) + np.array([bx - 1 + offset_x, by - 1 + offset_y])
        area_px = int(areas[label])
        # The raw pixel outline is a staircase that overestimates the length;
        # a 1 px polygon approximation removes the steps but keeps the shape.
        smooth = cv2.approxPolyDP(contour, 1.0, True) if len(contour) > 8 else contour
        perimeter_px = max(cv2.arcLength(smooth, True), 1e-9)
        # Circularity compares area and perimeter of the same polygon; mixing the
        # pixel count with the outline length would exceed 1 for small objects.
        circularity = 4 * math.pi * max(cv2.contourArea(smooth), 0.0) / perimeter_px ** 2
        if len(contour) >= 5:
            (_, _), (axis_a, axis_b), _ = cv2.fitEllipse(contour)
            major, minor = max(axis_a, axis_b), max(min(axis_a, axis_b), 1e-9)
            aspect = major / minor
        else:
            aspect = max(bw, bh) / max(min(bw, bh), 1)
        objects.append(ObjectMetrics(
            id=number, area_px=area_px, area=calibration.area(area_px),
            perimeter=calibration.length(perimeter_px),
            circularity=min(1.0, circularity),
            equivalent_diameter=calibration.length(math.sqrt(4 * area_px / math.pi)),
            aspect_ratio=float(aspect),
            centroid_x=float(cx[label] / area_px + offset_x), centroid_y=float(cy[label] / area_px + offset_y),
            x=bx + offset_x, y=by + offset_y, width=bw, height=bh,
            mean_intensity=float(sums[label] / area_px),
        ))
        contours.append(contour.astype(np.int32))
    return Measurement(tuple(objects), tuple(contours), calibration, settings, region.shape[0] * region.shape[1], roi, tuple(notes))


# ============================================================================ export

def columns(calibration: Calibration) -> list[tuple[str, str]]:
    """(attribute, CSV header) pairs; headers carry the unit."""
    unit = calibration.unit
    return [
        ("id", "id"), ("area", f"area_{unit}2"), ("area_px", "area_px"), ("perimeter", f"perimeter_{unit}"),
        ("equivalent_diameter", f"equivalent_diameter_{unit}"), ("circularity", "circularity"),
        ("aspect_ratio", "aspect_ratio"), ("centroid_x", "centroid_x_px"), ("centroid_y", "centroid_y_px"),
        ("x", "bbox_x_px"), ("y", "bbox_y_px"), ("width", "bbox_width_px"), ("height", "bbox_height_px"),
        ("mean_intensity", "mean_intensity"),
    ]


def _format(value) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def to_csv(measurement: Measurement, extra: dict[str, str] | None = None) -> str:
    """Objects as CSV text. ``extra`` columns (e.g. the file name) are prepended."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    pairs = columns(measurement.calibration)
    writer.writerow(list(extra or {}) + [header for _, header in pairs])
    for item in measurement.objects:
        writer.writerow(list((extra or {}).values()) + [_format(getattr(item, name)) for name, _ in pairs])
    return buffer.getvalue()


def draw_overlay(image: np.ndarray, measurement: Measurement, labels: bool = True) -> np.ndarray:
    """BGR copy of ``image`` with colored outlines and IDs (for reports)."""
    out = as_bgr(image)
    scale = max(1, min(out.shape[:2]) // 600)
    palette = label_palette(len(measurement.objects) + 2)
    for index, contour in enumerate(measurement.contours):
        cv2.drawContours(out, [contour], -1, tuple(int(c) for c in palette[index + 1]), scale + 1, cv2.LINE_AA)
    if labels:
        for item in measurement.objects[:MAX_LABELS_DRAWN]:
            position = (int(item.centroid_x) - 6 * scale, int(item.centroid_y) + 5 * scale)
            cv2.putText(out, str(item.id), position, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (0, 0, 0), 3 * scale, cv2.LINE_AA)
            cv2.putText(out, str(item.id), position, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, (255, 255, 255), scale, cv2.LINE_AA)
    if measurement.roi:
        x, y, w, h = measurement.roi
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (0, 215, 255), scale + 1)
    return out
