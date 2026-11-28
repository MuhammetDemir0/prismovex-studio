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
SOURCES = ("Otsu", "Watershed split", "Uneven lighting", "Colored objects", "Binary result")
COLOR_CLUSTERS = 12           # k-means colors for "Colored objects"
COLOR_SIZE = 320              # longest side used for the color clustering
COLORFUL = 15.0               # mean Lab chroma above which an image counts as a color image
TONES = ("Auto", "Light objects", "Dark objects")
BACKGROUND_SIZE = 512             # longest side used to estimate uneven lighting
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
    tone: str = "Auto"               # Auto: the side that touches the image frame is the background
    min_area: int = 20               # pixels
    max_area: int = 0                # pixels; 0 = no upper limit
    exclude_border: bool = True
    split_level: float = 0.7         # watershed marker level (fraction of each blob's depth)

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError("Unknown object source.")
        if self.tone not in TONES:
            raise ValueError("Unknown object tone.")
        if self.min_area < 0 or self.max_area < 0 or (self.max_area and self.max_area < self.min_area):
            raise ValueError("Invalid area limits.")
        if not 0.05 <= self.split_level <= 0.95:
            raise ValueError("A parameter is outside its allowed range.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def dark_objects(self) -> bool | None:
        """True/False for a fixed tone, None for Auto."""
        return None if self.tone == "Auto" else self.tone == "Dark objects"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisSettings":
        known = {item.name for item in fields(cls)}
        values = {key: value for key, value in data.items() if key in known}
        if "tone" not in values and "dark_objects" in data:          # files written by v0.3 / v0.4.0
            values["tone"] = "Dark objects" if data["dark_objects"] else "Light objects"
        return cls(**values)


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


def _frame(mask: np.ndarray) -> np.ndarray:
    """The pixels on the image frame."""
    if min(mask.shape) < 3:
        return mask.ravel()
    return np.concatenate((mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]))


def objects_are_dark(gray: np.ndarray) -> bool:
    """Auto tone: whatever covers most of the image frame is the background.

    A bright Otsu class that owns most of the frame means the objects are the
    dark ones. With an ambiguous frame the larger class is the background.
    """
    _, bright = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    frame = float(_frame(bright).mean())
    if abs(frame - 0.5) > 0.1:
        return frame > 0.5
    # Undecided (e.g. light falling off across the frame): compare each pixel with
    # its surroundings. Objects are the strong local deviations; the stronger tail
    # tells whether they are brighter or darker than what is around them.
    if min(gray.shape) >= 16:
        sigma = max(2.0, min(gray.shape) / 16)
        local = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
        low, high = np.percentile(local, (1, 99))
        if abs(abs(high) - abs(low)) > 2:
            return abs(low) > abs(high)
    return float(bright.mean()) > 0.5


UNEVEN_SPREAD = 0.35          # background variation, relative to the object contrast, that counts as uneven light
LOW_SEPARABILITY = 0.7        # Otsu's between-class share below which objects and background are hard to tell apart


def _reduced(gray: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = gray.shape
    scale = min(1.0, BACKGROUND_SIZE / max(h, w))
    if scale >= 1:
        return gray, 1.0
    return cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA), scale


def estimate_background(gray: np.ndarray, dark: bool, forced: bool = False) -> np.ndarray | None:
    """The slowly varying background (shadows, vignetting), or None when it cannot be told apart from the objects.

    A morphological opening (closing for dark objects) removes everything smaller
    than its element, so the element must be larger than the objects: it is sized
    from the objects Otsu finds. When objects are a large part of the image there
    is not enough background to estimate and None is returned, unless ``forced``.
    Works on a reduced copy, so it stays fast on large photos.
    """
    small, scale = _reduced(gray)
    # Object size from a local threshold: a global one would take a whole lit
    # half of the image for a single "object" when the light is uneven.
    block = max(3, (min(small.shape) // 8) | 1)
    flags = cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY
    objects = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, flags, block, 5 if dark else -5)
    objects = cv2.morphologyEx(objects, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(objects, connectivity=8)
    sizes = [max(w, h) for _x, _y, w, h, area in stats[1:] if area >= 12]
    typical = float(np.median(sizes)) if sizes else min(small.shape) / 6
    size = int(1.5 * typical) | 1
    if size > min(small.shape) / 2:
        if not forced:
            return None
        size = max(3, (min(small.shape) // 6) | 1)
    size = max(size, 3)
    element = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE if dark else cv2.MORPH_OPEN, element)
    background = cv2.GaussianBlur(background, (0, 0), size / 4)
    if scale < 1:
        background = cv2.resize(background, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return background


def lighting_is_uneven(gray: np.ndarray, background: np.ndarray | None, dark: bool) -> bool:
    """True when the background brightness varies by a large part of the object contrast."""
    if background is None:
        return False
    flags = (cv2.THRESH_BINARY_INV if dark else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
    _, objects = cv2.threshold(gray, 0, 255, flags)
    inside, outside = gray[objects > 0], gray[objects == 0]
    if not inside.size or not outside.size:
        return False
    contrast = abs(float(inside.mean()) - float(outside.mean()))
    spread = float(np.percentile(background, 95) - np.percentile(background, 5))
    return spread > UNEVEN_SPREAD * max(contrast, 1.0)


def flatten_lighting(gray: np.ndarray, dark: bool, background: np.ndarray | None = None) -> np.ndarray:
    """Subtract the background so that objects stand out the same everywhere (a top-hat)."""
    if background is None:
        background = estimate_background(gray, dark, forced=True)
    return cv2.subtract(background, gray) if dark else cv2.subtract(gray, background)


def separability(gray: np.ndarray) -> float:
    """Otsu's criterion: share of the brightness variance explained by object vs background (1 = perfectly separable)."""
    threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    levels = np.arange(256, dtype=np.float64)
    total, variance = histogram.sum(), float(gray.var())
    low, high = histogram[:int(threshold) + 1], histogram[int(threshold) + 1:]
    if variance <= 0 or not low.sum() or not high.sum():
        return 0.0
    w1, w2 = low.sum() / total, high.sum() / total
    m1 = (low * levels[:int(threshold) + 1]).sum() / low.sum()
    m2 = (high * levels[int(threshold) + 1:]).sum() / high.sum()
    return float(w1 * w2 * (m1 - m2) ** 2 / variance)


def chroma(image: np.ndarray) -> float:
    """Mean Lab chroma: 0 for gray images, ~40 for a colorful scene (on a reduced copy)."""
    if image.ndim == 2:
        return 0.0
    bgr = image[..., :3]
    scale = min(1.0, BACKGROUND_SIZE / max(bgr.shape[:2]))
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean())


def color_regions(image: np.ndarray) -> np.ndarray:
    """0/255 mask of objects that stand out by color, whatever their brightness.

    The colors are grouped with k-means (in Lab, lightness down-weighted so a
    red ball and the brown ground it lies on stay apart even when they are
    equally bright). Large regions that reach the frame (sky, ground, table)
    are background; every smaller region inside the frame is an object.
    Adjacent object regions (a ball and its highlight) merge into one.
    Runs on a reduced copy; deterministic.
    """
    bgr = image[..., :3]
    height, width = bgr.shape[:2]
    scale = min(1.0, COLOR_SIZE / max(height, width))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    small = cv2.bilateralFilter(np.ascontiguousarray(small), 7, 40, 7)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    features = lab.reshape(-1, 3) * np.float32([0.6, 1.0, 1.0])
    clusters = min(COLOR_CLUSTERS, max(2, len(np.unique(features, axis=0))))
    cv2.setRNGSeed(1)
    _, labels, _ = cv2.kmeans(features, clusters, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                              3, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(small.shape[:2])
    sh, sw = labels.shape
    objects = np.zeros((sh, sw), np.uint8)
    for cluster in range(clusters):
        count, components, stats, _ = cv2.connectedComponentsWithStats((labels == cluster).astype(np.uint8), connectivity=4)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            touches = x == 0 or y == 0 or x + w == sw or y + h == sh
            if not touches and 4 <= area <= 0.05 * sh * sw:
                objects[components == index] = 255
    objects = cv2.morphologyEx(objects, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    objects = cv2.morphologyEx(objects, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if scale < 1:
        # Smooth enlargement: blocky outlines would distort perimeter and circularity.
        smooth = cv2.resize(objects, (width, height), interpolation=cv2.INTER_LINEAR)
        smooth = cv2.GaussianBlur(smooth, (0, 0), max(1.0, 0.5 / scale))
        objects = np.where(smooth >= 128, 255, 0).astype(np.uint8)
    return objects


def segment(image: np.ndarray, settings: AnalysisSettings) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Label image (int32, 0 = background) and notes about the segmentation.

    Otsu and Watershed split correct uneven lighting by themselves when they
    detect it; "Uneven lighting" always corrects it.
    """
    gray = luminance(image)
    notes: list[dict[str, Any]] = []
    dark = settings.dark_objects
    if dark is None:
        dark = objects_are_dark(gray)
    if settings.source == "Binary result" and is_binary(gray):
        mask = gray if not dark else cv2.bitwise_not(gray)
    elif settings.source == "Colored objects" and chroma(image) >= COLORFUL / 3:
        mask = color_regions(image)
        notes.append({"message": "Objects found by their color (k-means, {k} colors).", "k": COLOR_CLUSTERS})
    else:
        if settings.source == "Colored objects":
            notes.append({"message": "The image has almost no color; Otsu was used."})
        if settings.source == "Binary result":
            notes.append({"message": "The result is not binary; Otsu was used."})
        forced = settings.source == "Uneven lighting"
        background = estimate_background(gray, dark, forced=forced) if min(gray.shape) >= 8 else None
        plain = cv2.bitwise_not(gray) if dark else gray
        flattened = forced
        if not forced and settings.source != "Binary result" and lighting_is_uneven(gray, background, dark):
            # Keep the correction only if it really separates objects better; on
            # textured objects (pollen, fabric) it would turn texture into "objects".
            corrected = flatten_lighting(gray, dark, background)
            flattened = separability(corrected) > separability(plain) + 0.05
        source = flatten_lighting(gray, dark, background) if flattened else plain
        threshold, mask = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        # Report the threshold on the original gray scale when the image was only inverted.
        t = int(255 - threshold if dark and not flattened else threshold)
        if forced:
            notes.append({"message": "Background lighting removed, then Otsu threshold T = {t}", "t": t})
        elif flattened:
            notes.append({"message": "Uneven lighting was corrected first; Otsu threshold T = {t}", "t": t})
        else:
            notes.append({"message": "Binarized with Otsu threshold T = {t}", "t": t})
        if min(source.shape) >= 8 and separability(source) < LOW_SEPARABILITY:
            notes.append({"message": "Objects and background are close in brightness; check the outlines before trusting the count."})
    if settings.source == "Watershed split" and min(gray.shape) >= 3:
        markers, _ = watershed_markers(image, settings.split_level, False, mask=mask)
        labels = np.where(markers > 1, markers - 1, 0).astype(np.int32)
        # OpenCV writes -1 on the whole image frame; give those pixels the label of
        # their inner neighbour so "skip objects cut by the edge" still sees them.
        inside = mask > 0
        labels[0] = np.where(inside[0], labels[1], 0)
        labels[-1] = np.where(inside[-1], labels[-2], 0)
        labels[:, 0] = np.where(inside[:, 0], labels[:, 1], 0)
        labels[:, -1] = np.where(inside[:, -1], labels[:, -2], 0)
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


def _interior_count(mask: np.ndarray, min_area: int) -> int:
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = mask.shape
    return sum(1 for x, y, w, h, area in stats[1:]
               if area >= min_area and x > 0 and y > 0 and x + w < width and y + h < height)


def _nothing_found(filtered: int, on_edge: int) -> dict[str, Any]:
    if on_edge and not filtered:
        return {"message": "No objects found inside the image. Turn off skipping objects cut by the edge to count them."}
    if filtered:
        return {"message": "No objects found within the area limits. Lower the minimum area or raise the maximum."}
    return {"message": "No objects found. Try another object tone or Uneven lighting."}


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
        notes.append(_nothing_found(0, 0))
        return Measurement((), (), calibration, settings, region.shape[0] * region.shape[1], roi, tuple(notes))
    areas, x0, y0, x1, y1, cx, cy, ids, ys, xs = _label_boxes(labels, count)
    sums = np.bincount(ids, weights=gray_values[ys, xs], minlength=count)
    height, width = labels.shape
    candidates, on_edge, filtered = [], 0, 0
    for label in range(1, count):
        area = int(areas[label])
        if area == 0:
            continue
        if area < settings.min_area or (settings.max_area and area > settings.max_area):
            filtered += 1
            continue
        if settings.exclude_border and (x0[label] == 0 or y0[label] == 0 or x1[label] == width - 1 or y1[label] == height - 1):
            on_edge += 1
            continue
        candidates.append(label)
    if on_edge:
        notes.append({"message": "{count} objects cut by the image edge were skipped.", "count": on_edge})
    if not candidates:
        notes.append(_nothing_found(filtered, on_edge))
    candidates = _reading_order(candidates, cx / np.maximum(areas, 1), cy / np.maximum(areas, 1), y1 - y0 + 1)
    objects, contours, merged = [], [], 0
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
        if 0.45 < circularity < 0.75 and 1.4 < aspect < 2.8 and area_px >= 50:
            # Two round objects that touch: elongated, not circular, with a waist
            # (the hull is clearly larger than the object).
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            if hull_area and area_px / hull_area < 0.97:
                merged += 1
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
    if settings.source in ("Otsu", "Watershed split", "Uneven lighting") and chroma(region) >= COLORFUL:
        # Some objects may differ from their surroundings only in color (a red ball on brown ground).
        by_color = _interior_count(color_regions(region), settings.min_area)
        if by_color > len(objects):
            notes.append({"message": "{count} objects stand out by color; choose Colored objects to count them.", "count": by_color})
    if merged and settings.source != "Watershed split":
        notes.append({"message": "{count} objects look like touching pairs; Watershed split separates them.", "count": merged})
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


# ============================================================================ ruler

@dataclass(frozen=True)
class RulerLine:
    """A straight distance drawn on the image, in image pixels."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def length_px(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def angle(self) -> float:
        """Direction in degrees from the horizontal, counter-clockwise, in [0, 180)."""
        return math.degrees(math.atan2(-(self.y2 - self.y1), self.x2 - self.x1)) % 180.0

    def scaled(self, sx: float, sy: float) -> "RulerLine":
        return RulerLine(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)


def angle_between(a: RulerLine, b: RulerLine) -> float:
    """The smaller angle between two lines, 0–90 degrees."""
    difference = abs(a.angle - b.angle) % 180.0
    return min(difference, 180.0 - difference)


def ruler_csv(lines: list[RulerLine], calibration: Calibration, extra: dict[str, str] | None = None) -> str:
    unit = calibration.unit
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    header = list(extra or {}) + ["id", "x1", "y1", "x2", "y2", "length_px", f"length_{unit}", "angle_deg"]
    writer.writerow(header)
    for number, line in enumerate(lines, start=1):
        writer.writerow(list((extra or {}).values()) + [
            number, _format(line.x1), _format(line.y1), _format(line.x2), _format(line.y2),
            _format(line.length_px), _format(calibration.length(line.length_px)), _format(line.angle)])
    return buffer.getvalue()
