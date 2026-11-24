"""Generate the bundled sample images procedurally.

Every sample is drawn here from code, so the project owns all rights to it.
Each image targets a group of tools:

* ``color_scene.jpg``      color tools, histograms, K-means, white balance
* ``low_contrast.jpg``     contrast stretch, gamma, log, equalization, CLAHE
* ``shapes_noise.png``     median/box filters, thresholds, morphology, Hough
* ``touching_discs.png``   connected components, watershed, region growing
* ``uneven_text.png``      adaptive / Niblack / Sauvola thresholds
* ``cells.png``            object measurement and counting (scale bar: 200 px = 50 µm)
* ``part_golden.png``      golden sample for inspection
* ``part_defect.png``      the same part shifted, rotated and with three defects
* ``document_skewed.jpg``  perspective correction and document cleanup

Generators reused by tests and presets take an explicit seed, so their output
never depends on call order.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "samples"
RNG = np.random.default_rng(4360)


def color_scene(width=1280, height=800) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    sky_top, sky_bottom = np.array((150, 70, 25), np.float32), np.array((235, 190, 120), np.float32)
    t = (yy / height)[..., None]
    image = sky_top * (1 - t) + sky_bottom * t
    cv2.circle(image, (int(width * 0.78), int(height * 0.24)), 70, (90, 210, 255), -1, cv2.LINE_AA)
    for index, (amplitude, base, color) in enumerate(((40, 0.58, (70, 120, 60)), (55, 0.68, (40, 95, 45)), (30, 0.8, (30, 70, 110)))):
        ridge = height * base + amplitude * np.sin(xx[0] / (110 + index * 40) + index) + 18 * np.sin(xx[0] / 37)
        mask = yy > ridge[None, :]
        image[mask] = np.array(color, np.float32)[None, :] * (0.85 + 0.25 * (yy[mask] / height))[:, None]
    palette = ((40, 40, 220), (40, 200, 240), (200, 80, 40), (180, 60, 200), (60, 200, 90), (230, 230, 230))
    for index, color in enumerate(palette):
        center = (int(width * (0.12 + index * 0.14)), int(height * 0.88))
        cv2.circle(image, center, 46, tuple(int(c * 0.55) for c in color), -1, cv2.LINE_AA)
        cv2.circle(image, (center[0] - 8, center[1] - 8), 38, color, -1, cv2.LINE_AA)
    image = image * np.array((0.92, 1.0, 1.08), np.float32)                # mild warm cast
    image += RNG.normal(0, 3, image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def low_contrast(width=960, height=640) -> np.ndarray:
    scene = cv2.cvtColor(color_scene(width, height), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip(95 + scene * 0.28, 0, 255).astype(np.uint8)


def shapes_noise(width=900, height=600) -> np.ndarray:
    image = np.full((height, width), 40, np.uint8)
    cv2.rectangle(image, (60, 60), (260, 220), 215, -1)
    cv2.circle(image, (420, 150), 95, 200, -1, cv2.LINE_AA)
    cv2.rectangle(image, (380, 120), (460, 180), 40, -1)                   # hole inside the disc
    cv2.ellipse(image, (700, 160), (130, 60), 25, 0, 360, 225, -1, cv2.LINE_AA)
    letter_l = np.array([[90, 300], [150, 300], [150, 480], [300, 480], [300, 540], [90, 540]], np.int32)
    cv2.fillPoly(image, [letter_l], 210)
    for x1, y1, x2, y2 in ((360, 330, 860, 360), (380, 560, 840, 410), (620, 300, 640, 580)):
        cv2.line(image, (x1, y1), (x2, y2), 230, 5, cv2.LINE_AA)
    cv2.putText(image, "DIP", (720, 520), cv2.FONT_HERSHEY_DUPLEX, 2.2, 235, 6, cv2.LINE_AA)
    noise = RNG.random(image.shape)
    image[noise < 0.02] = 0
    image[noise > 0.98] = 255
    return image


def touching_discs(width=800, height=560) -> np.ndarray:
    image = np.full((height, width), 30, np.float32)
    yy, xx = np.mgrid[:height, :width]
    centers = ((150, 150, 85), (300, 165, 80), (520, 140, 90), (640, 260, 70), (200, 380, 95),
               (360, 400, 75), (560, 420, 100))
    for cx, cy, radius in centers:
        distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inside = distance < radius
        image[inside] = np.maximum(image[inside], 150 + 80 * (1 - distance[inside] / radius))
    image += RNG.normal(0, 4, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def uneven_text(width=1000, height=520) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    light = 70 + 160 * np.exp(-(((xx - width * 0.25) ** 2) / (2 * 420 ** 2) + ((yy - height * 0.2) ** 2) / (2 * 380 ** 2)))
    ink = np.zeros((height, width), np.uint8)
    lines = ("Digital image processing", "Local thresholds handle", "uneven illumination", "Prismovex sample page")
    for index, text in enumerate(lines):
        cv2.putText(ink, text, (40, 110 + index * 105), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 255, 4, cv2.LINE_AA)
    page = ink.astype(np.float32) / 255.0
    image = light * (1 - 0.65 * page) + RNG.normal(0, 3, page.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def _text_mask(shape, text, origin, font, scale, thickness) -> np.ndarray:
    """Boolean mask of rendered text (OpenCV draws text only on 8-bit images)."""
    layer = np.zeros(shape[:2], np.uint8)
    cv2.putText(layer, text, origin, font, scale, 255, thickness, cv2.LINE_AA)
    return layer > 127


# --------------------------------------------------------------------------- lab: cells

CELL_SCALE_BAR_PX = 200
CELL_UNITS_PER_PIXEL = 0.25          # 200 px scale bar = 50 µm


def cells(width=1000, height=700, seed=7) -> np.ndarray:
    """Fluorescence-style cells: bright cytoplasm, brighter nucleus, some touching."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 22, np.float32)
    placed: list[tuple[int, int, int]] = []
    while len(placed) < 46:
        radius = int(rng.integers(18, 35))
        cx = int(rng.integers(radius + 10, width - radius - 10))
        cy = int(rng.integers(radius + 10, height - radius - 60))
        # Allow light contact (watershed demo) but no heavy overlap.
        if all((cx - x) ** 2 + (cy - y) ** 2 > (0.82 * (radius + r)) ** 2 for x, y, r in placed):
            placed.append((cx, cy, radius))
    yy, xx = np.mgrid[:height, :width]
    for cx, cy, radius in placed:
        stretch = rng.uniform(0.75, 1.0)
        angle = rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy
        u = (dx * np.cos(angle) + dy * np.sin(angle)) / radius
        v = (-dx * np.sin(angle) + dy * np.cos(angle)) / (radius * stretch)
        r2 = u * u + v * v
        inside = r2 < 1
        image[inside] = np.maximum(image[inside], 135 + 45 * (1 - r2[inside]))
        nucleus = r2 < 0.18
        image[nucleus] = np.maximum(image[nucleus], 215)
    image = cv2.GaussianBlur(image, (5, 5), 1.2) + rng.normal(0, 4, image.shape)
    # Scale bar in a dim gray that Otsu keeps in the background.
    x0, y0 = width - CELL_SCALE_BAR_PX - 30, height - 28
    cv2.rectangle(image, (x0, y0), (x0 + CELL_SCALE_BAR_PX, y0 + 7), 70, -1)
    image[_text_mask(image.shape, "50 um", (x0 + 60, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)] = 70
    return np.clip(image, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- QC: machined part

PART_SHIFT = (9.0, -6.0)
PART_ROTATION = 1.2                   # degrees, counterclockwise
# Defect boxes (x0, y0, x1, y1) in golden-part coordinates: scratch, missing hole, dark spot.
PART_DEFECTS = ((560, 215, 700, 255), (420, 420, 480, 480), (610, 450, 642, 482))


def part(defective: bool = False, displaced: bool = False, seed: int = 11) -> np.ndarray:
    """A brushed metal plate with holes, a slot and an engraved code.

    ``defective`` adds a scratch, a missing hole and a dark spot (PART_DEFECTS);
    ``displaced`` shifts and rotates the part like a new photograph.
    """
    width, height = 900, 640
    texture_rng = np.random.default_rng(seed)
    image = np.full((height, width), 58, np.float32)
    plate = np.zeros((height, width), np.uint8)
    cv2.rectangle(plate, (150, 110), (750, 530), 255, -1)
    brushed = cv2.blur(texture_rng.normal(0, 18, (height, width)).astype(np.float32), (41, 1))
    shade = np.linspace(-10, 10, width, dtype=np.float32)[None, :].repeat(height, 0)
    inside = plate > 0
    image[inside] = 168 + brushed[inside] + shade[inside]
    holes = ((240, 190, 26), (450, 190, 26), (660, 190, 26), (240, 450, 26), (450, 450, 26))
    for index, (cx, cy, radius) in enumerate(holes):
        if defective and index == 4:
            continue                                    # missing hole
        cv2.circle(image, (cx, cy), radius, 34, -1, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), radius + 4, 120, 2, cv2.LINE_AA)
    cv2.rectangle(image, (330, 300), (570, 340), 40, -1)                     # slot
    image[_text_mask(image.shape, "PX-200", (200, 395), cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)] = 110
    for fx, fy in ((175, 135), (725, 505)):                                    # fiducials
        cv2.line(image, (fx - 10, fy), (fx + 10, fy), 70, 2)
        cv2.line(image, (fx, fy - 10), (fx, fy + 10), 70, 2)
    if defective:
        cv2.line(image, (565, 225), (695, 248), 235, 3, cv2.LINE_AA)          # scratch
        cv2.circle(image, (626, 466), 12, 92, -1, cv2.LINE_AA)                  # dark spot
    if displaced:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), PART_ROTATION, 1.0)
        matrix[:, 2] += PART_SHIFT
        image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE) * 1.03
    noise_rng = np.random.default_rng(seed + (101 if displaced or defective else 0))
    image = image + noise_rng.normal(0, 2.0, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- documents

# Page corners in the photo, as fractions (TL, TR, BR, BL); the preset uses them.
DOCUMENT_CORNERS = ((0.17, 0.08), (0.86, 0.13), (0.80, 0.93), (0.10, 0.87))
WORDS = ("image", "pixel", "filter", "kernel", "histogram", "contrast", "edge", "region", "threshold", "color",
         "noise", "sample", "binary", "morphology", "segment", "gradient", "scale", "rotate", "detail", "quality")


def document_page(width=850, height=1100, seed=3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    page = np.full((height, width), 246, np.uint8)
    cv2.putText(page, "Inspection Report 07", (60, 110), cv2.FONT_HERSHEY_DUPLEX, 1.5, 30, 3, cv2.LINE_AA)
    cv2.line(page, (60, 135), (width - 60, 135), 60, 2)
    y = 190
    while y < height - 260:
        x = 60
        for _ in range(int(rng.integers(6, 10))):
            word = WORDS[int(rng.integers(len(WORDS)))]
            (w, _), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            if x + w > width - 60:
                break
            cv2.putText(page, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 35, 2, cv2.LINE_AA)
            x += w + 16
        y += 44 if rng.random() > 0.15 else 80
    table_top = height - 230
    for row in range(5):
        cv2.line(page, (60, table_top + row * 40), (width - 60, table_top + row * 40), 70, 2)
    for column in (60, 330, 560, width - 60):
        cv2.line(page, (column, table_top), (column, table_top + 160), 70, 2)
    return page


def document_skewed(width=1200, height=1400, seed=3) -> np.ndarray:
    """A page photographed at an angle on a desk under uneven, warm light."""
    rng = np.random.default_rng(seed)
    page = document_page(seed=seed)
    source = np.float32([[0, 0], [page.shape[1], 0], [page.shape[1], page.shape[0]], [0, page.shape[0]]])
    target = np.float32([[fx * width, fy * height] for fx, fy in DOCUMENT_CORNERS])
    homography = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(page, homography, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full(page.shape, 255, np.uint8), homography, (width, height))
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    desk = 70 + 25 * np.sin(xx / 37.0) * np.cos(yy / 53.0) + rng.normal(0, 6, (height, width))
    image = np.where(mask > 0, warped.astype(np.float32), desk)
    light = 0.62 + 0.45 * np.exp(-(((xx - width * 0.3) ** 2) + ((yy - height * 0.25) ** 2)) / (2 * 700.0 ** 2))
    image = image * light + rng.normal(0, 3, image.shape)
    color = np.dstack((image * 0.93, image * 0.98, image))
    return np.clip(color, 0, 255).astype(np.uint8)


def main():
    OUT.mkdir(exist_ok=True)
    samples = {
        "color_scene.jpg": color_scene(), "low_contrast.jpg": low_contrast(), "shapes_noise.png": shapes_noise(),
        "touching_discs.png": touching_discs(), "uneven_text.png": uneven_text(), "cells.png": cells(),
        "part_golden.png": part(), "part_defect.png": part(defective=True, displaced=True),
        "document_skewed.jpg": document_skewed(),
    }
    for name, image in samples.items():
        ok, data = cv2.imencode(Path(name).suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 92] if name.endswith(".jpg") else [])
        if not ok:
            raise RuntimeError(name)
        (OUT / name).write_bytes(data.tobytes())
    print(OUT)


if __name__ == "__main__":
    main()
