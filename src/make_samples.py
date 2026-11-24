"""Generate the bundled sample images procedurally.

Every sample is drawn here from code, so the project owns all rights to it.
Each image targets a group of tools:

* ``color_scene.jpg``      color tools, histograms, K-means, white balance
* ``low_contrast.jpg``     contrast stretch, gamma, log, equalization, CLAHE
* ``shapes_noise.png``     median/box filters, thresholds, morphology, Hough
* ``touching_discs.png``   connected components, watershed, region growing
* ``uneven_text.png``      adaptive / Niblack / Sauvola thresholds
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


def main():
    OUT.mkdir(exist_ok=True)
    samples = {
        "color_scene.jpg": color_scene(), "low_contrast.jpg": low_contrast(), "shapes_noise.png": shapes_noise(),
        "touching_discs.png": touching_discs(), "uneven_text.png": uneven_text(),
    }
    for name, image in samples.items():
        ok, data = cv2.imencode(Path(name).suffix, image, [cv2.IMWRITE_JPEG_QUALITY, 92] if name.endswith(".jpg") else [])
        if not ok:
            raise RuntimeError(name)
        (OUT / name).write_bytes(data.tobytes())
    print(OUT)


if __name__ == "__main__":
    main()
