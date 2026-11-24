"""Generate the two-page submission README.pdf from the real UI screenshot.

Run ``src/capture_ui.py`` first. The script draws a numbered UI map on the
screenshot, lays out both pages and fails if any text would overflow a page.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catalog import OPERATIONS  # noqa: E402
from version import APP_NAME, APP_VERSION  # noqa: E402

OUT = ROOT / "README.pdf"
SHOT = ROOT / "src" / "ui_overview.png"
W, H = A4
MARGIN = 36
BOTTOM = 50
INK = colors.HexColor("#142337")
MUTED = colors.HexColor("#4E5F73")
ACCENT = colors.HexColor("#395FC8")
PURPLE = colors.HexColor("#7A55BD")
PALE = colors.HexColor("#EEF1FA")

# UI map: (number, x, y in screenshot pixels, label). Screenshot is 1875 x 1055.
UI_MAP = (
    (1, 1500, 68, "File actions: Open, Batch, Close, Save (Ctrl+O / B / W / S)"),
    (2, 1075, 68, "Language (English/Turkish) and Dark/Light appearance"),
    (3, 213, 132, "Fit both panels; Reset to the original image"),
    (4, 300, 300, "Tool search (Ctrl+F) and 10 collapsible tool groups"),
    (5, 300, 655, "Live parameters with formula; info such as Otsu T"),
    (6, 62, 793, "Apply the preview to the result (Ctrl+Enter)"),
    (7, 300, 1012, "History: Undo/Redo, jump to any step, Recipe menu"),
    (8, 940, 93, "View: Compare, Split (before/after), Original or Result only"),
    (9, 1600, 93, "Synchronized zoom: -, %, +, 1:1; wheel zoom and drag pan"),
    (10, 780, 470, "Original panel (never modified); click to inspect it"),
    (11, 1500, 470, "Result panel: preview or the current history step"),
    (12, 1040, 930, "Histogram: Original vs Result luminance, or RGB; log scale"),
    (13, 1740, 930, "Transformation curve s = T(r) of point operations"),
    (14, 960, 1034, "Status: pixel values of both panels, tool information"),
)


def annotated_screenshot() -> ImageReader:
    image = Image.open(SHOT).convert("RGB")
    scale = image.width / 1875
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("segoeuib.ttf", int(22 * scale))
    except OSError:
        font = ImageFont.load_default()
    radius = 19 * scale
    for number, x, y, _label in UI_MAP:
        x, y = x * scale, y * scale
        draw.ellipse((x - radius - 3, y - radius - 3, x + radius + 3, y + radius + 3), fill=(255, 255, 255))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(233, 83, 63))
        draw.text((x, y), str(number), fill=(255, 255, 255), font=font, anchor="mm")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return ImageReader(buffer)


class Page:
    def __init__(self, pdf: canvas.Canvas, number: int, subtitle: str):
        self.pdf = pdf
        self.y = H - 104
        pdf.setFillColor(ACCENT)
        pdf.rect(0, H - 7, W, 7, fill=1, stroke=0)
        self.text(MARGIN, H - 36, f"PRODUCT GUIDE  ·  VERSION {APP_VERSION}", 8.5, ACCENT, "Helvetica-Bold")
        self.text(MARGIN, H - 64, APP_NAME, 21, INK, "Helvetica-Bold")
        self.text(MARGIN, H - 81, subtitle, 9.5, MUTED)
        pdf.setStrokeColor(colors.HexColor("#D5DCEA"))
        pdf.line(MARGIN, 38, W - MARGIN, 38)
        self.text(MARGIN, 25, "Muhammet Demir  |  22070006013  |  dist/DIP_Midterm.exe", 7.5, MUTED)
        self.text(W - MARGIN - 24, 25, f"{number} / 2", 7.5, MUTED)

    def text(self, x, y, value, size=9, color=INK, font="Helvetica"):
        self.pdf.setFillColor(color)
        self.pdf.setFont(font, size)
        self.pdf.drawString(x, y, value)

    def lines(self, value, width, size, font="Helvetica"):
        words, lines, line = value.split(), [], ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if stringWidth(candidate, font, size) > width and line:
                lines.append(line)
                line = word
            else:
                line = candidate
        return lines + ([line] if line else [])

    def paragraph(self, value, size=8.6, leading=11.6, color=MUTED, font="Helvetica", x=MARGIN, width=W - 2 * MARGIN, after=6):
        for line in self.lines(value, width, size, font):
            self.check(leading)
            self.text(x, self.y, line, size, color, font)
            self.y -= leading
        self.y -= after

    def section(self, label):
        self.check(30)
        self.text(MARGIN, self.y, label.upper(), 9.5, ACCENT, "Helvetica-Bold")
        self.y -= 15

    def bullets(self, items, size=8.3, leading=11):
        for item in items:
            first = True
            for line in self.lines(item, W - 2 * MARGIN - 12, size):
                self.check(leading)
                if first:
                    self.text(MARGIN + 2, self.y, "•", size, ACCENT, "Helvetica-Bold")
                self.text(MARGIN + 12, self.y, line, size, MUTED)
                self.y -= leading
                first = False
        self.y -= 5

    def check(self, needed):
        if self.y - needed < BOTTOM:
            raise RuntimeError("README content overflows the page; shorten the text")


def page_one(pdf):
    page = Page(pdf, 1, "Standalone Windows image processing workbench  |  overview, UI map and quick start")
    page.paragraph(
        f"{APP_NAME} opens any PNG, JPEG, BMP, TIFF or WebP image and shows the untouched Original next to the "
        f"Result. Each of the {len(OPERATIONS)} tools previews live on a background thread; Apply adds it to an "
        "undoable history, and Save writes the full-resolution result. Histograms, the transformation curve, "
        "pixel readout and per-tool facts (e.g. the Otsu threshold or the number of regions) make every effect "
        "measurable. Applied steps can be saved as a recipe and replayed on a whole folder.", 8.8, 12, after=8)
    width = W - 2 * MARGIN
    image = Image.open(SHOT)
    height = width * image.height / image.width
    pdf.drawImage(annotated_screenshot(), MARGIN, page.y - height, width, height)
    pdf.setStrokeColor(colors.HexColor("#C9D3E6"))
    pdf.rect(MARGIN, page.y - height, width, height, fill=0, stroke=1)
    page.y -= height + 16
    page.section("UI map")
    column = (W - 2 * MARGIN) / 2
    rows = (len(UI_MAP) + 1) // 2
    top = page.y
    for index, (number, _x, _y, label) in enumerate(UI_MAP):
        x = MARGIN + (index // rows) * column
        y = top - (index % rows) * 12.5
        pdf.setFillColor(colors.HexColor("#E9533F"))
        pdf.circle(x + 5, y + 3, 5.4, fill=1, stroke=0)
        page.text(x + (2.6 if number < 10 else 0.8), y + 0.6, str(number), 6.6, colors.white, "Helvetica-Bold")
        page.text(x + 15, y, label, 8.1, INK)
    page.y = top - rows * 12.5 - 8
    page.section("Quick start")
    page.bullets((
        "Double-click dist/DIP_Midterm.exe (no installation or Python needed). Open an image or drop it on the window; "
        "try the generated pictures in samples/.",
        "Expand a group or search, select a tool and adjust its sliders: the Result updates live and keeps the old "
        "preview until the new one is ready. Esc cancels a preview, Apply (Ctrl+Enter) commits it.",
        "Click history rows to jump back, Ctrl+Z / Ctrl+Y to undo/redo, Reset for the original. For region growing, "
        "click an image to place the seed. Ctrl+1-4 switch views; drag the Split divider to compare.",
        "Save (Ctrl+S) asks whether to apply a visible preview first and warns before unsaved work is closed. "
        "Recipe > Save recipe stores the steps; Batch applies them to every image in a folder.",
    ))


def page_two(pdf):
    page = Page(pdf, 2, "Feature checklist  |  key parameters  |  known limitations")
    page.section("Required features (all implemented)")
    required = (
        ("A  Basics", "[x] Grayscale   [x] Flip H / V   [x] Rotate 90° CW / CCW   [x] Reset to original"),
        ("B  Affine", "[x] Rotation (angle)   [x] Scale X / Y   [x] Translate dx, dy   [x] Shear X, Y and both"),
        ("C  Intensity", "[x] Contrast stretching   [x] Gamma correction (slider)   [x] Negative"),
        ("D  Spatial filters", "[x] Mean / box   [x] Gaussian   [x] Median   [x] Laplacian   [x] Sobel X / Y"),
        ("E  Histogram", "[x] Histogram of the current panel (click a panel)   [x] Histogram equalization"),
        ("F  Morphology", "[x] Global or Otsu threshold   [x] Erode / Dilate   [x] Open / Close"),
    )
    for label, items in required:
        page.check(16)
        pdf.setFillColor(PALE)
        pdf.roundRect(MARGIN, page.y - 4.5, W - 2 * MARGIN, 14.5, 3, fill=1, stroke=0)
        page.text(MARGIN + 6, page.y, label, 8.3, INK, "Helvetica-Bold")
        page.text(MARGIN + 104, page.y, items, 8.3, INK)
        page.y -= 17
    page.y -= 4
    page.section("Extra features (creativity)")
    page.bullets((
        "Chapter 2 - interpolation choice (nearest / bilinear / bicubic), expand canvas, centered shear; arithmetic "
        "(add, subtract, absolute difference, multiply, divide, blend) and logic (AND, OR, XOR, NOT).",
        "Chapter 3 - log transform, piecewise-linear stretch (r1, s1, r2, s2), intensity-level and bit-plane slicing, "
        "gradient magnitude (Sobel / Prewitt / Roberts), Laplacian sharpening, unsharp masking / high-boost, CLAHE.",
        "Chapter 4 - morphological gradient, top-hat, black-hat, hit-or-miss, boundary extraction, hole filling, "
        "convex hull, skeleton (Lantuejoul) and Zhang-Suen thinning.",
        "Chapter 5 - adaptive, Niblack and Sauvola thresholds, Canny, Hough lines, connected components, region "
        "growing with click-to-seed, marker-controlled watershed (region counts are reported).",
        "Chapter 6 - HSV / HSI / Lab / YCrCb channel viewer, gray-world white balance, HSV hue and RGB-sphere color "
        "slicing, skin-tone regions, color edges, false-color maps, Lab K-means.",
        "Workflow - Split before/after view, synchronized zoom and pan, RGB and log histograms, s = T(r) curve, "
        "recipes (JSON) and batch folder processing, English/Turkish, dark/light, unsaved-change prompts, crash log.",
    ))
    page.section("Key parameters")
    page.bullets((
        "Kernel sizes are odd: smoothing 3-31, derivatives 1-7, structuring elements 3-31; a typed even size snaps "
        "to the next odd size. Gaussian sigma 0 lets OpenCV derive sigma from the kernel size.",
        "Gamma 0.20-3.00 with s = 255 (r/255)^gamma: below 1 brightens. Contrast stretch maps the 1st and 99th "
        "luminance percentiles to 0 and 255 (adjustable); a constant image is left unchanged.",
        "Threshold: manual 0-255 or Otsu; the chosen T is shown. Binary-morphology tools binarize non-binary input "
        "with Otsu first. Derivative output: Absolute saturates |response| at 255, Normalized divides by the maximum.",
        "Rotation is about the center and positive angles turn counterclockwise. Watershed marker level 0.7 keeps "
        "points deeper than 70 % of each object's maximum distance. Region-growing tolerance is in gray levels.",
    ))
    page.section("Known limitations")
    page.bullets((
        "Processing is 8-bit (gray, BGR, BGRA) up to 24 megapixels; 16-bit images are reduced to 8 bits on open. "
        "Morphology and edge tools work on luminance and return grayscale images.",
        "Undo keeps 15 states or about 500 MB; older steps are dropped from the list but kept in the recipe. The second "
        "operand of arithmetic/logic is the Original image (resized when the geometry changed).",
        "Previews use full resolution: K-means or thinning on a 4K image take 1-3 s, and a running computation "
        "finishes before the newest request starts. Hit-or-miss offers preset 3x3 patterns; pruning is not included.",
        "The one-file EXE unpacks itself at each start (a few seconds) and is not code-signed; there is no "
        "installer or auto-update yet. Settings are not remembered: every launch starts in English and Dark.",
    ))
    tests = sum(path.read_text(encoding="utf-8").count("    def test_") for path in (ROOT / "tests").glob("test_*.py"))
    page.section("Code and verification")
    page.bullets((
        "src/engine.py validates parameters against the declarative catalogue (src/catalog.py) and dispatches to "
        "handlers registered per chapter in src/operations/; it has no Qt dependency. document.py owns the "
        "immutable original, the bounded history and JSON recipes; app.py and ui_components.py build the UI.",
        f"{tests} automated tests check numerical results of every tool, I/O (EXIF orientation, Unicode paths, "
        "atomic saves), history, recipes, batch processing, the UI workflow and that every string is translated. "
        "The release script runs the EXE's --self-test and launches it from a fresh ZIP extraction.",
    ))


def main():
    if not SHOT.is_file():
        raise FileNotFoundError(f"{SHOT} is missing; run src/capture_ui.py first")
    pdf = canvas.Canvas(str(OUT), pagesize=A4)
    pdf.setTitle(f"{APP_NAME} - Product Guide")
    pdf.setAuthor("Muhammet Demir")
    page_one(pdf)
    pdf.showPage()
    page_two(pdf)
    pdf.showPage()
    pdf.save()
    print(OUT)


if __name__ == "__main__":
    main()
