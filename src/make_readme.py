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
AUTHOR = "Muhammet Demir"
STUDENT_NUMBER = "22070006013"
COURSE = "COMP 4360 Digital Image Processing  ·  Midterm"
MARGIN = 36
BOTTOM = 50
INK = colors.HexColor("#142337")
MUTED = colors.HexColor("#4E5F73")
ACCENT = colors.HexColor("#395FC8")
PURPLE = colors.HexColor("#7A55BD")
PALE = colors.HexColor("#EEF1FA")

# UI map: (number, x, y in screenshot pixels, label). Screenshot is 1875 x 1055.
UI_MAP = (
    (1, 50, 600, "Workspaces: Home, Edit, Measure, Differences, Document, Batch"),
    (2, 520, 31, "File name: v lists the sample images, x closes (Ctrl+W)"),
    (3, 1585, 31, "Open image, Save what Result shows; menu: language, theme"),
    (4, 420, 425, "Tool search (Ctrl+F) and 12 groups with 64 tools"),
    (5, 420, 650, "Live parameters; (i) explains the tool; clicks set seeds"),
    (6, 160, 778, "Apply the preview to the history (Ctrl+Enter)"),
    (7, 330, 834, "History: Undo / Redo, reset, recipes, built-in recipes"),
    (8, 470, 93, "View: Compare, Split, Original only, Result only (Ctrl+1-4)"),
    (9, 1012, 93, "ROI: drag a region that tools and analysis respect"),
    (10, 1495, 93, "Synchronized zoom; Results shows or hides the drawer"),
    (11, 830, 190, "Original panel; never modified"),
    (12, 1520, 190, "Result with the live preview"),
    (13, 1100, 746, "Results drawer: histogram, PSNR / SSIM / MSE, s = T(r)"),
    (14, 700, 1038, "Status line: pixel values, tool facts, progress"),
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
        # Author block, top right: who submitted the work.
        pdf.setFillColor(INK)
        pdf.setFont("Helvetica-Bold", 10.5)
        pdf.drawRightString(W - MARGIN, H - 36, AUTHOR)
        pdf.setFillColor(MUTED)
        pdf.setFont("Helvetica", 8.5)
        pdf.drawRightString(W - MARGIN, H - 50, f"Student No. {STUDENT_NUMBER}")
        pdf.drawRightString(W - MARGIN, H - 63, COURSE)
        pdf.setStrokeColor(colors.HexColor("#D5DCEA"))
        pdf.line(MARGIN, 38, W - MARGIN, 38)
        self.text(MARGIN, 25, f"{AUTHOR}  |  {STUDENT_NUMBER}  |  dist/DIP_Midterm.exe", 7.5, MUTED)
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
    page = Page(pdf, 1, "Image analysis workbench for labs, quality control and document capture  |  UI map and quick start")
    page.paragraph(
        f"{APP_NAME} turns images into decisions. It shows the untouched Original next to the Result, previews each "
        f"of its {len(OPERATIONS)} tools live, and adds measurement (count objects in µm or mm), golden-sample "
        "inspection (PASS / FAIL with located defects) and automatic page flattening on top of the course techniques. "
        "Each job has its own workspace; every result can be repeated on a folder with CSV and HTML reports.", 8.8, 12, after=8)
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
        "Double-click dist/DIP_Midterm.exe (no installation or Python). The EXE is not code-signed, so Windows "
        "SmartScreen may warn on first start: choose More info > Run anyway. Home offers four jobs; each starts with "
        "your own image or a sample (each click picks another); the file name in the top bar lists all samples.",
        "Edit: pick a tool and move its sliders; the Result updates live. Apply (Ctrl+Enter) commits a step, Esc "
        "cancels a preview, Ctrl+Z / Ctrl+Y undo and redo. Document: the page is found automatically; drag a corner.",
        "Measure: Count objects is live (the table follows every setting); Ruler measures lengths and angles by "
        "dragging lines. Find differences: a spot-the-difference game (click the changes), or quality control with PASS / FAIL.",
        "Save (Ctrl+S) writes exactly what the Result shows, e.g. the flattened page; the x next to the file name "
        "closes it. Recipe > Save recipe stores the steps; Batch runs them on a folder: CSV files and report.html.",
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
    page.section("Industry workflows (creativity)")
    page.bullets((
        "Lab / microscopy - live object measurement (Otsu, watershed split, top-hat for uneven light, auto tone): "
        "area, perimeter, diameter, circularity, aspect ratio, mean gray; a ruler for lengths and angles; CSV.",
        "Manufacturing QC - find differences from a flawless part: ECC affine alignment, color-aware difference, "
        "boxes mapped back to the photo, optional PASS / FAIL rules (count and size), heat map, alignment score.",
        "Document capture - page detection (paper mask, Otsu, hull, edge lines intersected, so corners outside the "
        "photo are found) with draggable handles, live A4 preview, per-photo detection in batch; Sauvola cleanup.",
        "Every sector - region of interest for tools and analysis, recipes with regions, batch runs with summary.csv, "
        "objects.csv and a one-file HTML report (thumbnails, pass rate), PSNR / SSIM / MSE quality tab.",
    ))
    page.section("Extra tools beyond the minimum")
    page.bullets((
        "Ch. 2-3: interpolation choice, arithmetic and logic, log, piecewise-linear, intensity and bit-plane slicing, "
        "gradient magnitude (Sobel / Prewitt / Roberts), Laplacian sharpening, unsharp / high-boost, CLAHE.",
        "Ch. 4-6: morphological gradient, top/black-hat, hit-or-miss, boundary, hole filling, convex hull, skeleton, "
        "thinning; adaptive, Niblack / Sauvola, Canny, Hough, components, region growing, watershed; color spaces, "
        "white balance, color slicing, skin tones, color edges, false color, K-means; noise, bilateral, non-local means.",
        "Interface: task workspaces with a navigation rail and a collapsible results drawer, Split view, synchronized "
        "zoom and pan, RGB / log histograms, s = T(r) curves, English / Turkish, dark / light, crash log.",
    ))
    page.section("Key parameters")
    page.bullets((
        "Kernels are odd (smoothing 3-31, derivatives 1-7, elements 3-31; even input snaps up). Gaussian sigma 0 = "
        "derived from the kernel. Gamma 0.20-3.00, s = 255 (r/255)^gamma. Contrast stretch maps the 1st / 99th "
        "percentiles to 0 / 255. Threshold: manual 0-255 or Otsu (T is shown). Positive rotation = counterclockwise.",
        "Measurement: minimum area in pixels (default 20), watershed markers = h-maxima of the distance map (h 0.3 x object depth), "
        "circularity 4 pi A / P^2 on a 1 px polygon. Inspection: tolerance 45 gray levels, defects >= 25 px, "
        "PASS needs at most the allowed defect count and size; images are aligned with an affine ECC search.",
    ))
    page.section("Known limitations")
    page.bullets((
        "8-bit processing (gray, BGR, BGRA) up to 24 MP; 16-bit input is reduced to 8 bits. Morphology, edges and "
        "measurement work on luminance. Undo keeps 15 states (~500 MB); pruned steps stay in the recipe.",
        "Find differences assumes the same subject, light and camera; ECC handles shift, rotation and mild scale. "
        "Calibration is per session; no DICOM input; measurements are not for medical diagnosis.",
        "Full-resolution previews (K-means, non-local means or thinning on 4K take 1-4 s). The one-file EXE unpacks "
        "at start and is unsigned; no installer or auto-update yet; every launch starts in English and Dark.",
    ))
    tests = sum(path.read_text(encoding="utf-8").count("    def test_") for path in (ROOT / "tests").glob("test_*.py"))
    page.section("Code and verification")
    page.bullets((
        "Qt-free core: engine.py (validation, dispatch, I/O) with handlers per chapter in operations/, analysis.py, "
        "inspection.py, metrics.py, report.py, batch.py, presets.py; the UI is shell.py, state.py, workspaces/, widgets/.",
        f"{tests} automated tests cover every tool numerically, measurement accuracy, inspection on shifted and "
        "defective parts, deskew and perspective, reports, I/O, the UI workflows and complete translation; the "
        "release script runs the EXE's --self-test from a fresh ZIP extraction.",
    ))


def main():
    if not SHOT.is_file():
        raise FileNotFoundError(f"{SHOT} is missing; run src/capture_ui.py first")
    pdf = canvas.Canvas(str(OUT), pagesize=A4)
    pdf.setTitle(f"{APP_NAME} - Product Guide")
    pdf.setAuthor(AUTHOR)
    page_one(pdf)
    pdf.showPage()
    page_two(pdf)
    pdf.showPage()
    pdf.save()
    print(OUT)


if __name__ == "__main__":
    main()
