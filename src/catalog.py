"""Typed operation descriptors shared by the UI and the processing layer.

The catalogue is declarative: every tool, its group, its explanation and the
range of every parameter live here. The UI generates controls from these
descriptors and ``engine.run_operation`` validates values against them before
the registered handler in ``operations`` runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PARAMETER_KINDS = ("int", "float", "choice", "bool")


@dataclass(frozen=True)
class Parameter:
    name: str
    label: str
    kind: str
    default: Any
    minimum: float = 0
    maximum: float = 0
    step: float = 1
    choices: tuple[str, ...] = ()
    odd: bool = False
    # Every (parameter, allowed values) pair must hold for this control to be
    # active. Inactive parameters keep their value but are ignored by handlers.
    enabled_when: tuple[tuple[str, tuple[Any, ...]], ...] = ()

    def is_enabled(self, values: dict[str, Any]) -> bool:
        return all(values.get(name) in allowed for name, allowed in self.enabled_when)


@dataclass(frozen=True)
class Operation:
    key: str
    label: str
    group: str
    explanation: str
    parameters: tuple[Parameter, ...] = ()
    # (x, y) parameter pairs in percent of the image size that a click on the
    # image can fill, in order (a seed point, or the four corners of a page).
    point_params: tuple[tuple[str, str], ...] = ()

    @property
    def picks_point(self) -> bool:
        return bool(self.point_params)


def num(name, label, default, minimum, maximum, step=1, kind="int", when=()):
    return Parameter(name, label, kind, default, minimum, maximum, step, enabled_when=when)


def real(name, label, default, minimum, maximum, step=0.05, when=()):
    return num(name, label, default, minimum, maximum, step, "float", when)


def odd(name, label, default, minimum, maximum, when=()):
    return Parameter(name, label, "int", default, minimum, maximum, 2, odd=True, enabled_when=when)


def choice(name, label, default, *choices, when=()):
    return Parameter(name, label, "choice", default, choices=choices, enabled_when=when)


def flag(name, label, default, when=()):
    return Parameter(name, label, "bool", default, enabled_when=when)


INTERPOLATION = ("Bilinear", "Nearest", "Bicubic")
SHAPES = ("Ellipse", "Rectangle", "Cross")


def interpolation():
    return choice("interpolation", "Interpolation", "Bilinear", *INTERPOLATION)


def kernel(default=5, minimum=3, maximum=31, label="Kernel size (odd)"):
    return odd("kernel", label, default, minimum, maximum)


def element(default_kernel=3, iterations=True):
    items = (kernel(default_kernel, 3, 31, "Element size (odd)"), choice("shape", "Element shape", "Ellipse", *SHAPES))
    return items + ((num("iterations", "Iterations", 1, 1, 10),) if iterations else ())


def scaling():
    return choice("scaling", "Display scaling", "Absolute", "Absolute", "Normalized")


def threshold_choice():
    return (
        choice("method", "Method", "Otsu", "Otsu", "Manual"),
        num("value", "Manual threshold", 128, 0, 255, when=(("method", ("Manual",)),)),
    )


ARITHMETIC = ("Add", "Subtract", "Absolute difference", "Multiply", "Divide", "Blend")
_CONSTANT = (("operand", ("Constant",)),)
_MANUAL = (("auto", (False,)),)

OPERATIONS = (
    # Chapter 2 / Basics ------------------------------------------------------
    Operation("gray", "Grayscale", "Basics", "Convert color to luminance: Y = 0.299R + 0.587G + 0.114B."),
    Operation("flip_h", "Flip horizontally", "Basics", "Reflect pixels left to right."),
    Operation("flip_v", "Flip vertically", "Basics", "Reflect pixels top to bottom."),
    Operation("rot_90_cw", "Rotate 90° clockwise", "Basics", "Exact quarter turn without interpolation."),
    Operation("rot_90_ccw", "Rotate 90° counterclockwise", "Basics", "Exact quarter turn without interpolation."),
    # Chapter 2 / Affine ------------------------------------------------------
    Operation("rotate", "Rotate by angle", "Affine transforms", "Affine rotation about the image center; positive angles turn counterclockwise.", (
        real("angle", "Angle (degrees)", 25, -180, 180, 1), interpolation(), flag("expand", "Expand canvas", True))),
    Operation("scale", "Scale X / Y", "Affine transforms", "Independent horizontal and vertical scale factors. Auto uses area averaging when shrinking.", (
        real("sx", "Scale X", 1.25, 0.1, 4), real("sy", "Scale Y", 1.25, 0.1, 4),
        choice("interpolation", "Interpolation", "Auto", "Auto", *INTERPOLATION))),
    Operation("translate", "Translate", "Affine transforms", "Move pixels by (dx, dy); optionally keep the whole shifted image.", (
        num("dx", "X offset (px)", 80, -3000, 3000), num("dy", "Y offset (px)", 50, -3000, 3000), flag("expand", "Expand canvas", False))),
    Operation("shear", "Shear X / Y", "Affine transforms", "Skew horizontally, vertically, or in both directions.", (
        real("sx", "X shear", 0.25, -1.5, 1.5), real("sy", "Y shear", 0.0, -1.5, 1.5), interpolation(),
        flag("expand", "Expand canvas", True),
        choice("pivot", "Pivot", "Center", "Center", "Top-left", when=(("expand", (False,)),)))),
    # Chapter 2 / Arithmetic and logic ----------------------------------------
    Operation("arithmetic", "Arithmetic", "Arithmetic & logic", "Combine Result with the Original image or a constant. The Original is resized to the current size when needed.", (
        choice("operation", "Operation", "Add", *ARITHMETIC),
        choice("operand", "Operand", "Original image", "Original image", "Constant"),
        num("constant", "Constant", 60, 0, 255, when=_CONSTANT + (("operation", ("Add", "Subtract", "Absolute difference", "Blend")),)),
        real("factor", "Factor", 1.5, 0.1, 8, when=_CONSTANT + (("operation", ("Multiply", "Divide")),)),
        real("alpha", "Result weight α", 0.5, 0, 1, when=(("operation", ("Blend",)),)))),
    Operation("logical", "Logical", "Arithmetic & logic", "Binary logic on Otsu masks of Result and the Original image.", (
        choice("operation", "Operation", "AND", "AND", "OR", "XOR", "NOT"),)),
    # Chapter 3 / Intensity ---------------------------------------------------
    Operation("negative", "Negative", "Intensity", "s = 255 − r; transparency is preserved."),
    Operation("log", "Log transform", "Intensity", "s = c · log(1 + r) with c = 255 / log 256; expands dark values."),
    Operation("gamma", "Gamma correction", "Intensity", "s = 255 · (r / 255)^γ; γ < 1 brightens, γ > 1 darkens.", (
        real("gamma", "Gamma γ", 0.8, 0.2, 3.0),)),
    Operation("stretch", "Contrast stretch", "Intensity", "Map the selected luminance percentiles to the full 0–255 range.", (
        real("low", "Low percentile", 1, 0, 49, 0.5), real("high", "High percentile", 99, 51, 100, 0.5))),
    Operation("piecewise", "Piecewise-linear stretch", "Intensity", "Three linear segments through (r1, s1) and (r2, s2).", (
        num("r1", "r1", 70, 0, 254), num("s1", "s1", 20, 0, 255), num("r2", "r2", 180, 1, 255), num("s2", "s2", 235, 0, 255))),
    Operation("level_slice", "Intensity-level slicing", "Intensity", "Highlight a luminance band; Binary also darkens everything else.", (
        num("low", "Band start", 100, 0, 255), num("high", "Band end", 180, 0, 255),
        choice("mode", "Mode", "Highlight", "Highlight", "Binary"))),
    Operation("bitplane", "Bit-plane slicing", "Intensity", "Show one bit plane of the luminance (7 = most significant).", (
        num("plane", "Bit plane", 7, 0, 7),)),
    # Chapter 3 / Spatial filters ---------------------------------------------
    Operation("box", "Mean / box", "Spatial filters", "Average neighbors in a square window.", (kernel(),)),
    Operation("gaussian", "Gaussian", "Spatial filters", "Weighted smoothing with a Gaussian kernel.", (
        kernel(), real("sigma", "Sigma (0 = auto)", 0, 0, 10, 0.1))),
    Operation("median", "Median", "Spatial filters", "Replace each pixel with its neighborhood median; removes salt-and-pepper noise.", (kernel(),)),
    Operation("laplacian", "Laplacian", "Spatial filters", "Second-derivative edge response of the luminance.", (
        kernel(3, 1, 7), scaling())),
    Operation("sobel_x", "Sobel X", "Spatial filters", "Horizontal derivative; vertical edges become bright.", (kernel(3, 1, 7), scaling())),
    Operation("sobel_y", "Sobel Y", "Spatial filters", "Vertical derivative; horizontal edges become bright.", (kernel(3, 1, 7), scaling())),
    Operation("gradient", "Gradient magnitude", "Spatial filters", "Edge strength √(gx² + gy²) with the selected first-order operator.", (
        choice("operator", "Operator", "Sobel", "Sobel", "Prewitt", "Roberts"), scaling())),
    Operation("laplacian_sharpen", "Laplacian sharpening", "Spatial filters", "g = f − c · ∇²f adds the second derivative back to sharpen detail.", (
        real("strength", "Strength c", 1.0, 0.1, 3),)),
    Operation("unsharp", "Unsharp masking", "Spatial filters", "g = f + k · (f − blur); k = 1 is unsharp masking, k > 1 is high-boost.", (
        real("sigma", "Blur sigma", 2.0, 0.3, 10, 0.1), real("amount", "Amount k", 1.0, 0.1, 5, 0.1))),
    # Chapter 3 / Histogram ---------------------------------------------------
    Operation("equalize", "Histogram equalization", "Histogram", "Equalize luminance (Y of YCrCb) while preserving color chroma."),
    Operation("clahe", "CLAHE", "Histogram", "Contrast-limited adaptive equalization in tiles; avoids over-amplified noise.", (
        real("clip", "Clip limit", 2.0, 0.5, 10, 0.5), num("tiles", "Tiles per side", 8, 2, 16))),
    # Chapter 4 / Morphology --------------------------------------------------
    Operation("threshold", "Binary threshold", "Morphology", "Produce a binary mask from luminance with a global or Otsu threshold.", (
        *threshold_choice(), flag("invert", "Invert foreground", False))),
    Operation("erode", "Erode", "Morphology", "Shrink bright structures; color input becomes grayscale.", element()),
    Operation("dilate", "Dilate", "Morphology", "Grow bright structures; color input becomes grayscale.", element()),
    Operation("open", "Open", "Morphology", "Erosion followed by dilation; removes small bright spots.", element()),
    Operation("close", "Close", "Morphology", "Dilation followed by erosion; fills small dark gaps.", element()),
    Operation("morph_gradient", "Morphological gradient", "Morphology", "Dilation minus erosion; outlines object boundaries.", element(3, False)),
    Operation("tophat", "Top-hat", "Morphology", "Image minus its opening; extracts small bright details.", element(15, False)),
    Operation("blackhat", "Black-hat", "Morphology", "Closing minus the image; extracts small dark details.", element(15, False)),
    # Chapter 4 / Binary morphological algorithms -------------------------------
    Operation("hit_or_miss", "Hit-or-miss", "Binary morphology", "Find exact foreground/background patterns in the binary mask (Otsu if needed).", (
        choice("pattern", "Pattern", "Corners", "Corners", "End points", "Isolated points"),)),
    Operation("boundary", "Boundary extraction", "Binary morphology", "β(A) = A − (A ⊖ B): one-element-thick object outlines.", (
        kernel(3, 3, 15, "Element size (odd)"),)),
    Operation("hole_fill", "Hole filling", "Binary morphology", "Fill background regions that do not touch the image border."),
    Operation("convex_hull", "Convex hull", "Binary morphology", "Smallest convex polygon around each object.", (
        choice("mode", "Mode", "Filled", "Filled", "Outline"), num("min_area", "Minimum area (px)", 20, 0, 1000000))),
    Operation("skeleton", "Skeleton", "Binary morphology", "Lantuéjoul skeleton: union of erosions minus their openings."),
    Operation("thinning", "Thinning", "Binary morphology", "Zhang–Suen thinning to one-pixel-wide, connected center lines."),
    # Chapter 5 / Segmentation ------------------------------------------------
    Operation("adaptive", "Adaptive threshold", "Segmentation", "Compute a local threshold for uneven lighting.", (
        choice("method", "Method", "Gaussian", "Gaussian", "Mean"), odd("block", "Block size (odd)", 15, 3, 99),
        real("offset", "Offset C", 3, -30, 30, 1))),
    Operation("local_threshold", "Niblack / Sauvola", "Segmentation", "Local thresholds from window mean m and deviation σ: Niblack m + kσ, Sauvola m(1 + k(σ/128 − 1)).", (
        choice("method", "Method", "Sauvola", "Sauvola", "Niblack"), odd("window", "Window (odd)", 25, 3, 151),
        real("k", "k", 0.2, -1, 1, 0.05))),
    Operation("canny", "Canny edges", "Segmentation", "Detect thin edges using two hysteresis thresholds.", (
        num("low", "Low threshold", 60, 0, 254), num("high", "High threshold", 150, 1, 255), kernel(5, 3, 15, "Gaussian kernel (odd)"))),
    Operation("hough_lines", "Hough lines", "Segmentation", "Probabilistic Hough transform on Canny edges; detected lines are drawn in red.", (
        num("votes", "Vote threshold", 80, 10, 500), num("min_length", "Minimum length (px)", 40, 5, 2000),
        num("max_gap", "Maximum gap (px)", 8, 0, 200))),
    Operation("components", "Connected components", "Segmentation", "Label foreground regions with distinct colors; background stays dark.", (
        *threshold_choice(), num("min_area", "Minimum area (px)", 10, 1, 1000000))),
    Operation("region_grow", "Region growing", "Segmentation", "Grow a region from a seed while luminance stays within the tolerance. Click an image to place the seed.", (
        real("seed_x", "Seed X (%)", 50, 0, 100, 0.5), real("seed_y", "Seed Y (%)", 50, 0, 100, 0.5),
        num("tolerance", "Tolerance", 20, 0, 128), choice("connectivity", "Connectivity", "8", "8", "4")),
        point_params=(("seed_x", "seed_y"),)),
    Operation("watershed", "Watershed", "Segmentation", "Marker-controlled watershed: Otsu mask, distance-transform markers and region boundaries.", (
        real("foreground", "Marker level", 0.7, 0.1, 0.95), flag("invert", "Dark objects", False))),
    # Chapter 6 / Color -------------------------------------------------------
    Operation("color_space", "Color space channels", "Color processing", "Show one channel of HSV, HSI, Lab or YCrCb as an 8-bit image.", (
        choice("space", "Color space", "HSV", "HSV", "HSI", "Lab", "YCrCb"),
        choice("channel", "Channel", "Channel 1", "Channel 1", "Channel 2", "Channel 3"))),
    Operation("white_balance", "Gray-world white balance", "Color processing", "Balance channel means to reduce color casts while preserving transparency."),
    Operation("hue_mask", "HSV hue selection", "Color processing", "Keep pixels inside a chosen hue interval; other pixels become black.", (
        num("hue_low", "Hue start (0–179)", 0, 0, 179), num("hue_high", "Hue end (0–179)", 20, 0, 179),
        num("saturation", "Minimum saturation", 50, 0, 255))),
    Operation("color_slice", "RGB color slicing", "Color processing", "Keep colors within a radius of a reference color; others become neutral gray.", (
        num("red", "Reference R", 200, 0, 255), num("green", "Reference G", 40, 0, 255), num("blue", "Reference B", 40, 0, 255),
        num("radius", "Radius", 90, 1, 442))),
    Operation("skin", "Skin-tone regions", "Color processing", "Keep pixels whose YCrCb chroma falls in a typical skin range.", (
        num("cr_low", "Cr minimum", 133, 0, 255), num("cr_high", "Cr maximum", 173, 0, 255),
        num("cb_low", "Cb minimum", 77, 0, 255), num("cb_high", "Cb maximum", 127, 0, 255))),
    Operation("color_edges", "Color edges", "Color processing", "Maximum Sobel gradient over the B, G and R channels; finds edges between equal-brightness colors.", (scaling(),)),
    Operation("pseudocolor", "False-color map", "Color processing", "Assign display colors to luminance using a preset color map.", (
        choice("palette", "Palette", "Turbo", "Turbo", "Viridis", "Inferno", "Jet", "Bone"),)),
    Operation("kmeans", "Lab color clusters", "Color processing", "Quantize colors with K-means in perceptual Lab space.", (
        num("clusters", "Color clusters", 5, 2, 12),)),
    # Noise and restoration ----------------------------------------------------
    Operation("add_noise", "Add noise", "Noise & restoration", "Add reproducible Gaussian or salt-and-pepper noise to test filters; the seed fixes the pattern.", (
        choice("noise", "Noise type", "Gaussian", "Gaussian", "Salt & pepper"),
        real("sigma", "Sigma", 20, 1, 80, 1, when=(("noise", ("Gaussian",)),)),
        real("amount", "Amount (%)", 5, 0.5, 30, 0.5, when=(("noise", ("Salt & pepper",)),)),
        num("seed", "Seed", 4360, 0, 9999))),
    Operation("bilateral", "Bilateral filter", "Noise & restoration", "Edge-preserving smoothing: neighbors are weighted by distance and by similarity.", (
        num("diameter", "Diameter (px)", 9, 3, 25), real("sigma_color", "Color sigma", 50, 5, 150, 1),
        real("sigma_space", "Space sigma", 7, 1, 50, 1))),
    Operation("nl_means", "Non-local means", "Noise & restoration", "Average similar patches from the neighborhood; strong denoising that keeps texture.", (
        real("strength", "Strength h", 10, 1, 30, 0.5),)),
    # Document digitization ----------------------------------------------------
    Operation("perspective", "Perspective correction", "Document", "Map four corners to a flat rectangle. Click the corners on the image in order: top-left, top-right, bottom-right, bottom-left, or let the page be found automatically (also in batch runs).", (
        flag("auto", "Find the page automatically", False),
        real("x1", "Top-left X (%)", 0, -25, 125, 0.1, when=_MANUAL), real("y1", "Top-left Y (%)", 0, -25, 125, 0.1, when=_MANUAL),
        real("x2", "Top-right X (%)", 100, -25, 125, 0.1, when=_MANUAL), real("y2", "Top-right Y (%)", 0, -25, 125, 0.1, when=_MANUAL),
        real("x3", "Bottom-right X (%)", 100, -25, 125, 0.1, when=_MANUAL), real("y3", "Bottom-right Y (%)", 100, -25, 125, 0.1, when=_MANUAL),
        real("x4", "Bottom-left X (%)", 0, -25, 125, 0.1, when=_MANUAL), real("y4", "Bottom-left Y (%)", 100, -25, 125, 0.1, when=_MANUAL),
        choice("output", "Output shape", "Measured", "Measured", "A4 portrait", "A4 landscape")),
        point_params=(("x1", "y1"), ("x2", "y2"), ("x3", "y3"), ("x4", "y4"))),
    Operation("deskew", "Deskew", "Document", "Estimate the text angle from horizontal projection profiles and rotate it level.", (
        num("max_angle", "Search range (±°)", 15, 1, 45), choice("fill", "Fill", "White", "White", "Black", "Edge"))),
    Operation("document_clean", "Document cleanup", "Document", "Divide by the estimated paper background to remove shadows; optionally binarize with Sauvola.", (
        odd("background", "Background size (odd)", 51, 15, 151), choice("mode", "Mode", "Binary", "Binary", "Grayscale"),
        real("k", "k", 0.15, 0.05, 0.5, when=(("mode", ("Binary",)),)))),
)
BY_KEY = {op.key: op for op in OPERATIONS}
GROUPS = tuple(dict.fromkeys(op.group for op in OPERATIONS))


def defaults(key: str) -> dict[str, Any]:
    return {item.name: item.default for item in BY_KEY[key].parameters}


def validate_catalog(operations: tuple[Operation, ...] = OPERATIONS) -> None:
    keys: set[str] = set()
    for operation in operations:
        if not operation.key or operation.key in keys:
            raise ValueError(f"Duplicate or empty operation key: {operation.key}")
        keys.add(operation.key)
        names = {parameter.name for parameter in operation.parameters}
        if len(names) != len(operation.parameters) or "" in names:
            raise ValueError(f"Duplicate or empty parameter in {operation.key}")
        for pair in operation.point_params:
            if not set(pair) <= names:
                raise ValueError(f"{operation.key} has point parameters that do not exist: {pair}")
        for parameter in operation.parameters:
            where = f"{operation.key}.{parameter.name}"
            if parameter.kind not in PARAMETER_KINDS:
                raise ValueError(f"Unknown parameter kind: {parameter.kind}")
            if parameter.kind in ("int", "float"):
                if not parameter.minimum <= parameter.default <= parameter.maximum or parameter.step <= 0:
                    raise ValueError(f"Invalid range for {where}")
                if parameter.odd and (parameter.default % 2 != 1 or parameter.minimum % 2 != 1 or parameter.maximum % 2 != 1):
                    raise ValueError(f"Odd parameter {where} needs odd default and bounds")
            elif parameter.kind == "choice":
                if parameter.default not in parameter.choices or len(set(parameter.choices)) != len(parameter.choices):
                    raise ValueError(f"Invalid choices for {where}")
            for name, allowed in parameter.enabled_when:
                if name not in names or name == parameter.name or not allowed:
                    raise ValueError(f"Invalid condition on {where}")


validate_catalog()
