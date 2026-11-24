"""Qt-independent processing facade: validation, dispatch, image I/O, histograms.

Algorithms live in the ``operations`` package; this module validates inputs
against ``catalog`` descriptors and forwards to the registered handler.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from catalog import BY_KEY, OPERATIONS
from operations import HANDLERS, LUTS, Context, OperationResult
from operations.common import MAX_PIXELS, luminance, split_alpha

OPEN_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
SAVE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Only 8-bit images are supported.")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
        raise ValueError("Image must be grayscale, BGR, or BGRA.")
    if image.size == 0 or image.shape[0] * image.shape[1] > MAX_PIXELS:
        raise ValueError("Image is empty or exceeds the 24 megapixel safety limit.")


def validate_handlers() -> None:
    """Every catalogue entry needs exactly one handler and vice versa."""
    catalogue, handlers = set(BY_KEY), set(HANDLERS)
    if catalogue != handlers:
        raise RuntimeError(f"Catalogue/handler mismatch: {sorted(catalogue ^ handlers)}")


validate_handlers()


def resolve_parameters(key: str, values: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge defaults with user values and validate them against the catalogue."""
    if key not in BY_KEY:
        raise ValueError("Unknown operation.")
    op = BY_KEY[key]
    params = {item.name: item.default for item in op.parameters}
    unknown = set(values or {}) - set(params)
    if unknown:
        raise ValueError("Unknown parameter.")
    params.update(values or {})
    for item in op.parameters:
        value = params[item.name]
        if item.kind == "bool":
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError("Invalid parameter value.")
            params[item.name] = bool(value)
        elif item.kind == "choice":
            if value not in item.choices:
                raise ValueError("Invalid parameter value.")
        else:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                raise ValueError("Invalid parameter value.")
            if not item.minimum <= value <= item.maximum:
                raise ValueError("A parameter is outside its allowed range.")
            if item.kind == "int":
                if int(value) != value:
                    raise ValueError("A parameter must be a whole number.")
                params[item.name] = int(value)
                if item.odd and params[item.name] % 2 != 1:
                    raise ValueError("Kernel size must be odd.")
            else:
                params[item.name] = float(value)
    return params


Roi = tuple[int, int, int, int]       # x, y, width, height in pixels of the input image


def _channels(image: np.ndarray) -> int:
    return 1 if image.ndim == 2 else image.shape[2]


def _to_channels(image: np.ndarray, channels: int) -> np.ndarray:
    """Promote gray → BGR → BGRA (opaque) without losing information."""
    if _channels(image) == channels:
        return image
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    color = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return np.dstack((color, np.full(color.shape[:2], 255, np.uint8)))


def clip_roi(roi: Roi | None, shape: tuple[int, ...]) -> Roi | None:
    """Clip a rectangle to the image; None when it is missing or smaller than 2×2."""
    if roi is None:
        return None
    x, y, w, h = (int(round(value)) for value in roi)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(shape[1], x + w), min(shape[0], y + h)
    return (x0, y0, x1 - x0, y1 - y0) if x1 - x0 >= 2 and y1 - y0 >= 2 else None


def composite_roi(before: np.ndarray, after: np.ndarray, roi: Roi) -> np.ndarray:
    """Keep ``before`` outside ``roi`` and ``after`` inside it.

    Both images are promoted to the richer pixel format (gray < BGR < BGRA) so
    neither the processed region nor the untouched surroundings lose data.
    """
    channels = max(_channels(before), _channels(after))
    out = _to_channels(before, channels).copy()
    x, y, w, h = roi
    out[y:y + h, x:x + w] = _to_channels(after, channels)[y:y + h, x:x + w]
    return out


def run_operation(image: np.ndarray, key: str, values: dict[str, Any] | None = None,
                  original: np.ndarray | None = None, roi: Roi | None = None) -> OperationResult:
    """Validate, run the handler and validate its output. The input is never modified.

    With a region of interest the tool runs on the whole image (so filters see
    real neighbors at the region edge) and only the region is replaced. Tools
    that change the image size ignore the region and say so in ``info``.
    """
    validate_image(image)
    params = resolve_parameters(key, values)
    result = HANDLERS[key](image, params, Context(original=original))
    if isinstance(result, np.ndarray):
        result = OperationResult(result)
    validate_image(result.image)
    output, info = result.image, dict(result.info)
    region = clip_roi(roi, image.shape)
    if region is not None:
        if output.shape[:2] == image.shape[:2]:
            output = composite_roi(image, output, region)
        else:
            info = {"message": "The region of interest was ignored because this tool changes the image size."}
    return OperationResult(np.ascontiguousarray(output), info)


def apply_operation(image: np.ndarray, key: str, values: dict[str, Any] | None = None,
                    original: np.ndarray | None = None, roi: Roi | None = None) -> np.ndarray:
    return run_operation(image, key, values, original, roi).image


def transfer_curve(image: np.ndarray, key: str, values: dict[str, Any] | None = None) -> np.ndarray | None:
    """The 256-entry mapping s = T(r) of a point operation, or None for other tools."""
    if key not in LUTS:
        return None
    return LUTS[key](image, resolve_parameters(key, values))


def is_point_operation(key: str) -> bool:
    return key in LUTS


# --------------------------------------------------------------------------- I/O

def _to_8bit(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        return (image >> 8).astype(np.uint8)
    if np.issubdtype(image.dtype, np.floating):
        finite = np.nan_to_num(image.astype(np.float64))
        peak = 1.0 if finite.max(initial=0) <= 1.0 else 255.0
        return np.clip(np.rint(finite * (255.0 / peak)), 0, 255).astype(np.uint8)
    raise ValueError("Only 8-bit images are supported.")


def _has_exif_container(data: np.ndarray) -> bool:
    head = data[:4].tobytes()
    return head[:2] == b"\xff\xd8" or head in (b"II*\x00", b"MM\x00*") or (head == b"RIFF" and data[8:12].tobytes() == b"WEBP")


def load_image(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError("The selected file is not a supported image.")
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("The selected file is not a supported image.")
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    if image.ndim == 3 and image.shape[2] == 2:            # gray + alpha
        image = cv2.merge((image[:, :, 0],) * 3 + (image[:, :, 1],))
    image = _to_8bit(image)
    has_alpha = image.ndim == 3 and image.shape[2] == 4
    if not has_alpha and _has_exif_container(data):
        # IMREAD_UNCHANGED ignores the EXIF orientation; the color/gray flags apply it.
        oriented = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if image.ndim == 2 else cv2.IMREAD_COLOR)
        if oriented is not None:
            image = oriented
    image = np.ascontiguousarray(image)
    validate_image(image)
    return image


def save_image(path: str | Path, image: np.ndarray, quality: int = 95) -> None:
    validate_image(image)
    destination = Path(path)
    extension = destination.suffix.lower()
    if extension not in SAVE_EXTENSIONS:
        raise ValueError("Use PNG, JPEG, BMP, TIFF, or WebP for export.")
    if extension in (".jpg", ".jpeg") and image.ndim == 3 and image.shape[2] == 4:
        raise ValueError("JPEG cannot preserve transparency; choose PNG or TIFF.")
    options: list[int] = []
    if extension in (".jpg", ".jpeg"):
        options = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    elif extension == ".webp":
        options = [cv2.IMWRITE_WEBP_QUALITY, int(quality)]
    ok, buffer = cv2.imencode(extension, image, options)
    if not ok:
        raise ValueError("Could not encode the result image.")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.stem}.", suffix=extension, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(buffer.tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# --------------------------------------------------------------------------- histograms

def _visible(image: np.ndarray) -> np.ndarray | None:
    return image[:, :, 3] > 0 if image.ndim == 3 and image.shape[2] == 4 else None


def histogram(image: np.ndarray) -> np.ndarray:
    """256-bin luminance histogram; fully transparent pixels are excluded."""
    gray = luminance(image)
    visible = _visible(image)
    return np.bincount(gray[visible].ravel() if visible is not None else gray.ravel(), minlength=256)


def channel_histograms(image: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel histograms keyed "B", "G", "R" (or "L" for grayscale)."""
    color, _ = split_alpha(image)
    visible = _visible(image)
    if color.ndim == 2:
        return {"L": histogram(image)}
    result = {}
    for index, name in enumerate("BGR"):
        channel = color[:, :, index]
        values = channel[visible] if visible is not None else channel.ravel()
        result[name] = np.bincount(values.ravel(), minlength=256)
    return result


__all__ = ["OPERATIONS", "BY_KEY", "MAX_PIXELS", "OperationResult", "apply_operation", "run_operation",
           "transfer_curve", "is_point_operation", "load_image", "save_image", "histogram",
           "channel_histograms", "validate_image", "resolve_parameters", "luminance"]
