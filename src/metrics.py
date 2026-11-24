"""Full-reference image quality metrics: MSE, PSNR and SSIM (Qt-free).

Used to compare Result with Original, e.g. to judge how well a filter removed
added noise. SSIM follows Wang et al. (2004) on luminance with an 11×11
Gaussian window (σ = 1.5), K1 = 0.01, K2 = 0.03, L = 255.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from operations.common import luminance


@dataclass(frozen=True)
class Quality:
    mse: float
    psnr: float          # dB; inf for identical images
    ssim: float          # 1 for identical images


def comparable(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    return a is not None and b is not None and a.shape[:2] == b.shape[:2]


def mse(a: np.ndarray, b: np.ndarray) -> float:
    difference = luminance(a).astype(np.float64) - luminance(b).astype(np.float64)
    return float(np.mean(difference * difference))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    error = mse(a, b)
    return math.inf if error == 0 else 10.0 * math.log10(255.0 ** 2 / error)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    x = luminance(a).astype(np.float64)
    y = luminance(b).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda image: cv2.GaussianBlur(image, (11, 11), 1.5)  # noqa: E731
    mu_x, mu_y = blur(x), blur(y)
    sigma_x = blur(x * x) - mu_x * mu_x
    sigma_y = blur(y * y) - mu_y * mu_y
    sigma_xy = blur(x * y) - mu_x * mu_y
    index = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
    return float(index.mean())


def quality(reference: np.ndarray, test: np.ndarray) -> Quality:
    if not comparable(reference, test):
        raise ValueError("Quality metrics need two images of the same size.")
    return Quality(mse(reference, test), psnr(reference, test), ssim(reference, test))
