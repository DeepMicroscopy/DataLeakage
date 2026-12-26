from typing import Optional

import cv2
import numpy as np


def pen_mask(rgb: np.ndarray) -> np.ndarray:
    """Blue/green marker ink and black marks. Purple hematoxylin has high
    blue *and* high red, so plain channel dominance would eat tissue --
    ink is only flagged where the dominant channel clears both others."""
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)

    blue = (b - np.maximum(r, g)) > 40
    green = (g - np.maximum(r, b)) > 40
    black = rgb.max(axis=-1) < 60
    return blue | green | black


def _drop_small_components(mask: np.ndarray, min_area: float) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == label] = 255
    return keep


def tissue_mask(
        rgb: np.ndarray,
        median_kernel: int = 7,
        close_kernel: int = 4,
        min_area_frac: float = 0.0005,
        hole_area_frac: float = 0.0005,
        filter_pen: bool = True,
) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    saturation = cv2.medianBlur(hsv[..., 1], median_kernel)
    _, mask = cv2.threshold(saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if filter_pen:
        mask[pen_mask(rgb)] = 0

    kernel = np.ones((close_kernel, close_kernel), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    mask = _drop_small_components(mask, min_area_frac * mask.size)
    holes = _drop_small_components(cv2.bitwise_not(mask), hole_area_frac * mask.size)
    return holes == 0


def tissue_contours(mask: np.ndarray) -> list:
    contours, _ = cv2.findContours(
        mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)
