from typing import Tuple

import cv2
import numpy as np

from preprocessing.scc.cohort import BACKGROUND

ROTATION_P = 0.2
SCALE_P = 0.2
SCALE_RANGE = (0.7, 1.4)
NOISE_P = 0.1
NOISE_VARIANCE = (0.0, 0.1)
BLUR_P = 0.2
BLUR_SIGMA = (0.5, 1.0)
BRIGHTNESS_P = 0.15
BRIGHTNESS_RANGE = (0.75, 1.25)
CONTRAST_P = 0.15
CONTRAST_RANGE = (0.75, 1.25)
LOW_RES_P = 0.25
LOW_RES_ZOOM = (0.5, 1.0)
GAMMA_P = 0.3
GAMMA_INVERTED_P = 0.1
GAMMA_RANGE = (0.7, 1.5)
MIRROR_P = 0.5
P_PER_CHANNEL = 0.5
EPS = 1e-7


def _around_one(rng: np.random.Generator, low: float, high: float) -> float:
    if low < 1 and rng.random() < 0.5:
        return float(rng.uniform(low, 1))
    return float(rng.uniform(max(low, 1), high))


def spatial(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    angle = rng.uniform(-180, 180) if rng.random() < ROTATION_P else 0.0
    scale = _around_one(rng, *SCALE_RANGE) if rng.random() < SCALE_P else 1.0
    if not angle and scale == 1.0:
        return image, mask

    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, scale)
    image = cv2.warpAffine(
        image, matrix, (width, height),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0
    )
    mask = cv2.warpAffine(
        mask, matrix, (width, height),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(BACKGROUND)
    )
    return image, mask


def gaussian_noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= NOISE_P:
        return image
    sigma = float(np.sqrt(rng.uniform(*NOISE_VARIANCE)))
    return image + rng.normal(0.0, sigma, size=image.shape).astype(np.float32)


def gaussian_blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= BLUR_P:
        return image
    out = image.copy()
    for channel in range(image.shape[2]):
        if rng.random() >= P_PER_CHANNEL:
            continue
        sigma = float(rng.uniform(*BLUR_SIGMA))
        out[:, :, channel] = cv2.GaussianBlur(image[:, :, channel], (0, 0), sigma)
    return out


def brightness(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= BRIGHTNESS_P:
        return image
    factor = rng.uniform(*BRIGHTNESS_RANGE, size=image.shape[2]).astype(np.float32)
    return image * factor


def contrast(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= CONTRAST_P:
        return image
    out = image.copy()
    for channel in range(image.shape[2]):
        values = out[:, :, channel]
        mean, low, high = values.mean(), values.min(), values.max()
        factor = _around_one(rng, *CONTRAST_RANGE)
        out[:, :, channel] = np.clip((values - mean) * factor + mean, low, high)
    return out


def low_resolution(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() >= LOW_RES_P:
        return image
    height, width = image.shape[:2]
    out = image.copy()
    for channel in range(image.shape[2]):
        if rng.random() >= P_PER_CHANNEL:
            continue
        zoom = float(rng.uniform(*LOW_RES_ZOOM))
        small = (max(1, round(width * zoom)), max(1, round(height * zoom)))
        coarse = cv2.resize(image[:, :, channel], small, interpolation=cv2.INTER_NEAREST)
        out[:, :, channel] = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    return out


def gamma(image: np.ndarray, rng: np.random.Generator, invert: bool = False) -> np.ndarray:
    out = -image if invert else image.copy()
    for channel in range(out.shape[2]):
        values = out[:, :, channel]
        mean, deviation = values.mean(), values.std()
        low, span = values.min(), values.max() - values.min()
        power = _around_one(rng, *GAMMA_RANGE)
        values = np.power((values - low) / (span + EPS), power) * span + low
        values = (values - values.mean()) / (values.std() + EPS) * deviation + mean
        out[:, :, channel] = values
    return -out if invert else out


def mirror(
        image: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    for axis in (0, 1):
        if rng.random() < MIRROR_P:
            image, mask = np.flip(image, axis), np.flip(mask, axis)
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def augment(
        image: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    image, mask = spatial(image, mask, rng)
    image = gaussian_noise(image, rng)
    image = gaussian_blur(image, rng)
    image = brightness(image, rng)
    image = contrast(image, rng)
    image = low_resolution(image, rng)
    if rng.random() < GAMMA_INVERTED_P:
        image = gamma(image, rng, invert=True)
    if rng.random() < GAMMA_P:
        image = gamma(image, rng)
    return mirror(image, mask, rng)
