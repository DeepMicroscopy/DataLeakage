import zlib
from typing import Callable, Dict

import numpy as np
from PIL import Image, ImageFilter

NONE = 'none'
IDENTITY = 'identity'
GEOM = 'geom'
STAIN = 'stain'
STRONG = 'strong'

ENCODED = (GEOM, STAIN, STRONG)
CONDITIONS = (IDENTITY,) + ENCODED

DEFAULT_SEED = 42

STAIN_SIGMA = 0.05
STRONG_SIGMA = 0.2
STRONG_JITTER = 0.2
STRONG_BLUR_P = 0.5
STRONG_BLUR_SIGMA = (0.1, 1.0)

# Ruifrok & Johnston H&E-DAB stain vectors, as in skimage.color.rgb2hed
RGB_FROM_HED = np.array([
    [0.65, 0.70, 0.29],
    [0.07, 0.99, 0.11],
    [0.27, 0.57, 0.78],
])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)
EPS = 1e-6

Augmentation = Callable[[Image.Image, np.random.Generator], Image.Image]


def tile_rng(seed: int, slide_name: str, index: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(slide_name.encode()), index])


def dihedral_turn(rng: np.random.Generator) -> int:
    return int(rng.integers(1, 8))


def turn_array(array: np.ndarray, turn: int) -> np.ndarray:
    array = np.rot90(array, turn % 4)
    if turn >= 4:
        array = array[:, ::-1]
    return np.ascontiguousarray(array)


def dihedral(patch: Image.Image, rng: np.random.Generator) -> Image.Image:
    return Image.fromarray(turn_array(np.asarray(patch), dihedral_turn(rng)))


def hed_jitter(patch: Image.Image, rng: np.random.Generator, sigma: float) -> Image.Image:
    rgb = np.asarray(patch, dtype=np.float64) / 255.0
    stains = -np.log(np.clip(rgb, EPS, 1.0)) @ HED_FROM_RGB
    alpha = rng.uniform(1 - sigma, 1 + sigma, size=3)
    beta = rng.uniform(-sigma, sigma, size=3)
    rgb = np.exp(-((stains * alpha + beta) @ RGB_FROM_HED))
    return Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8))


def intensity_jitter(patch: Image.Image, rng: np.random.Generator, amount: float) -> Image.Image:
    array = np.asarray(patch, dtype=np.float32)
    brightness = rng.uniform(1 - amount, 1 + amount)
    contrast = rng.uniform(1 - amount, 1 + amount)
    mean = array.mean()
    array = (array - mean) * contrast + mean * brightness
    return Image.fromarray(np.clip(array, 0, 255).round().astype(np.uint8))


def blur(patch: Image.Image, rng: np.random.Generator) -> Image.Image:
    if rng.random() >= STRONG_BLUR_P:
        return patch
    return patch.filter(ImageFilter.GaussianBlur(float(rng.uniform(*STRONG_BLUR_SIGMA))))


def stain(patch: Image.Image, rng: np.random.Generator) -> Image.Image:
    return hed_jitter(patch, rng, STAIN_SIGMA)


def strong_colour(patch: Image.Image, rng: np.random.Generator) -> Image.Image:
    patch = hed_jitter(patch, rng, STRONG_SIGMA)
    patch = intensity_jitter(patch, rng, STRONG_JITTER)
    return blur(patch, rng)


def strong(patch: Image.Image, rng: np.random.Generator) -> Image.Image:
    return strong_colour(dihedral(patch, rng), rng)


AUGMENTATIONS: Dict[str, Augmentation] = {GEOM: dihedral, STAIN: stain, STRONG: strong}


def augmentation(name: str) -> Augmentation:
    if name not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation '{name}'; expected one of {sorted(AUGMENTATIONS)}")
    return AUGMENTATIONS[name]
