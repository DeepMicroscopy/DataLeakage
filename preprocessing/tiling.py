from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import cv2
import h5py
import numpy as np

from preprocessing.readers import open_slide
from preprocessing.segmentation import tissue_contours, tissue_mask
from utils.config import config

COORDS = 'coords'

# Fallback when the scanner wrote no MPP tag but did record the objective.
OBJECTIVE_MPP = {80.0: 0.125, 40.0: 0.25, 20.0: 0.5, 10.0: 1.0}


@dataclass(frozen=True)
class TileSpec:
    patch_size: int = 256
    target_mpp: float = 0.5
    tissue_threshold: float = 0.5
    thumbnail_max: int = 2048
    median_kernel: int = 7
    close_kernel: int = 4
    min_area_frac: float = 0.0005
    hole_area_frac: float = 0.0005
    pen_filter: bool = True

    @classmethod
    def from_config(cls) -> 'TileSpec':
        get = lambda key, default: config.get(f'preprocessing.tiling.{key}', default)
        return cls(
            patch_size=get('patch_size', cls.patch_size),
            target_mpp=get('target_mpp', cls.target_mpp),
            tissue_threshold=get('tissue_threshold', cls.tissue_threshold),
            thumbnail_max=get('thumbnail_max', cls.thumbnail_max),
            median_kernel=get('median_kernel', cls.median_kernel),
            close_kernel=get('close_kernel', cls.close_kernel),
            min_area_frac=get('min_area_frac', cls.min_area_frac),
            hole_area_frac=get('hole_area_frac', cls.hole_area_frac),
            pen_filter=get('pen_filter', cls.pen_filter),
        )


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


MPP_KEYS = ('tiffslide.mpp-x', 'openslide.mpp-x', 'aperio.MPP', 'dicom.mpp-x')

OBJECTIVE_KEYS = ('tiffslide.objective-power', 'aperio.AppMag', 'dicom.objective-power')


def resolve_mpp(props: Mapping[str, Any]) -> Optional[float]:
    for key in MPP_KEYS:
        mpp = _as_float(props.get(key))
        if mpp:
            return mpp
    objective = next(
        (value for value in (_as_float(props.get(key)) for key in OBJECTIVE_KEYS) if value),
        None)
    return OBJECTIVE_MPP.get(objective) if objective else None


MAX_DECODE_PIXELS = 32_000_000


def thumbnail_level(level_dimensions: Sequence[tuple], thumbnail_max: int) -> int:
    level = 0
    for index, (width, height) in enumerate(level_dimensions):
        if max(width, height) >= thumbnail_max:
            level = index
        else:
            break
    return level


def read_thumbnail(slide, thumbnail_max: int) -> np.ndarray:
    scale = max(slide.dimensions) / thumbnail_max
    out_w = max(int(slide.dimensions[0] / scale), 1)
    out_h = max(int(slide.dimensions[1] / scale), 1)

    level = thumbnail_level(slide.level_dimensions, thumbnail_max)
    level_w, level_h = slide.level_dimensions[level]
    downsample = slide.level_downsamples[level]

    rows = max(1, int(MAX_DECODE_PIXELS // max(level_w, 1)))
    thumb = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    y = 0
    while y < level_h:
        height = min(rows, level_h - y)
        region = slide.read_region((0, int(y * downsample)), level, (level_w, height))
        strip = np.asarray(region.convert('RGB'))

        top = min(int(round(y * out_h / level_h)), out_h)
        bottom = min(int(round((y + height) * out_h / level_h)), out_h)
        if bottom > top:
            thumb[top:bottom] = cv2.resize(
                strip, (out_w, bottom - top), interpolation=cv2.INTER_AREA)
        y += height

    return thumb


def build_grid(
        dimensions: tuple,
        mask: np.ndarray,
        downsample: float,
        patch_level0: int,
        tissue_threshold: float,
) -> np.ndarray:
    width, height = dimensions
    xs = np.arange(0, width - patch_level0 + 1, patch_level0)
    ys = np.arange(0, height - patch_level0 + 1, patch_level0)
    if not len(xs) or not len(ys):
        return np.empty((0, 2), dtype=np.int64)

    integral = cv2.integral(mask.astype(np.uint8))

    grid_x, grid_y = np.meshgrid(xs, ys)
    coords = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

    mask_h, mask_w = mask.shape
    x0 = np.clip((coords[:, 0] / downsample).astype(int), 0, mask_w)
    y0 = np.clip((coords[:, 1] / downsample).astype(int), 0, mask_h)
    x1 = np.clip(((coords[:, 0] + patch_level0) / downsample).astype(int), 0, mask_w)
    y1 = np.clip(((coords[:, 1] + patch_level0) / downsample).astype(int), 0, mask_h)

    tissue = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    return coords[tissue / area >= tissue_threshold].astype(np.int64)


def write_patch_h5(path: Path, coords: np.ndarray, attrs: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as handle:
        dataset = handle.create_dataset(COORDS, data=coords, dtype='int64')
        for key, value in attrs.items():
            dataset.attrs[key] = value


def render_overlay(
        thumb: np.ndarray,
        mask: np.ndarray,
        coords: np.ndarray,
        patch_level0: int,
        downsample: float,
        out_path: Path,
):
    canvas = thumb.copy()
    cv2.drawContours(canvas, tissue_contours(mask), -1, (0, 200, 0), 2)
    size = max(int(patch_level0 / downsample), 1)
    for x, y in coords:
        origin = (int(x / downsample), int(y / downsample))
        corner = (origin[0] + size, origin[1] + size)
        cv2.rectangle(canvas, origin, corner, (60, 90, 220), 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def process_slide(
        slide_path: Path,
        out_path: Path,
        spec: TileSpec,
        extra_attrs: Optional[Dict[str, Any]] = None,
        qc_path: Optional[Path] = None,
) -> Dict[str, Any]:
    slide = open_slide(slide_path)
    try:
        mpp = resolve_mpp(slide.properties)
        if mpp is None:
            return {'status': 'no_mpp', 'n_patches': 0}

        patch_level0 = round(spec.patch_size * spec.target_mpp / mpp)

        thumb = read_thumbnail(slide, spec.thumbnail_max)

        mask = tissue_mask(
            thumb,
            median_kernel=spec.median_kernel,
            close_kernel=spec.close_kernel,
            min_area_frac=spec.min_area_frac,
            hole_area_frac=spec.hole_area_frac,
            filter_pen=spec.pen_filter,
        )
        downsample = slide.dimensions[0] / mask.shape[1]

        coords = build_grid(slide.dimensions, mask, downsample, patch_level0, spec.tissue_threshold)

        if not len(coords):
            return {'status': 'no_tissue', 'n_patches': 0, 'mpp': mpp, 'tissue_frac': round(float(mask.mean()), 4)}

        tissue_frac = round(float(mask.mean()), 4)
        write_patch_h5(out_path, coords, {
            'patch_size': spec.patch_size,
            'patch_level': 0,
            'patch_size_level0': patch_level0,
            'target_mpp': spec.target_mpp,
            'slide_mpp': mpp,
            'tissue_frac': tissue_frac,
            **(extra_attrs or {}),
        })

        if qc_path is not None:
            render_overlay(thumb, mask, coords, patch_level0, downsample, qc_path)

        return {
            'status': 'ok',
            'n_patches': int(len(coords)),
            'mpp': mpp,
            'patch_size_level0': patch_level0,
            'tissue_frac': tissue_frac,
        }
    finally:
        slide.close()
