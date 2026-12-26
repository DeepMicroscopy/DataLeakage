import csv
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from data.pipelines.scc import SegmentationSpec
from data.pipelines.scc.dataset import EPS, normalise, to_tensor
from preprocessing.readers import open_slide
from preprocessing.scc.catch import CATCH_CLASS_INDEX, TISSUE_INDICES, CatchCohort, CatchSlide, catch_scale, catch_tag
from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES, NUM_CLASSES
from preprocessing.scc.tiling import TISSUE_THRESHOLD_GREY, TileSpec, rasterize, read_polygons
from training.unet import UNetPlan, apply_postprocessing, confusion
from training.unet.metrics import class_key
from training.unet.predict import InferenceSettings, available_folds, build_predictor, load_postprocessing
from training.unet.trainer import plan_directory
from utils.config import config
from utils.logger import logger

SPLITS = ('tile-wise', 'slide-wise', 'sample-wise', 'scanner-wise')
MAX_TILES = 200
STAT_CELLS = 256
THUMB_DOWNSAMPLE = 32
THUMB_CELL = 8
RAW, POST = 'raw', 'post'
METRICS = ('dice', 'iou', 'pixel_acc')
LEVEL = 95.0


def catch_dir(model_name: str) -> Path:
    tag = catch_tag(config.get('scc.tiling.target_mpp', 0.5))
    return config.output_dir / 'results' / config.get('scc.cohort', 'CanineSCC') / 'external' / tag / model_name


def slides_dir(model_name: str) -> Path:
    return catch_dir(model_name) / 'slides'


class SplitModel:
    def __init__(self, split: str, model_name: str, plan: UNetPlan, settings: InferenceSettings, k_folds: int):
        spec = SegmentationSpec.from_config(split=split).with_plan(plan)
        folds = available_folds(model_name, spec.cohort, split, k_folds)
        if len(folds) < k_folds:
            raise FileNotFoundError(f'{split}: only folds {folds} of {k_folds} are trained')
        self.split = split
        self.patch_size = tuple(int(size) for size in spec.patch_size)
        self.predictor = build_predictor(folds, plan, spec, model_name, settings)
        self.postprocessing = load_postprocessing(model_name, spec.cohort, split)
        if self.postprocessing is None:
            logger.warning(f'{split}: no saved postprocessing decision, the postprocessed scores equal the raw ones')


def _level_for(downsamples: Sequence[float], wanted: float) -> int:
    usable = [i for i, value in enumerate(downsamples) if value <= wanted]
    return max(usable, key=lambda i: downsamples[i]) if usable else 0


class SlideReader:
    def __init__(self, slide: CatchSlide, spec: TileSpec):
        self.slide = slide
        self.spec = spec
        self.scale = catch_scale(slide, spec.target_mpp)
        self.width, self.height = round(slide.width * self.scale), round(slide.height * self.scale)
        self.cols, self.rows = self.width // spec.patch_size, self.height // spec.patch_size
        self.handle = open_slide(slide.path)
        downsamples = list(self.handle.level_downsamples)
        self.level = _level_for(downsamples, 1.0 / self.scale)
        self.downsample = downsamples[self.level]

    def close(self):
        self.handle.close()

    def tile(self, col: int, row: int) -> np.ndarray:
        size = self.spec.patch_size
        origin = (round(col * size / self.scale), round(row * size / self.scale))
        extent = round(size / self.scale)
        inside = (min(extent, self.slide.width - origin[0]), min(extent, self.slide.height - origin[1]))
        side = max(1, round(extent / self.downsample))
        read = (min(side, max(1, round(inside[0] / self.downsample))),
                min(side, max(1, round(inside[1] / self.downsample))))
        region = np.full((side, side, 3), 255, dtype=np.uint8)
        region[:read[1], :read[0]] = np.asarray(self.handle.read_region(origin, self.level, read).convert('RGB'))
        return cv2.resize(region, (size, size), interpolation=cv2.INTER_AREA)

    def tissue(self) -> np.ndarray:
        downsamples = list(self.handle.level_downsamples)
        level = _level_for(downsamples, THUMB_DOWNSAMPLE)
        width, height = self.handle.level_dimensions[level]
        thumb = np.asarray(self.handle.read_region((0, 0), level, (width, height)).convert('RGB'))
        covered = (round(self.cols * self.spec.patch_size / self.scale / downsamples[level]),
                   round(self.rows * self.spec.patch_size / self.scale / downsamples[level]))
        thumb = thumb[:covered[1], :covered[0]]
        tissue = (cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY) < TISSUE_THRESHOLD_GREY).astype(np.float32)
        tissue = cv2.resize(tissue, (self.cols * THUMB_CELL, self.rows * THUMB_CELL), interpolation=cv2.INTER_AREA)
        return tissue.reshape(self.rows, THUMB_CELL, self.cols, THUMB_CELL).mean(axis=(1, 3))


def labelled_cells(mask: np.ndarray, rows: int, cols: int, size: int) -> np.ndarray:
    grid = mask[:rows * size, :cols * size].reshape(rows, size, cols, size)
    return grid.max(axis=(1, 3)) > BACKGROUND


def slide_rng(seed: int, key: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(key.encode('utf-8'))])


def statistics(reader: SlideReader, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    cells = rng.choice(reader.rows * reader.cols, size=min(STAT_CELLS, reader.rows * reader.cols), replace=False)
    total = np.zeros(3)
    squares = np.zeros(3)
    pixels = 0
    for cell in cells:
        tile = reader.tile(int(cell % reader.cols), int(cell // reader.cols)).astype(np.float64) / 255.0
        total += tile.sum(axis=(0, 1))
        squares += (tile ** 2).sum(axis=(0, 1))
        pixels += tile.shape[0] * tile.shape[1]
    mean = total / pixels
    deviation = np.sqrt(np.maximum(squares / pixels - mean ** 2, 0.0))
    return mean.astype(np.float32), deviation.astype(np.float32) + EPS


def fit_to_patch(image: np.ndarray, label: np.ndarray, patch: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    height, width = label.shape
    top, left = max(0, height - patch[0]) // 2, max(0, width - patch[1]) // 2
    image, label = image[top:top + patch[0], left:left + patch[1]], label[top:top + patch[0], left:left + patch[1]]
    deficit = (max(0, patch[0] - label.shape[0]), max(0, patch[1] - label.shape[1]))
    if any(deficit):
        pad = ((deficit[0] // 2, deficit[0] - deficit[0] // 2), (deficit[1] // 2, deficit[1] - deficit[1] // 2))
        image = np.pad(image, pad + ((0, 0),), mode='constant', constant_values=0.0)
        label = np.pad(label, pad, mode='constant', constant_values=BACKGROUND)
    return image, label


@torch.inference_mode()
def predict_slide(
        cohort: CatchCohort,
        slide: CatchSlide,
        models: List[SplitModel],
        spec: TileSpec,
        max_tiles: int,
        seed: int
) -> Dict[str, np.ndarray]:
    reader = SlideReader(slide, spec)
    try:
        mask = rasterize(read_polygons(cohort, slide), reader.scale, reader.width, reader.height, CATCH_CLASS_INDEX)
        keep = (
                (reader.tissue() >= spec.tissue_threshold) &
                labelled_cells(mask, reader.rows, reader.cols, spec.patch_size)
        )
        candidates = np.flatnonzero(keep.ravel())
        rng = slide_rng(seed, slide.key)
        chosen = np.sort(rng.choice(candidates, size=min(max_tiles, len(candidates)), replace=False))
        mean, deviation = statistics(reader, rng)

        matrices = {
            variant: torch.zeros(len(models), NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
            for variant in (RAW, POST)
        }

        size = spec.patch_size
        for cell in chosen:
            col, row = int(cell % reader.cols), int(cell // reader.cols)
            image = normalise(reader.tile(col, row), mean, deviation)
            label = mask[row * size:(row + 1) * size, col * size:(col + 1) * size]
            for position, model in enumerate(models):
                crop, target = fit_to_patch(image, label, model.patch_size)
                prediction = model.predictor.predict_logits(to_tensor(crop)).argmax(dim=0).cpu().numpy()
                target = torch.from_numpy(target.astype(np.int64).ravel())
                raw = confusion(torch.from_numpy(prediction.astype(np.int64).ravel()), target, NUM_CLASSES)
                matrices[RAW][position] += raw
                if model.postprocessing is not None and model.postprocessing.enabled:
                    cleaned = apply_postprocessing(prediction.astype(np.int16), model.postprocessing)
                    matrices[POST][position] += confusion(
                        torch.from_numpy(cleaned.astype(np.int64).ravel()), target, NUM_CLASSES)
                else:
                    matrices[POST][position] += raw
    finally:
        reader.close()

    return {
        'splits': np.array([model.split for model in models]),
        RAW: matrices[RAW].numpy(), POST: matrices[POST].numpy(),
        'patient': np.array(slide.sample_id), 'tumour_type': np.array(slide.tumour_type),
        'tiles': np.array(len(chosen)), 'candidates': np.array(len(candidates)),
    }


def predict_catch(
        cohort: CatchCohort,
        splits: Sequence[str],
        max_tiles: int = MAX_TILES,
        seed: int = 42,
        settings: Optional[InferenceSettings] = None,
        limit: Optional[int] = None
) -> Path:
    model_name = config.training_config['model_name']
    plan = UNetPlan.load(plan_directory(model_name, config.get('scc.cohort', 'CanineSCC')))
    settings = settings or InferenceSettings.from_config()
    spec = TileSpec.from_config()
    models = [SplitModel(split, model_name, plan, settings, config.get('scc.splits.k_folds', 5)) for split in splits]
    out_dir = slides_dir(model_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    slides = cohort.slides[:limit] if limit else cohort.slides
    logger.section(f'CATCH external test: {len(slides)} slides, {len(models)} splits, up to {max_tiles} tiles/slide')
    for position, slide in enumerate(slides, start=1):
        path = out_dir / f'{slide.key}.npz'
        if path.exists():
            continue
        result = predict_slide(cohort, slide, models, spec, max_tiles, seed)
        save_slide(result, path)
        dice = per_class(result[RAW].sum(axis=0))['dice'][list(TISSUE_INDICES)]
        logger.progress(f'[{position}/{len(slides)}] {slide.key}  {int(result["tiles"])} of '
                        f'{int(result["candidates"])} tiles  pooled tissue dice {np.nanmean(dice):.3f}')
    return out_dir


def save_slide(result: Dict[str, np.ndarray], path: Path) -> Path:
    partial = path.with_suffix('.partial.npz')
    np.savez_compressed(partial, **result)
    partial.replace(path)
    return path


def read_slides(directory: Path) -> Dict[str, dict]:
    paths = sorted(path for path in Path(directory).glob('*.npz') if '.partial' not in path.name)
    return {path.stem: dict(np.load(path)) for path in paths}


def per_class(matrix: np.ndarray) -> Dict[str, np.ndarray]:
    matrix = matrix.astype(np.float64)
    hits = np.diag(matrix)
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    seen = actual > 0
    dice = np.full(len(matrix), np.nan)
    iou = np.full(len(matrix), np.nan)
    dice[seen] = 2 * hits[seen] / (actual + predicted)[seen]
    iou[seen] = hits[seen] / np.maximum((actual + predicted - hits)[seen], 1e-9)
    return {'dice': dice, 'iou': iou, 'support': actual}


def scores(matrix: np.ndarray) -> Dict[str, float]:
    classes = per_class(matrix)
    tissue = list(TISSUE_INDICES)
    total = matrix.sum()
    return {
        'dice': float(np.nanmean(classes['dice'][tissue])),
        'iou': float(np.nanmean(classes['iou'][tissue])),
        'pixel_acc': float(np.trace(matrix) / total) if total else float('nan'),
    }


def load_slides(model_name: str) -> Tuple[List[str], Dict[str, dict]]:
    slides = read_slides(slides_dir(model_name))
    if not slides:
        raise FileNotFoundError(f'No CATCH predictions under {slides_dir(model_name)}; run scc-catch-predict first')
    splits = [str(split) for split in next(iter(slides.values()))['splits']]
    for key, data in slides.items():
        if [str(split) for split in data['splits']] != splits:
            raise ValueError(f'{key} was scored on splits {list(data["splits"])}, the others on {splits}')
    return splits, slides


def _interval(values: np.ndarray) -> Tuple[float, float]:
    tail = (100.0 - LEVEL) / 2
    lo, hi = np.nanpercentile(values, [tail, 100.0 - tail])
    return float(lo), float(hi)


def _write(rows: List[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def catch_tables(
        splits: Sequence[str],
        slides: Dict[str, dict],
        resamples: int = 1000,
        seed: int = 42,
        pairs: Optional[Sequence[Tuple[int, int]]] = None
) -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    if pairs is None:
        pairs = [(a, b) for a in range(len(splits)) for b in range(a + 1, len(splits))]
    patients = sorted({str(data['patient']) for data in slides.values()})
    position = {patient: i for i, patient in enumerate(patients)}
    tiles = sum(int(data['tiles']) for data in slides.values())
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(patients), size=(resamples, len(patients)))
    weights = np.stack([np.bincount(draw, minlength=len(patients)) for draw in draws])

    rows, deltas, classes, types = [], [], [], []
    for variant in (RAW, POST):
        counts = np.zeros((len(patients), len(splits), NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for data in slides.values():
            counts[position[str(data['patient'])]] += data[variant]
        pooled = counts.sum(axis=0)
        boot = np.array([[list(scores(matrix).values()) for matrix in np.tensordot(weight, counts, axes=1)]
                         for weight in weights])

        for s, split in enumerate(splits):
            point = scores(pooled[s])
            for m, metric in enumerate(METRICS):
                lo, hi = _interval(boot[:, s, m])
                rows.append({'variant': variant, 'split': split, 'metric': metric, 'slides': len(slides),
                             'patients': len(patients), 'tiles': tiles, 'estimate': round(point[metric], 6),
                             'lo': round(lo, 6), 'hi': round(hi, 6)})
            dice = per_class(pooled[s])['dice']
            classes.append({'variant': variant, 'split': split,
                            **{class_key(INDEX_NAMES[i]): round(float(dice[i]), 6) for i in TISSUE_INDICES}})

        for a, b in pairs:
            for m, metric in enumerate(METRICS):
                estimate = scores(pooled[b])[metric] - scores(pooled[a])[metric]
                lo, hi = _interval(boot[:, b, m] - boot[:, a, m])
                deltas.append({'variant': variant, 'from': splits[a], 'to': splits[b], 'metric': metric,
                               'paired': True, 'delta': round(estimate, 6), 'lo': round(lo, 6),
                               'hi': round(hi, 6), 'excludes_zero': lo > 0 or hi < 0})

        for kind in sorted({str(data['tumour_type']) for data in slides.values()}):
            matrix = sum(data[variant] for data in slides.values() if str(data['tumour_type']) == kind)
            for s, split in enumerate(splits):
                types.append({'variant': variant, 'tumour_type': kind, 'split': split,
                              **{metric: round(value, 6) for metric, value in scores(matrix[s]).items()}})
    return rows, deltas, classes, types


def analyze_catch(model_name: str, resamples: int = 1000, seed: int = 42) -> List[Path]:
    splits, slides = load_slides(model_name)
    rows, deltas, classes, types = catch_tables(splits, slides, resamples, seed)
    directory = catch_dir(model_name)
    paths = [_write(rows, directory / f'{model_name}_catch_ci.csv'),
             _write(deltas, directory / f'{model_name}_catch_ci_delta.csv'),
             _write(classes, directory / f'{model_name}_catch_classes.csv'),
             _write(types, directory / f'{model_name}_catch_tumour_types.csv')]
    _print(rows, deltas)
    return paths


def _print(rows: List[dict], deltas: List[dict]):
    logger.section(f'CATCH external test (raw) | {LEVEL:.0f}% patient-level bootstrap CI')
    for row in (row for row in rows if row['variant'] == RAW):
        logger.result(f"{row['split']} {row['metric']}", f"{row['estimate']:.3f} [{row['lo']:.3f}, {row['hi']:.3f}]")
    for row in (row for row in deltas if row['variant'] == RAW and row['metric'] == 'dice'):
        mark = '' if row['excludes_zero'] else '  (CI includes 0)'
        logger.result(f"{row['from']} -> {row['to']} dice",
                      f"{row['delta']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]{mark}")
