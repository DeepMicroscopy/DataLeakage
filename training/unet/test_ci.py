import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from data.pipelines.scc import SegmentationSpec, test_loader
from training.unet import UNetPlan, apply_postprocessing, confusion
from training.unet.predict import InferenceSettings, available_folds, build_predictor, load_postprocessing
from training.unet.trainer import plan_directory
from utils.config import config
from utils.logger import logger

SAMPLES_FILENAME = 'nnunet_test_samples.npz'
RAW, POST = 'raw', 'post'
METRICS = ('dice', 'iou', 'pixel_acc')
LEVEL = 95.0


def scc_cohort() -> str:
    return config.get('scc.cohort', 'CanineSCC')


def samples_path(model_name: str, split: str, cohort: Optional[str] = None) -> Path:
    return plan_directory(model_name, cohort or scc_cohort()) / split / SAMPLES_FILENAME


def _matrix(prediction: np.ndarray, target: np.ndarray, classes: int) -> np.ndarray:
    return confusion(
        torch.from_numpy(prediction.astype(np.int64).ravel()),
        torch.from_numpy(target.astype(np.int64).ravel()),
        classes
    ).numpy()


@torch.inference_mode()
def predict_test_samples(
        split: str,
        model_name: str,
        k_folds: int,
        settings: Optional[InferenceSettings] = None,
        num_workers: Optional[int] = None,
        **overrides
) -> Optional[Path]:
    cohort = overrides.get('cohort') or scc_cohort()
    path = samples_path(model_name, split, cohort)
    if path.exists():
        logger.info(f'{split}: {path} exists, skipped')
        return path

    plan = UNetPlan.load(plan_directory(model_name, cohort))
    spec = SegmentationSpec.from_config(split=split, num_workers=num_workers, **overrides).with_plan(plan)
    folds = available_folds(model_name, spec.cohort, split, k_folds)
    if len(folds) < k_folds:
        logger.warning(f'Skipping {split}: only folds {folds} of {k_folds} are trained')
        return None

    settings = settings or InferenceSettings.from_config()
    predictor = build_predictor(folds, plan, spec, model_name, settings)
    postprocessing = load_postprocessing(model_name, spec.cohort, split)
    cleaning = postprocessing is not None and postprocessing.enabled

    loader, stats = test_loader(spec)
    tiles = loader.dataset.tiles
    samples = sorted({tile['sample_id'] for tile in tiles})
    row_of = {sample: row for row, sample in enumerate(samples)}
    scanner_of = {tile['sample_id']: tile['scanner'] for tile in tiles}
    logger.info(f'{split} test: {stats["tiles"]:,} tiles | {len(samples)} samples | {stats["scanners"]}')

    classes = plan.num_classes
    matrices = {variant: np.zeros((len(samples), classes, classes), dtype=np.int64) for variant in (RAW, POST)}
    position = 0
    for images, masks in tqdm(loader, desc=f'{split} test ensemble'):
        for image, mask in zip(images, masks):
            row = row_of[tiles[position]['sample_id']]
            position += 1
            prediction = predictor.predict_logits(image).argmax(dim=0).cpu().numpy().astype(np.int16)
            target = mask.cpu().numpy().astype(np.int16)
            raw = _matrix(prediction, target, classes)
            matrices[RAW][row] += raw
            matrices[POST][row] += _matrix(apply_postprocessing(prediction, postprocessing), target, classes) \
                if cleaning else raw

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + '.partial.npz')
    np.savez_compressed(
        partial, split=np.array(split), samples=np.array(samples),
        scanners=np.array([scanner_of[sample] for sample in samples]),
        tiles=np.array(len(tiles)), folds=np.array(folds), **matrices
    )
    partial.replace(path)
    logger.result(f'{split} raw dice', f'{scores(matrices[RAW].sum(axis=0))["dice"]:.4f}')
    return path


def scores(matrix: np.ndarray) -> Dict[str, float]:
    matrix = matrix.astype(np.float64)
    hits = np.diag(matrix)
    actual, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    foreground = np.arange(1, len(matrix))
    seen = foreground[actual[foreground] > 0]
    total = matrix.sum()
    dice = 2 * hits[seen] / (actual + predicted)[seen]
    iou = hits[seen] / np.maximum((actual + predicted - hits)[seen], 1e-9)
    return {
        'dice': float(dice.mean()) if len(seen) else float('nan'),
        'iou': float(iou.mean()) if len(seen) else float('nan'),
        'pixel_acc': float(hits.sum() / total) if total else float('nan'),
    }


def _write(rows: List[dict], path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f'{path} exists; delete it by hand to rebuild')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def interval_rows(
        model_name: str,
        splits: Sequence[str],
        resamples: int = 1000,
        seed: int = 42,
        cohort: Optional[str] = None
) -> List[dict]:
    tail = (100.0 - LEVEL) / 2
    rows = []
    for split in splits:
        path = samples_path(model_name, split, cohort)
        if not path.is_file():
            logger.warning(f'Skipping {split}: no {path}, predict the test samples on a GPU first')
            continue
        data = np.load(path)
        samples = data['samples']
        rng = np.random.default_rng(seed)
        weights = np.stack([
            np.bincount(draw, minlength=len(samples)) for draw in rng.integers(len(samples), size=(resamples, len(samples)))
        ])
        for variant in (RAW, POST):
            counts = data[variant]
            point = scores(counts.sum(axis=0))
            boot = np.array([[scores(matrix)[metric] for metric in METRICS]
                             for matrix in np.tensordot(weights, counts, axes=1)])
            for m, metric in enumerate(METRICS):
                lo, hi = np.nanpercentile(boot[:, m], [tail, 100.0 - tail])
                rows.append({
                    'variant': variant, 'split': split, 'metric': metric, 'samples': len(samples),
                    'scanners': '|'.join(sorted(set(map(str, data['scanners'])))), 'tiles': int(data['tiles']),
                    'resamples': resamples, 'estimate': round(point[metric], 6),
                    'lo': round(float(lo), 6), 'hi': round(float(hi), 6),
                })
    return rows


def analyze_test(model_name: str, splits: Sequence[str], resamples: int = 1000, seed: int = 42) -> Path:
    rows = interval_rows(model_name, splits, resamples, seed)
    if not rows:
        raise FileNotFoundError(f'No per-sample test predictions for {list(splits)}')

    logger.section(f'Own test set (raw) | {LEVEL:.0f}% sample-level bootstrap CI, {resamples} resamples')
    for row in (row for row in rows if row['variant'] == RAW):
        logger.result(f"{row['split']} {row['metric']} ({row['samples']} samples)",
                      f"{row['estimate']:.4f} [{row['lo']:.4f}, {row['hi']:.4f}]", width=44)
    return _write(rows, config.output_dir / 'results' / scc_cohort() / f'{model_name}_test_ci.csv')
