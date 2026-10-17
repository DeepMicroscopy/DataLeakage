import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from data.pipelines.midog import DetectionSpec, test_loader
from training.results import reports_dir, spread
from training.retinanet.metrics import DEFAULT_RADIUS, DetectionAccumulator
from training.retinanet.model import RetinaNetSpec, build_retinanet
from training.retinanet.results import LADDER_ORDER
from training.retinanet.trainer import MODEL_BLOCK, run_directory
from training.utils import load_hyperparams
from utils.config import config
from utils.logger import logger

BEST_CKPT = 'best_model.ckpt'
ALL_SCANNERS = 'all'
TEST_METRICS = ('f1', 'precision', 'recall', 'ap')
FIELDS = (
    'split', 'fold', 'scope', 'threshold', 'f1', 'precision', 'recall',
    'tp', 'fp', 'fn', 'n_ground_truth', 'ap', 'oracle_f1'
)
LADDER_METRICS = ('f1', 'ap', 'precision', 'recall')
LADDER_FIELDS = (
    'split', 'folds', *(field for m in LADDER_METRICS for field in (f'test_{m}_mean', f'test_{m}_sd')),
)


def validation_threshold(checkpoint: dict) -> float:
    thresholds = checkpoint.get('history', {}).get('val_best_threshold') or []
    if not thresholds:
        raise KeyError('Checkpoint has no val_best_threshold history to take the operating point from')
    return float(thresholds[-1])


def fold_model_spec(run: Path) -> RetinaNetSpec:
    saved = (load_hyperparams(run) or {}).get('model_spec')
    if saved:
        return RetinaNetSpec(**{**saved, 'pretrained': False})
    return RetinaNetSpec.from_config(pretrained=False)


def evaluate_midog(split: str, num_workers=None):
    config.set_active_model(MODEL_BLOCK)
    tcfg = config.training_config
    device, model_name = tcfg['device'], tcfg['model_name']
    amp = config.get(f'{MODEL_BLOCK}.amp', True) and device.startswith('cuda')
    radius = config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS)

    spec = DetectionSpec.from_config(split=split, num_workers=num_workers)
    loader, stats = test_loader(spec)
    logger.info(f'Test: {stats["patches"]:,} patches | {stats["cases"]} cases | {stats["mitoses"]} mitoses | {stats["scanners"]}')

    rows = []
    for fold in range(config.get('midog.splits.k_folds', 5)):
        run = run_directory(model_name, spec.cohort, split, fold)
        if not (run / BEST_CKPT).is_file():
            logger.warning(f'Skipping {split} fold {fold}: no {run / BEST_CKPT}')
            continue

        checkpoint = torch.load(run / BEST_CKPT, map_location=device, weights_only=False)
        threshold = validation_threshold(checkpoint)
        model = build_retinanet(fold_model_spec(run))
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device).eval()

        accumulator = DetectionAccumulator(radius=radius)
        with torch.no_grad():
            for images, targets in loader:
                images = [image.to(device, non_blocking=True) for image in images]
                with torch.amp.autocast('cuda', enabled=amp):
                    predictions = model(images)
                accumulator.update(predictions, targets)

        overall = accumulator.compute(threshold=threshold)
        rows.append({'fold': fold, 'scope': ALL_SCANNERS, **overall, 'oracle_f1': overall['best_f1']})
        for scanner, counts in accumulator.per_scanner(threshold).items():
            rows.append({'fold': fold, 'scope': scanner, 'threshold': threshold, **counts})

    if not rows:
        raise FileNotFoundError(
            f'No trained {split} folds under {run_directory(model_name, spec.cohort, split, 0).parent}')
    return rows


def write_midog_test_report(rows, split: str) -> Path:
    cohort = config.get('midog.cohort', 'MIDOG2021')
    path = reports_dir(cohort=cohort) / f'{config.training_config["model_name"]}_test_{split}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'split': split,
                **{key: (round(value, 6) if isinstance(value, float) else value) for key, value in row.items()},
            })
    return path


def test_ladder_rows(directory: Path, model_name: str) -> list:
    rows = []
    for path in directory.glob(f'{model_name}_test_*.csv'):
        with open(path, encoding='utf-8', newline='') as handle:
            folds = [row for row in csv.DictReader(handle) if row.get('scope') == ALL_SCANNERS]
        if not folds:
            continue

        row = {'split': folds[0]['split'], 'folds': len(folds)}
        for metric in LADDER_METRICS:
            average, deviation = spread([float(fold[metric] or 'nan') for fold in folds])
            row[f'test_{metric}_mean'], row[f'test_{metric}_sd'] = average, deviation
        rows.append(row)
    return sorted(rows, key=lambda row: (LADDER_ORDER.get(row['split'], len(LADDER_ORDER)), row['split']))


def write_midog_test_ladder() -> Path:
    cohort = config.get('midog.cohort', 'MIDOG2021')
    model_name = config.training_config['model_name']
    directory = reports_dir(cohort=cohort)
    rows = test_ladder_rows(directory, model_name)
    if not rows:
        raise FileNotFoundError(f'No {model_name}_test_*.csv reports under {directory}')

    path = directory / f'{model_name}_ladder_test.csv'
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=LADDER_FIELDS, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f'{value:.4f}' if isinstance(value, float) else value)
                             for key, value in row.items()})
    return path


def print_midog_test_report(rows, split: str):
    overall = [row for row in rows if row['scope'] == ALL_SCANNERS]
    logger.section(f'Test set: {split} ({len(overall)} folds, thresholds from validation)')
    for metric in TEST_METRICS + ('oracle_f1',):
        values = [row[metric] for row in overall]
        spread = stdev(values) if len(values) > 1 else 0.0
        logger.result(metric, f'{mean(values):.4f} ± {spread:.4f}')

    scanners = sorted({row['scope'] for row in rows} - {ALL_SCANNERS})
    for scanner in scanners:
        values = [row['f1'] for row in rows if row['scope'] == scanner]
        spread = stdev(values) if len(values) > 1 else 0.0
        logger.result(f'  f1 {scanner}', f'{mean(values):.4f} ± {spread:.4f}')
