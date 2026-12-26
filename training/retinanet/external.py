from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.pipelines.midog import DetectionSpec, test_loader
from data.pipelines.midog.external import external_loader
from data.utils.cohort import write_csv
from preprocessing.midog.test_cohort import check_index, test_patches_dir
from preprocessing.midog.tiling import INDEX_CSV
from training.results import spread
from training.retinanet.case_pool import CasePool, collect
from training.retinanet.evaluation import ALL_SCANNERS, BEST_CKPT, fold_model_spec, validation_threshold
from training.retinanet.metrics import DEFAULT_RADIUS, average_precision, best_operating_point, counts_at
from training.retinanet.model import build_retinanet
from training.retinanet.trainer import MODEL_BLOCK
from utils.config import config
from utils.logger import logger
from utils.study import isolated

SUMMARY_METRICS = ('f1', 'precision', 'recall', 'ap', 'oracle_f1')


@dataclass(frozen=True)
class ExternalRun:
    label: str
    fold: int
    run: Path
    detections: Path


def external_index(target: str) -> Path:
    directory = test_patches_dir(target)
    if not (directory / INDEX_CSV).is_file():
        raise FileNotFoundError(f'No patch index for {target} at {directory}; run midog-ext-tiling first')
    return check_index(directory)


def external_part(target: str, num_workers: Optional[int] = None) -> Tuple[DataLoader, Dict[str, object]]:
    spec = DetectionSpec.from_config(
        cohort=target, num_workers=num_workers, patches_root=external_index(target), persistent_workers=False
    )
    return external_loader(spec)


def load_fold(run: Path, device: str, name: str = BEST_CKPT):
    checkpoint = torch.load(run / name, map_location=device, weights_only=False)
    model = build_retinanet(fold_model_spec(run))
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval(), validation_threshold(checkpoint)


def predict_runs(
        runs: Sequence[ExternalRun],
        target: str,
        num_workers: Optional[int] = None,
        device: Optional[str] = None
) -> List[Path]:
    return _predict(runs, lambda label: external_part(target, num_workers), lambda label: target, device)


def predict_test_runs(
        runs: Sequence[ExternalRun],
        num_workers: Optional[int] = None,
        device: Optional[str] = None,
        splits_root: Optional[Path] = None
) -> List[Path]:
    def part(label: str):
        spec = DetectionSpec.from_config(
            split=label, num_workers=num_workers, splits_root=splits_root, persistent_workers=False)
        return test_loader(spec)

    return _predict(runs, part, lambda label: f'{label} test', device)


def _predict(
        runs: Sequence[ExternalRun],
        part: Callable[[str], Tuple[DataLoader, Dict[str, object]]],
        name: Callable[[str], str],
        device: Optional[str] = None
) -> List[Path]:
    device = device or config.training_config['device']
    amp = config.get(f'{MODEL_BLOCK}.amp', True) and device.startswith('cuda')
    radius = config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS)

    loaders, written = {}, []
    for run in runs:
        if run.detections.exists():
            continue
        if not (run.run / BEST_CKPT).is_file():
            logger.warning(f'Skipping {run.label} fold {run.fold}: no {run.run / BEST_CKPT}')
            continue
        key = name(run.label)
        if key not in loaders:
            loaders.clear()
            loaders[key], stats = part(run.label)
            logger.info(
                f'{key}: {stats["patches"]:,} patches | {stats["cases"]} cases | {stats["mitoses"]} mitoses | '
                f'{stats["scanners"]}')
        loader = loaders[key]

        model, threshold = load_fold(run.run, device)
        pool = collect(model, loader, device, amp, radius, threshold)
        path = isolated(run.detections)
        path.parent.mkdir(parents=True, exist_ok=True)
        written.append(pool.save(path))
        logger.result(
            f'{run.label} fold {run.fold}',
            f"F1 {counts_at(pool.detections(), threshold)['f1']:.4f} at the validation threshold {threshold:.2f}",
            width=44
        )
    return written


def fold_rows(run: ExternalRun, pool: CasePool) -> List[dict]:
    threshold = pool.val_threshold
    everything = pool.detections()
    rows = [{
        'split': run.label, 'fold': run.fold, 'scope': ALL_SCANNERS, 'threshold': threshold,
        **counts_at(everything, threshold),
        'ap': average_precision(everything),
        'oracle_f1': best_operating_point(everything)[0],
    }]
    for domain in sorted(set(pool.domains)):
        part = pool.detections(pool.domains == domain)
        rows.append({
            'split': run.label, 'fold': run.fold, 'scope': str(domain), 'threshold': threshold,
            **counts_at(part, threshold), 'ap': average_precision(part),
        })
    return rows


def summary_rows(rows: Sequence[dict], extra: Optional[Dict[str, dict]] = None) -> List[dict]:
    summary = []
    for label in dict.fromkeys(row['split'] for row in rows):
        own = [row for row in rows if row['split'] == label]
        overall = [row for row in own if row['scope'] == ALL_SCANNERS]
        row = {**(extra or {}).get(label, {}), 'split': label, 'folds': len(overall)}
        for metric in SUMMARY_METRICS:
            row[f'{metric}_mean'], row[f'{metric}_sd'] = spread([fold[metric] for fold in overall])
        for domain in sorted({fold['scope'] for fold in own} - {ALL_SCANNERS}):
            row[f'f1_{domain}_mean'] = spread([fold['f1'] for fold in own if fold['scope'] == domain])[0]
        summary.append(row)
    return summary


def case_weights(pool: CasePool, resamples: int, seed: int, keep: Optional[np.ndarray] = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.zeros((resamples, len(pool.cases)))
    for domain in sorted(set(pool.domains)):
        members = np.flatnonzero((pool.domains == domain) & (True if keep is None else keep))
        if not len(members):
            continue
        drawn = rng.integers(0, len(members), (resamples, len(members)))
        for row in range(resamples):
            np.add.at(weights[row], members[drawn[row]], 1)
    return weights


def bootstrap_counts(pool: CasePool, weights: np.ndarray) -> Dict[str, np.ndarray]:
    owner = np.searchsorted(pool.cases, pool.case)
    kept = pool.scores >= pool.val_threshold
    size = len(pool.cases)
    hits = weights @ np.bincount(owner[kept & pool.matched], minlength=size)
    found = weights @ np.bincount(owner[kept], minlength=size)
    truth = weights @ pool.ground_truth
    ratio = lambda top, bottom: np.divide(top, bottom, out=np.zeros(len(weights)), where=bottom > 0)
    return {'f1': ratio(2 * hits, found + truth), 'precision': ratio(hits, found), 'recall': ratio(hits, truth)}


def bootstrap_f1(pool: CasePool, weights: np.ndarray) -> np.ndarray:
    return bootstrap_counts(pool, weights)['f1']


def bootstrap_ap(pool: CasePool, weights: np.ndarray, chunk: int = 50) -> np.ndarray:
    if not len(pool.scores):
        return np.zeros(len(weights))
    order = np.argsort(-pool.scores, kind='mergesort')
    owner = np.searchsorted(pool.cases, pool.case)[order]
    hits = pool.matched[order].astype(np.float64)
    truth = weights @ pool.ground_truth
    result = np.zeros(len(weights))
    for start in range(0, len(weights), chunk):
        own = weights[start:start + chunk][:, owner]
        true_positives = np.cumsum(own * hits, axis=1)
        false_positives = np.cumsum(own * (1.0 - hits), axis=1)
        total = truth[start:start + chunk, None]
        recall = np.divide(true_positives, total, out=np.zeros_like(true_positives), where=total > 0)
        precision = true_positives / np.maximum(true_positives + false_positives, 1e-9)
        precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
        steps = np.diff(np.concatenate([np.zeros((len(own), 1)), recall], axis=1), axis=1)
        result[start:start + chunk] = (steps * precision).sum(axis=1)
    return result


def interval_rows(pools: Dict[str, List[CasePool]], resamples: int, seed: int) -> Dict[str, dict]:
    weights_for: Dict[bytes, np.ndarray] = {}
    rows = {}
    for label, group in pools.items():
        if any(not np.array_equal(pool.cases, group[0].cases) for pool in group):
            raise ValueError(f'The folds of {label} were scored on different cases; no case bootstrap possible')
        key = np.asarray(group[0].cases).tobytes()
        if key not in weights_for:
            weights_for[key] = case_weights(group[0], resamples, seed)
        weights = weights_for[key]
        row = {'ci_resamples': resamples}
        counts = [bootstrap_counts(pool, weights) for pool in group]
        draws = {metric: np.mean([count[metric] for count in counts], axis=0) for metric in ('f1', 'precision', 'recall')}
        draws['ap'] = np.mean([bootstrap_ap(pool, weights) for pool in group], axis=0)
        for metric in ('f1', 'ap', 'precision', 'recall'):
            row[f'{metric}_ci_lo'], row[f'{metric}_ci_hi'] = np.percentile(draws[metric], [2.5, 97.5])
        rows[label] = row
    return rows


def _write(rows: Sequence[dict], path: Path) -> Path:
    path = isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    shown = lambda value: round(float(value), 6) if isinstance(value, (float, np.floating)) else value
    write_csv(path, fields, [[shown(row.get(field, '')) for field in fields] for row in rows])
    return path


def score_runs(
        runs: Sequence[ExternalRun],
        target: str,
        stem: Path,
        extra: Optional[Dict[str, dict]] = None,
        resamples: int = 1000,
        seed: int = 0,
        title: Optional[str] = None
) -> Tuple[List[dict], List[Path]]:
    rows, pools = [], {}
    for run in runs:
        if run.detections.is_file():
            pool = CasePool.load(run.detections)
            rows += fold_rows(run, pool)
            pools.setdefault(run.label, []).append(pool)
    if not rows:
        raise FileNotFoundError(f'No {target} detections for any of the {len(runs)} runs')

    intervals = interval_rows(pools, resamples, seed)
    summary = [{**row, **intervals[row['split']]} for row in summary_rows(rows, extra)]
    logger.section(
        f'{title or f"{target} as an external test set"} (validation threshold, fold mean ± sd, '
        f'95% CI from {resamples} case resamples per scanner)')
    for row in summary:
        logger.result(
            f"{row['split']} ({row['folds']} folds)",
            f"F1 {row['f1_mean']:.4f} [{row['f1_ci_lo']:.4f}, {row['f1_ci_hi']:.4f}] ± {row['f1_sd']:.4f}  "
            f"AP {row['ap_mean']:.4f} [{row['ap_ci_lo']:.4f}, {row['ap_ci_hi']:.4f}] ± {row['ap_sd']:.4f}",
            width=44
        )
    paths = [_write(rows, stem.with_name(f'{stem.name}.csv')),
             _write(summary, stem.with_name(f'{stem.name}_summary.csv'))]
    return summary, paths


def write_aug_trend(summary: Sequence[dict], title: str, path: Path) -> Optional[Path]:
    from training.mil_mlp.hp_analysis import _pyplot, _save_figure
    from training.comparison import METRIC_LABELS

    plt = _pyplot()
    if plt is None:
        return None
    baseline = next((row for row in summary if row.get('level') == 0), None)
    augs = list(dict.fromkeys(row['aug'] for row in summary if row.get('level')))
    figure, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for axis, metric, label in zip(axes, ('f1', 'ap'), ('det_f1', 'ap')):
        for aug in augs:
            points = sorted(
                ([baseline] if baseline else []) + [row for row in summary if
                                                    row.get('aug') == aug and row.get('level')],
                key=lambda row: row['level']
            )
            axis.errorbar(
                [row['level'] for row in points], [row[f'{metric}_mean'] for row in points],
                yerr=[row[f'{metric}_sd'] for row in points], marker='o', markersize=4, capsize=3, label=aug
            )
        axis.set(title=METRIC_LABELS.get(label, label), xlabel='Test cases copied into dev (%)')
    axes[0].legend(frameon=False)
    figure.suptitle(title)
    figure.tight_layout()
    return _save_figure(plt, figure, isolated(path))
