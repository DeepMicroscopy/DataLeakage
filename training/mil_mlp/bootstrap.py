import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from training.metrics import accuracy, auroc, confusion_matrix, f1_macro
from training.mil_mlp.cross_cohort import COHORT, cross_dir, scope_split
from training.mil_mlp.cross_ladder import ladder_order
from training.results import reports_dir
from utils.logger import logger

CI_METRICS = ('auroc', 'acc', 'f1')
LEVEL = 95.0
INTERNAL, EXTERNAL = 'internal', 'external'


class SlideScores:
    def __init__(self, path: Path):
        with open(path, encoding='utf-8', newline='') as handle:
            rows = sorted(csv.DictReader(handle), key=lambda row: row['bag_id'])
        if not rows:
            raise ValueError(f'{path} has no slides')

        classes = sorted({row['label'] for row in rows})
        if len(classes) != 2:
            raise ValueError(f'{path}: bootstrap CIs need a binary task, found classes {classes}')
        folds = sorted(key for key in rows[0] if key.startswith('loss_fold'))

        self.path = path
        self.bag_ids = [row['bag_id'] for row in rows]
        self.case_ids = np.array([row['case_id'] for row in rows])
        self.labels = np.array([classes.index(row['label']) for row in rows], dtype=np.int64)
        p_true = np.exp(-np.array([[float(row[key]) for row in rows] for key in folds]))
        self.p_pos = np.where(self.labels == 1, p_true, 1.0 - p_true)

    @property
    def n_patients(self) -> int:
        return len(np.unique(self.case_ids))

    def score(self, index: np.ndarray) -> Dict[str, float]:
        labels = self.labels[index]
        per_fold = {metric: [] for metric in CI_METRICS}
        for p_pos in self.p_pos[:, index]:
            predictions = (p_pos >= 0.5).astype(np.int64)
            per_fold['auroc'].append(auroc(p_pos, labels))
            per_fold['acc'].append(accuracy(predictions, labels))
            per_fold['f1'].append(f1_macro(confusion_matrix(predictions, labels, 2)))
        return {metric: float(np.mean(values)) for metric, values in per_fold.items()}


def patient_groups(case_ids: np.ndarray) -> List[np.ndarray]:
    _, inverse = np.unique(case_ids, return_inverse=True)
    return [np.flatnonzero(inverse == group) for group in range(inverse.max() + 1)]


def draws(n_patients: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(n_patients, size=(resamples, n_patients))


def resample_scores(scores: SlideScores, patient_draws: np.ndarray) -> Dict[str, np.ndarray]:
    groups = patient_groups(scores.case_ids)
    out = {metric: np.empty(len(patient_draws)) for metric in CI_METRICS}
    for i, drawn in enumerate(patient_draws):
        values = scores.score(np.concatenate([groups[patient] for patient in drawn]))
        for metric in CI_METRICS:
            out[metric][i] = values[metric]
    return out


def interval(values: np.ndarray) -> Tuple[float, float]:
    tail = (100.0 - LEVEL) / 2
    lo, hi = np.nanpercentile(values, [tail, 100.0 - tail])
    return float(lo), float(hi)


def ci_dir(source: str, encoder: str, target: Optional[str] = None) -> Path:
    return cross_dir(source, target, encoder) if target else reports_dir(cohort=source, encoder=encoder)


def split_files(
        source: str,
        encoder: str,
        run_name: str,
        splits: Sequence[str],
        target: Optional[str] = None,
        keep_order: bool = False,
        steps: Tuple[str, str] = ('test_eval', 'cross-eval')
) -> Dict[str, Path]:
    directory = ci_dir(source, encoder, target)
    if target:
        paths = {split: directory / f'{run_name}_test_{scope_split(split, COHORT)}_slides.csv' for split in splits}
    else:
        paths = {split: directory / f'{run_name}_test_{split}_slides.csv' for split in splits}

    found = {split: path for split, path in paths.items() if path.is_file()}
    for split in sorted(set(paths) - set(found)):
        logger.warning(f'No per-slide file for {split}, run {steps[bool(target)]} first: {paths[split]}')
    return {split: found[split] for split in (splits if keep_order else ladder_order(found)) if split in found}


def bootstrap(files: Dict[str, Path], paired: bool, resamples: int, seed: int, baseline: Optional[str] = None):
    rng = np.random.default_rng(seed)
    scores = {split: SlideScores(path) for split, path in files.items()}

    if paired:
        reference = next(iter(scores.values()))
        for split, item in scores.items():
            if item.bag_ids != reference.bag_ids:
                raise ValueError(f'{split} was scored on other slides than {next(iter(scores))}; '
                                 f'a paired bootstrap needs the same slides')
        shared = draws(reference.n_patients, resamples, rng)

    rows, samples = [], {}
    for split, item in scores.items():
        patient_draws = shared if paired else draws(item.n_patients, resamples, rng)
        samples[split] = resample_scores(item, patient_draws)
        point = item.score(np.arange(len(item.labels)))
        for metric in CI_METRICS:
            lo, hi = interval(samples[split][metric])
            rows.append({
                'split': split, 'metric': metric, 'slides': len(item.labels), 'patients': item.n_patients,
                'estimate': round(point[metric], 6), 'lo': round(lo, 6), 'hi': round(hi, 6),
            })

    deltas = []
    ordered = list(scores)
    if baseline is None:
        pairs = [(finer, coarser) for i, finer in enumerate(ordered) for coarser in ordered[i + 1:]]
    else:
        pairs = [(baseline, split) for split in ordered if split != baseline]
    for finer, coarser in pairs:
        for metric in CI_METRICS:
            estimate = next(r['estimate'] for r in rows if r['split'] == coarser and r['metric'] == metric) - \
                       next(r['estimate'] for r in rows if r['split'] == finer and r['metric'] == metric)
            lo, hi = interval(samples[coarser][metric] - samples[finer][metric])
            deltas.append({
                'from': finer, 'to': coarser, 'metric': metric, 'paired': paired,
                'delta': round(estimate, 6), 'lo': round(lo, 6), 'hi': round(hi, 6),
                'excludes_zero': lo > 0 or hi < 0,
            })
    return rows, deltas


def _write(rows: List[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_ci(
        rows: List[dict],
        deltas: List[dict],
        source: str,
        encoder: str,
        run_name: str,
        target: Optional[str] = None,
        stem: Optional[str] = None
) -> List[Path]:
    directory = ci_dir(source, encoder, target)
    paths = [_write(rows, directory / f'{stem or run_name}_ci.csv')]
    if deltas:
        paths.append(_write(deltas, directory / f'{stem or run_name}_ci_delta.csv'))
    return paths


def print_ci(rows: List[dict], deltas: List[dict], title: str):
    logger.section(f'{title} | {LEVEL:.0f}% patient-level bootstrap CI')
    for row in rows:
        logger.result(f"{row['split']} {row['metric']}",
                      f"{row['estimate']:.3f} [{row['lo']:.3f}, {row['hi']:.3f}]  "
                      f"({row['slides']} slides, {row['patients']} patients)")
    for row in deltas:
        mark = '' if row['excludes_zero'] else '  (CI includes 0)'
        logger.result(f"{row['from']} -> {row['to']} {row['metric']}",
                      f"{row['delta']:+.3f} [{row['lo']:+.3f}, {row['hi']:+.3f}]{mark}")
