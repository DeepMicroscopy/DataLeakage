from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from data.splits.reroll import SPLIT_MARKER, reroll_split_name
from preprocessing.midog.reroll import distinct_assignments, reroll_plan
from preprocessing.midog.splits import MANIFEST_JSON, MidogSplitPlan, load_split, split_dir, write_split
from training.mil_mlp.hp_analysis import EXTERNAL, write_csv
from training.mil_mlp.reroll import (
    print_selection, print_summary, selection_curve, sides, summary_row, write_scatter_plot, write_selection_plot,
)
from training.results import reports_dir
from training.retinanet.case_pool import detections_dir
from training.retinanet.hp_analysis import METRICS, drop_partial_external, run_scores
from training.retinanet.hp_search import predict_configs
from training.retinanet.study_ci import interval_row, mean_series, print_intervals, run_samples
from training.retinanet.threshold import VAL
from training.retinanet.trainer import MODEL_BLOCK
from utils.config import config
from utils.logger import logger
from utils.study import isolated

BASE_SPLIT = 'scanner-wise'
FOLDS = 3
SEEDS = 20
AVERAGE = 'average'
PICKED = 'picked'


def require_split(cohort: str, base: str, folds: int, seed: int) -> str:
    split = reroll_split_name(base, folds, seed)
    if not (split_dir(cohort, split) / MANIFEST_JSON).is_file():
        raise FileNotFoundError(
            f'No split {split!r} in the study; run midog-reroll-splits --split {base} --folds {folds} '
            f'--n-seeds {seed + 1} first'
        )
    return split


def write_plans(cohort: str, base: str, folds: int, seeds: Sequence[int]) -> List[MidogSplitPlan]:
    source = config.base_splits_dir / cohort / base
    base_plan = load_split(cohort, base, config.base_splits_dir)
    plans = [reroll_plan(base_plan, folds, seed) for seed in seeds]

    distinct = distinct_assignments(plans)
    if distinct < len(plans):
        logger.warning(f'Only {distinct} distinct fold assignments among {len(plans)} seeds')

    written = 0
    for seed, plan in zip(seeds, plans):
        directory = isolated(split_dir(plan.cohort_name, plan.spec.name))
        if (directory / MANIFEST_JSON).is_file():
            continue
        write_split(plan, extra={
            'rerolled_from': str(source), 'reroll_seed': seed,
            'base_seed': base_plan.spec.seed, 'base_folds': base_plan.spec.k_folds,
        })
        written += 1
    logger.result('Splits', f'{written} written, {len(plans) - written} already in the study ({distinct} distinct)')
    return plans


def train_overrides() -> dict:
    return {f'{MODEL_BLOCK}.checkpointing.save_interval': 0}


def predict_seeds(
        cohort: str,
        base: str,
        folds: int,
        seeds: Sequence[int],
        run_name: str,
        target: Optional[str] = None,
        num_workers: Optional[int] = None,
        device: Optional[str] = None
) -> List[Path]:
    written = []
    for seed in seeds:
        written += predict_configs(
            cohort, require_split(cohort, base, folds, seed), {seed: run_name}, target=target,
            num_workers=num_workers, device=device, splits_root=config.data_splits_dir, label='fold seed'
        )
    return written


def load_runs(cohort: str, base: str, folds: int, run_name: str, target: Optional[str] = None) -> List[dict]:
    prefix = f'{base}__{SPLIT_MARKER}-k{folds}-s'
    root = detections_dir(cohort, run_name, base).parent
    test_seed = config.get('midog.splits.test_seed', 1234)

    rows = []
    for directory in sorted(root.glob(f'{prefix}*')):
        seed = int(directory.name[len(prefix):])
        scores = run_scores(directory, folds, test_seed, target, f'Fold seed {seed}')
        if scores:
            rows.append({'seed': seed, **scores})
    if not rows:
        raise FileNotFoundError(
            f'No fold seed with all {folds} folds predicted under {root}; run midog-reroll-predict first')
    return drop_partial_external(rows, target)


def case_intervals(
        rows: List[dict],
        cohort: str,
        base: str,
        folds: int,
        run_name: str,
        target: Optional[str],
        resamples: int,
        seed: int
) -> List[dict]:
    directories = {
        row['seed']: detections_dir(cohort, run_name, reroll_split_name(base, folds, row['seed'])) for row in rows
    }
    out = []
    for (metric, side), samples in run_samples(directories, folds, target, resamples, seed).items():
        best = max(rows, key=lambda row: row[f'{VAL}_{metric}'])['seed']
        average, picked = mean_series(samples, list(samples)), samples[best]
        for value, runs, series in (
                (AVERAGE, len(samples), average), (PICKED, 1, picked), (f'{PICKED}-{AVERAGE}', len(samples), picked - average)
        ):
            out.append({**interval_row(metric, side, value, runs, series), 'picked_seed': best})
    return out


def analyze(
        cohort: str,
        base: str,
        folds: int,
        run_name: str,
        target: Optional[str] = None,
        resamples: int = 1000,
        seed: int = 0
) -> List[Path]:
    rows = load_runs(cohort, base, folds, run_name, target)
    external = target if EXTERNAL in sides(rows) else None
    logger.result('Seeds', f'{len(rows)} fold assignments with predictions')
    logger.result('External', external or 'not scored')

    directory = isolated(reports_dir(cohort=cohort) / base / f'{SPLIT_MARKER}-k{folds}')
    stem = f'{run_name}_{SPLIT_MARKER}_k{folds}' + (f'__{external.replace("/", "-")}' if external else '')
    heading = f'{run_name} | {cohort} | {base} | {folds} folds'
    rng = np.random.default_rng(seed)
    paths = [write_csv(rows, directory / f'{stem}_seeds.csv')]

    summary = [summary_row(rows, metric) for metric in METRICS]
    for row in summary:
        print_summary(row)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))

    selection = [row for metric in METRICS for row in selection_curve(rows, metric, resamples, rng)]
    for metric in METRICS:
        print_selection(selection, metric)
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(write_selection_plot(
        selection, METRICS, f'{heading} | best of N fold assignments', directory / f'{stem}_selection.png'
    ))
    paths.append(write_scatter_plot(
        rows, summary, METRICS, f'{heading} | one point per fold assignment', directory / f'{stem}_scatter.png'
    ))

    intervals = case_intervals(rows, cohort, base, folds, run_name, external, resamples, seed)
    print_intervals(intervals)
    paths.append(write_csv(intervals, directory / f'{stem}_ci.csv'))
    return [path for path in paths if path]
