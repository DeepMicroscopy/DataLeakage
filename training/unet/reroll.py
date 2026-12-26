from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from data.splits.reroll import SPLIT_MARKER, distinct_assignments, reroll_split_name
from preprocessing.scc.reroll import reroll_plan
from preprocessing.scc.splits import MANIFEST_JSON, SccSplitPlan, load_split, split_dir, write_split
from training.mil_mlp.hp_analysis import write_csv
from training.mil_mlp.reroll import (
    print_selection, print_summary, selection_curve, summary_row, write_scatter_plot, write_selection_plot,
)
from training.results import reports_dir
from training.unet.hp_analysis import METRIC, run_scores, tune_samples
from training.unet.study_eval import (
    ensemble_counts, load_catch_counts, load_test_counts, pick_pairs, pick_runs, pick_tags, run_slides_dir,
    study_catch_dir, write_catch_ci, write_test_ci,
)
from training.unet.trainer import MODEL_BLOCK
from utils.config import config
from utils.logger import logger
from utils.study import isolated

FOLDS = 3
SEEDS = 10


def seed_split(base: str, folds: int, seed: int) -> str:
    return reroll_split_name(base, folds, seed)


def write_plans(cohort: str, base: str, folds: int, seeds: Sequence[int]) -> List[SccSplitPlan]:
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
            'base_seed': base_plan.spec.seed, 'base_folds': base_plan.fold_count,
        })
        written += 1
    logger.result('Splits', f'{written} written, {len(plans) - written} already in the study ({distinct} distinct)')
    return plans


def train_overrides() -> dict:
    return {f'{MODEL_BLOCK}.checkpointing.save_interval': 0}


def predictions_dir(cohort: str, base: str, folds: int) -> Path:
    return reports_dir(cohort=cohort) / base / f'{SPLIT_MARKER}-k{folds}'


def predictions_path(cohort: str, base: str, folds: int, seed: int) -> Path:
    return isolated(predictions_dir(cohort, base, folds) / f's{seed:03d}.npz')


def seed_label(seed: int) -> str:
    return f's{seed:03d}'


def prediction_paths(cohort: str, base: str, folds: int) -> Dict[str, Path]:
    directory = predictions_dir(cohort, base, folds)
    return {path.stem: path for path in sorted(directory.glob('s*.npz')) if not path.stem.endswith('.partial')}


def catch_directory(run_name: str, base: str, folds: int) -> Path:
    return study_catch_dir(run_name, base, f'{SPLIT_MARKER}-k{folds}')


def load_runs(cohort: str, base: str, folds: int) -> Tuple[List[dict], Set[str]]:
    directory = predictions_dir(cohort, base, folds)
    paths = list(prediction_paths(cohort, base, folds).values())
    if not paths:
        raise FileNotFoundError(f'No predictions under {directory}; run scc-reroll-predict first')

    test_seed = config.get('scc.splits.test_seed', 1234)
    rows, tune = [], None
    for path in paths:
        record = dict(np.load(path))
        if tune is None:
            tune = tune_samples(record['test_samples'], test_seed)
        rows.append({
            'seed': int(path.stem[1:]),
            **{key: round(value, 6) for key, value in run_scores(record, tune).items()},
        })
    return rows, tune


def analyze(
        cohort: str,
        base: str,
        folds: int,
        run_name: str,
        resamples: int = 1000,
        seed: int = 0
) -> List[Path]:
    directory = predictions_dir(cohort, base, folds)
    stem = f'{run_name}_{SPLIT_MARKER}_k{folds}'
    heading = f'{run_name} | {cohort} | {base} | {folds} folds'
    rng = np.random.default_rng(seed)

    rows, tune = load_runs(cohort, base, folds)
    logger.result('Seeds', f'{len(rows)} fold assignments with predictions')
    logger.result('Test halves', f'{len(tune)} tuning samples, the rest sealed')
    paths = [write_csv(rows, directory / f'{stem}_seeds.csv')]

    summary = [summary_row(rows, METRIC)]
    print_summary(summary[0])
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))

    selection = selection_curve(rows, METRIC, resamples, rng)
    print_selection(selection, METRIC)
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(write_selection_plot(
        selection, [METRIC], f'{heading} | best of N fold assignments', directory / f'{stem}_selection.png'
    ))
    paths.append(write_scatter_plot(
        rows, summary, [METRIC], f'{heading} | one point per fold assignment', directory / f'{stem}_scatter.png'
    ))

    records = prediction_paths(cohort, base, folds)
    picks = pick_runs(records)
    _, counts = load_test_counts(records)
    paths += write_test_ci(
        ensemble_counts(counts), pick_tags(list(records), picks), pick_pairs(picks),
        directory / f'{stem}_test_ci', f'{run_name} | fold assignments', resamples
    )
    return [path for path in paths if path]


def analyze_catch(
        cohort: str, base: str, folds: int, seeds: Sequence[int], run_name: str, resamples: int = 1000
) -> List[Path]:
    records = prediction_paths(cohort, base, folds)
    missing = [seed for seed in seeds if seed_label(seed) not in records]
    if missing:
        raise FileNotFoundError(f'Fold seeds {missing} have no own-test predictions; run scc-reroll-predict first')
    picks = pick_runs(records)
    directory = catch_directory(run_name, base, folds)
    _, counts = load_catch_counts({label: run_slides_dir(directory, label) for label in records})
    return write_catch_ci(
        ensemble_counts(counts), pick_tags(list(records), picks), pick_pairs(picks),
        directory / f'{run_name}_{SPLIT_MARKER}_k{folds}_catch_ci', f'{run_name} | fold assignments', resamples
    )
