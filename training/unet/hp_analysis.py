from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from data.pipelines.scc import SegmentationSpec
from training.mil_mlp.hp_analysis import SEALED, TUNE, selection_curve, write_csv, write_selection_plot
from training.unet.hp_search import HP_NAMES, RUNS, predictions_dir
from training.unet.study_eval import (
    Pair, ensemble_counts, load_catch_counts, load_test_counts, pick_pairs, pick_runs, pick_tags, run_slides_dir,
    study_catch_dir, write_catch_ci, write_test_ci,
)
from utils.config import config
from utils.logger import logger

METRIC = 'dice'
DEFAULT_LABEL = 'c000'


def foreground_dice(matrix: np.ndarray) -> float:
    matrix = matrix.astype(np.float64)
    true_positive = np.diag(matrix)[1:]
    actual = matrix.sum(axis=1)[1:]
    predicted = matrix.sum(axis=0)[1:]
    seen = actual > 0
    if not seen.any():
        return float('nan')
    return float(np.mean(2 * true_positive[seen] / (actual[seen] + predicted[seen])))


def tune_samples(samples: Sequence[str], seed: int) -> Set[str]:
    samples = sorted(str(sample) for sample in samples)
    np.random.default_rng(seed).shuffle(samples)
    return set(samples[:len(samples) // 2])


def run_scores(record: Dict[str, np.ndarray], tune: Set[str]) -> dict:
    mask = np.isin(record['test_samples'].astype(str), sorted(tune))
    test = record['test_confusion']
    return {
        f'val_{METRIC}': foreground_dice(record['val_confusion'].sum(axis=0)),
        f'test_{METRIC}': foreground_dice(test.sum(axis=0)),
        f'{TUNE}_{METRIC}': foreground_dice(test[mask].sum(axis=0)),
        f'{SEALED}_{METRIC}': foreground_dice(test[~mask].sum(axis=0)),
        f'test_fold_{METRIC}': float(np.mean([
            foreground_dice(fold.sum(axis=0)) for fold in record['test_fold_confusion']
        ])),
    }


def prediction_paths(spec: SegmentationSpec) -> List[Path]:
    return sorted(
        path for path in predictions_dir(spec).glob('c*.npz')
        if not path.stem.endswith('.partial')
    )


def load_runs(spec: SegmentationSpec, configs: List[dict]) -> Tuple[List[dict], Set[str]]:
    paths = prediction_paths(spec)
    if not paths:
        raise FileNotFoundError(f'No predictions under {predictions_dir(spec)}; run scc-hp-predict first')

    seed = config.get('scc.splits.test_seed', 1234)
    rows, tune = [], None
    for path in paths:
        config_id = int(path.stem[1:])
        record = dict(np.load(path))
        if tune is None:
            tune = tune_samples(record['test_samples'], seed)
        hp = configs[config_id]
        rows.append({
            'config': config_id,
            **{name: hp[name] for name in HP_NAMES},
            **{key: round(value, 6) for key, value in run_scores(record, tune).items()},
        })
    return rows, tune


def analyze(
        spec: SegmentationSpec,
        configs: List[dict],
        run_name: str,
        resamples: int = 1000,
        seed: int = 0
) -> List[Path]:
    directory = predictions_dir(spec)
    stem = f'{run_name}_hp'
    rng = np.random.default_rng(seed)

    rows, tune = load_runs(spec, configs)
    logger.result('Configs', f'{len(rows)} of {len(configs)} predicted')
    logger.result('Test halves', f'{len(tune)} tuning samples, the rest sealed')
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    table = {row['config']: row for row in rows}
    selection = selection_curve(table, METRIC, resamples, rng)
    logger.section(f'Best of N configurations, {METRIC}: reported (tuning half) vs sealed half')
    for row in selection:
        logger.result(
            f"N={row['n']:<4} picked on {row['selected_by']}",
            f"tune {row[f'{TUNE}_mean']:.4f}  sealed {row[f'{SEALED}_mean']:.4f}  optimism {row['optimism']:+.4f}",
            width=36
        )
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(
        write_selection_plot(
            selection, [METRIC],
            f'{run_name} | {spec.cohort} | {spec.split} | best of N configs',
            directory / f'{stem}_selection.png'
        )
    )

    records = {path.stem: path for path in prediction_paths(spec)}
    picks = pick_runs(records)
    _, counts = load_test_counts(records)
    paths += write_test_ci(
        ensemble_counts(counts), pick_tags(list(records), picks), config_pairs(list(records), picks),
        directory / f'{stem}_test_ci', f'{run_name} | HP configs', resamples
    )
    return [path for path in paths if path]


def config_pairs(labels: Sequence[str], picks: Dict[str, str]) -> List[Pair]:
    return pick_pairs(picks) + [(DEFAULT_LABEL, label) for label in labels if label != DEFAULT_LABEL]


def analyze_catch(spec: SegmentationSpec, configs: List[dict], run_name: str, resamples: int = 1000) -> List[Path]:
    records = {path.stem: path for path in prediction_paths(spec)}
    if len(records) < len(configs):
        raise FileNotFoundError(
            f'{len(records)} of {len(configs)} configs have own-test predictions; run scc-hp-predict first')
    picks = pick_runs(records)
    directory = study_catch_dir(run_name, spec.split, RUNS)
    _, counts = load_catch_counts({label: run_slides_dir(directory, label) for label in records})
    return write_catch_ci(
        ensemble_counts(counts), pick_tags(list(records), picks), config_pairs(list(records), picks),
        directory / f'{run_name}_hp_catch_ci', f'{run_name} | HP configs', resamples
    )
