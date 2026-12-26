from pathlib import Path
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from training.mil_mlp.hp_analysis import EXTERNAL
from training.retinanet.case_pool import CasePool, pool_path
from training.retinanet.external import bootstrap_ap, bootstrap_f1, case_weights
from training.retinanet.hp_analysis import AP, F1, METRICS
from training.retinanet.threshold import TEST
from utils.logger import logger

BOOTSTRAPS = {F1: bootstrap_f1, AP: bootstrap_ap}

Key = Hashable
Samples = Dict[Tuple[str, str], Dict[Key, np.ndarray]]


def run_samples(
        directories: Dict[Key, Path],
        folds: int,
        target: Optional[str],
        resamples: int,
        seed: int
) -> Samples:
    samples: Samples = {}
    for side, part in ((TEST, TEST), *(((EXTERNAL, target),) if target else ())):
        cases = weights = None
        for key, directory in directories.items():
            pools = [CasePool.load(pool_path(directory, fold, part)) for fold in range(folds)]
            if cases is None:
                cases = pools[0].cases
                weights = np.vstack([np.ones(len(cases)), case_weights(pools[0], resamples, seed)])
            if any(not np.array_equal(pool.cases, cases) for pool in pools):
                raise ValueError(f'The {side} cases of {directory} differ from the other runs; no paired bootstrap possible')
            for metric in METRICS:
                samples.setdefault((metric, side), {})[key] = np.mean(
                    [BOOTSTRAPS[metric](pool, weights) for pool in pools], axis=0)
    return samples


def interval_row(metric: str, side: str, value: str, runs: int, series: np.ndarray) -> dict:
    lo, hi = np.percentile(series[1:], [2.5, 97.5])
    return {
        'metric': metric, 'scored_on': side, 'value': value, 'runs': runs, 'mean': round(float(series[0]), 6),
        'ci_lo': round(float(lo), 6), 'ci_hi': round(float(hi), 6), 'resamples': len(series) - 1,
    }


def mean_series(samples: Dict[Key, np.ndarray], keys: Sequence[Key]) -> np.ndarray:
    return np.mean([samples[key] for key in keys], axis=0)


def print_intervals(rows: List[dict]):
    logger.section(f"95% CI from {rows[0]['resamples']} test case resamples per scanner")
    for row in rows:
        sign = '+' if '-' in row['value'] else ''
        logger.result(
            f"{row['metric']} {row['scored_on']}, {row['value']}",
            f"{row['mean']:{sign}.4f} [{row['ci_lo']:{sign}.4f}, {row['ci_hi']:{sign}.4f}]", width=44
        )
