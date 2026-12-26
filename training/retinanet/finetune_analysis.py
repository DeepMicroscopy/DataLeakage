from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from training.mil_mlp.finetune import BASE, FROM_EXTERNAL, ORIGINS, STUDY, TRAINED, TUNED, base_run_name
from training.mil_mlp.finetune_analysis import (
    ARM_SOURCES, ARMS, JOINT, ORIGIN_LABELS, SEQUENTIAL, WITHOUT, compared_arms, print_summary, summary_rows,
    write_difference_plot, write_gain_plot,
)
from training.mil_mlp.hp_analysis import EXTERNAL, write_csv
from training.results import reports_dir
from training.retinanet.case_pool import CasePool, detections_dir, pool_path
from training.retinanet.external import bootstrap_ap, bootstrap_f1, case_weights
from training.retinanet.finetune import arm_name
from training.retinanet.hp_analysis import AP, F1, METRICS
from training.retinanet.metrics import average_precision, counts_at
from training.retinanet.threshold import TEST, VAL
from utils.logger import logger
from utils.study import isolated

K_LABEL = 'Cases per scanner in the set'
CONTRASTS = ((JOINT, WITHOUT), (SEQUENTIAL, WITHOUT), (SEQUENTIAL, JOINT))
BOOTSTRAPS = {F1: bootstrap_f1, AP: bootstrap_ap}

Pools = Dict[str, List[CasePool]]
Samples = Dict[tuple, List[np.ndarray]]


def load_pools(plan: dict, name: str) -> Optional[Pools]:
    directory = detections_dir(plan['cohort'], name, plan['split'])
    parts = {VAL: VAL, TEST: TEST, EXTERNAL: plan['target_cohort']}
    paths = {side: [pool_path(directory, fold, part) for fold in range(plan['folds'])] for side, part in parts.items()}
    if not all(path.is_file() for side in paths.values() for path in side):
        return None
    return {side: [CasePool.load(path) for path in found] for side, found in paths.items()}


def kept_cases(pool: CasePool, entry: dict, side: str) -> np.ndarray:
    if side != EXTERNAL or entry['origin'] != FROM_EXTERNAL:
        return np.ones(len(pool.cases), dtype=bool)
    drawn = entry['cases'][0]
    missing = sorted(set(drawn) - set(pool.cases.tolist()))
    if missing:
        raise ValueError(f'Drawn external case(s) {missing} are not among the scored external cases')
    return ~np.isin(pool.cases, drawn)


def side_scores(pools: Pools, entry: dict) -> Dict[str, float]:
    scores = {}
    for side, group in pools.items():
        parts = [(pool.detections(kept_cases(pool, entry, side)), pool.val_threshold) for pool in group]
        scores[f'{side}_{F1}'] = float(np.mean([counts_at(part, threshold)['f1'] for part, threshold in parts]))
        scores[f'{side}_{AP}'] = float(np.mean([average_precision(part) for part, _ in parts]))
    return scores


class CaseBootstrap:
    def __init__(self, resamples: int, seed: int):
        self.resamples, self.seed = resamples, seed
        self._drawn: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, pools: List[CasePool], side: str, metric: str, entry: dict) -> np.ndarray:
        if side not in self._drawn:
            self._drawn[side] = pools[0].cases, case_weights(pools[0], self.resamples, self.seed)
        cases, weights = self._drawn[side]
        if any(not np.array_equal(pool.cases, cases) for pool in pools):
            raise ValueError(f'The {side} cases differ between runs; no paired bootstrap possible')
        return np.mean(
            [BOOTSTRAPS[metric](pool, weights * kept_cases(pool, entry, side)) for pool in pools], axis=0)


def load_rows(plan: dict, run_name: str, seeds: List[int], bootstrap: CaseBootstrap) -> Tuple[List[dict], Samples]:
    rows, samples, left_out = [], {}, []
    for seed in seeds:
        base = load_pools(plan, base_run_name(run_name, seed))
        if base is None:
            raise FileNotFoundError(f'The base models of seed {seed} are not scored; run midog-ft-base first')

        for entry in plan['draws']:
            origin, k, draw = entry['origin'], entry['k'], entry['draw']
            pools = {BASE: base}
            for source in (TRAINED, TUNED):
                pools[source] = load_pools(plan, arm_name(run_name, origin, k, draw, seed, source))
            if any(group is None for group in pools.values()):
                left_out.append(f'{origin} k={k} draw {draw} seed {seed}')
                continue

            arms = {arm: pools[source] for arm, source in ARM_SOURCES[origin].items()}
            rows.append({
                'seed': seed, 'origin': origin, 'k': k, 'draw': draw, 'slides': len(entry['cases'][0]),
                'external_slides': int(kept_cases(base[EXTERNAL][0], entry, EXTERNAL).sum()),
                **compared_arms({arm: side_scores(group, entry) for arm, group in arms.items()}),
            })
            for metric in METRICS:
                for side in (TEST, EXTERNAL):
                    for arm, group in arms.items():
                        samples.setdefault((metric, side, origin, k, arm), []).append(
                            bootstrap(group[side], side, metric, entry))
    if left_out:
        logger.warning(f'{len(left_out)} set(s) are not fully trained and scored, left out: {left_out[:5]}')
    if not rows:
        raise FileNotFoundError('No slide set is fully scored yet; run midog-ft-train first')
    return rows, samples


def case_interval_rows(rows: List[dict], samples: Samples) -> List[dict]:
    out = []
    for metric, side, origin, k in dict.fromkeys(key[:4] for key in samples):
        group = [row for row in rows if row['origin'] == origin and row['k'] == k]
        drawn = {arm: np.mean(samples[metric, side, origin, k, arm], axis=0) for arm in ARMS}
        point = {arm: float(np.mean([row[f'{arm}_{side}_{metric}'] for row in group])) for arm in ARMS}
        values = [(arm, point[arm], drawn[arm]) for arm in ARMS]
        values += [(f'{a}-{b}', point[a] - point[b], drawn[a] - drawn[b]) for a, b in CONTRASTS]
        for name, mean, spread in values:
            lo, hi = np.percentile(spread, [2.5, 97.5])
            out.append({
                'metric': metric, 'scored_on': side, 'origin': origin, 'k_per_scanner': k,
                'set_cases': group[0]['slides'], 'runs': len(group), 'value': name, 'mean': round(mean, 6),
                'ci_lo': round(float(lo), 6), 'ci_hi': round(float(hi), 6), 'resamples': len(spread),
            })
    return out


def print_case_intervals(rows: List[dict]):
    logger.section('Fine-tuned minus jointly trained, 95% CI over test cases')
    for row in rows:
        if row['value'] == f'{SEQUENTIAL}-{JOINT}':
            logger.result(
                f"{row['metric']} {row['scored_on']}, {row['origin']} k={row['k_per_scanner']}",
                f"{row['mean']:+.4f} [{row['ci_lo']:+.4f}, {row['ci_hi']:+.4f}]", width=40
            )


def analyze(plan: dict, run_name: str, seeds: List[int], resamples: int = 1000, seed: int = 0) -> List[Path]:
    cohort, split, target = plan['cohort'], plan['split'], plan['target_cohort']
    rows, samples = load_rows(plan, run_name, seeds, CaseBootstrap(resamples, seed))
    logger.result('Sets', f"{len(rows)} of {len(plan['draws']) * len(seeds)} scored, {len(seeds)} seed(s)")
    logger.result('External cohort', f'{target}; a set drawn from it is left out of its score')
    logger.result('Fine-tuning', f"{plan['epochs']} epochs at {plan['lr_scale']:g} x the base learning rate")

    directory = isolated(reports_dir(cohort=cohort) / split)
    stem = f"{run_name}_{STUDY}__{target.replace('/', '-')}"
    heading = f'{run_name} | {cohort} | {split} | external {target}'
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    rng = np.random.default_rng(seed)
    summary = [row for metric in METRICS for row in summary_rows(rows, metric, resamples, rng)]
    for metric in METRICS:
        print_summary(summary, metric)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))

    intervals = case_interval_rows(rows, samples)
    print_case_intervals(intervals)
    paths.append(write_csv(intervals, directory / f'{stem}_ci.csv'))

    for origin in ORIGINS:
        if any(row['origin'] == origin for row in summary):
            paths.append(write_gain_plot(
                summary, METRICS, origin, f'{heading} | {ORIGIN_LABELS[origin]}',
                directory / f'{stem}_{origin}_gain.png', xlabel=K_LABEL))
    paths.append(write_difference_plot(
        summary, METRICS, f'{heading} | fine-tuning against joint training', directory / f'{stem}_difference.png',
        xlabel=K_LABEL))
    return [path for path in paths if path]
