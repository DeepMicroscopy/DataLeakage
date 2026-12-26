from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from training.mil_mlp.hp_analysis import EXTERNAL, SEALED, TUNE, selection_curve, write_csv, write_selection_plot
from training.results import reports_dir
from training.retinanet.case_pool import CasePool, detections_dir, pool_path
from training.retinanet.external import ExternalRun, bootstrap_ap, bootstrap_f1, case_weights, score_runs
from training.retinanet.hp_search import HP_NAMES, hp_run, hp_run_name
from training.retinanet.metrics import average_precision, counts_at
from training.retinanet.threshold import TEST, VAL
from utils.config import config
from utils.logger import logger

F1 = 'det_f1'
AP = 'ap'
METRICS = (F1, AP)


def tune_mask(pool: CasePool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(pool.cases), dtype=bool)
    for domain in sorted(set(pool.domains)):
        members = np.flatnonzero(pool.domains == domain)
        rng.shuffle(members)
        mask[members[:len(members) // 2]] = True
    return mask


def fold_scores(directory: Path, fold: int, seed: int, target: Optional[str] = None) -> Dict[str, float]:
    test = CasePool.load(pool_path(directory, fold, TEST))
    tune = tune_mask(test, seed)
    sides = {
        'val': CasePool.load(pool_path(directory, fold, VAL)).detections(),
        'test': test.detections(),
        TUNE: test.detections(tune),
        SEALED: test.detections(~tune),
    }
    external = pool_path(directory, fold, target) if target else None
    if external and external.is_file():
        sides[EXTERNAL] = CasePool.load(external).detections()

    scores = {}
    for side, detections in sides.items():
        scores[f'{side}_{F1}'] = counts_at(detections, test.val_threshold)['f1']
        scores[f'{side}_{AP}'] = average_precision(detections)
    return scores


def run_scores(directory: Path, folds: int, seed: int, target: Optional[str], label: str) -> Optional[Dict[str, float]]:
    ready = [
        fold for fold in range(folds)
        if all(pool_path(directory, fold, name).is_file() for name in (VAL, TEST))
    ]
    if len(ready) < folds:
        if ready:
            logger.warning(f'{label}: only fold(s) {ready} of {folds} predicted, left out')
        return None

    per_fold = [fold_scores(directory, fold, seed, target) for fold in ready]
    shared = set.intersection(*(set(scores) for scores in per_fold))
    return {
        key: round(float(np.mean([scores[key] for scores in per_fold])), 6)
        for key in per_fold[0] if key in shared
    }


def drop_partial_external(rows: List[dict], target: Optional[str]) -> List[dict]:
    scored = [any(key.startswith(f'{EXTERNAL}_') for key in row) for row in rows]
    if target and any(scored) and not all(scored):
        logger.warning(f'Only {sum(scored)} of {len(rows)} runs have {target} detections; the external columns are dropped')
        return [{key: value for key, value in row.items() if not key.startswith(f'{EXTERNAL}_')} for row in rows]
    return rows


def load_runs(
        cohort: str,
        split: str,
        run_name: str,
        configs: List[dict],
        folds: int,
        seed: int,
        target: Optional[str] = None
) -> List[dict]:
    rows = []
    for hp in configs:
        directory = detections_dir(cohort, hp_run_name(run_name, hp['id']), split)
        scores = run_scores(directory, folds, seed, target, f"Config {hp['id']}")
        if scores:
            rows.append({'config': hp['id'], **{name: hp[name] for name in HP_NAMES}, 'folds': folds, **scores})
    return drop_partial_external(rows, target)


def picked_rows(
        rows: List[dict],
        cohort: str,
        split: str,
        run_name: str,
        folds: int,
        target: Optional[str],
        resamples: int,
        seed: int
) -> List[dict]:
    draw = {F1: bootstrap_f1, AP: bootstrap_ap}
    out = []
    for metric in METRICS:
        picks = {
            'val': max(rows, key=lambda row: row[f'val_{metric}'])['config'],
            'test': max(rows, key=lambda row: row[f'{TUNE}_{metric}'])['config'],
        }
        for side in (TUNE, SEALED, EXTERNAL):
            if side == EXTERNAL and f'{EXTERNAL}_{metric}' not in rows[0]:
                continue
            part = target if side == EXTERNAL else TEST
            pools = {
                picked_on: [
                    CasePool.load(pool_path(detections_dir(cohort, hp_run_name(run_name, config_id), split), fold, part))
                    for fold in range(folds)
                ] for picked_on, config_id in picks.items()
            }
            first = pools['val'][0]
            if any(not np.array_equal(pool.cases, first.cases) for group in pools.values() for pool in group):
                raise ValueError(f'The {side} detections cover different cases; no paired case bootstrap possible')

            tune = tune_mask(first, config.get('midog.splits.test_seed', 1234))
            keep = {TUNE: tune, SEALED: ~tune, EXTERNAL: np.ones(len(tune), dtype=bool)}[side]
            weights = np.vstack([keep.astype(float), case_weights(first, resamples, seed, keep)])
            values = {
                picked_on: np.mean([draw[metric](pool, weights) for pool in group], axis=0)
                for picked_on, group in pools.items()
            }
            for picked_on, series in values.items():
                gain = series - values['val']
                low, high = np.percentile(series[1:], [2.5, 97.5])
                gain_low, gain_high = np.percentile(gain[1:], [2.5, 97.5])
                out.append({
                    'metric': metric, 'scored_on': side, 'picked_on': picked_on, 'config': picks[picked_on],
                    'cases': int(keep.sum()), 'score': round(float(series[0]), 6),
                    'ci_lo': round(float(low), 6), 'ci_hi': round(float(high), 6),
                    'gain_over_val': round(float(gain[0]), 6),
                    'gain_ci_lo': round(float(gain_low), 6), 'gain_ci_hi': round(float(gain_high), 6),
                    'resamples': resamples,
                })
    return out


def print_picked(picked: List[dict]):
    logger.section(f'Picked config, 95% CI from {picked[0]["resamples"]} case resamples per scanner')
    for row in picked:
        gain = '' if row['picked_on'] == 'val' else (
            f"  vs val {row['gain_over_val']:+.4f} [{row['gain_ci_lo']:+.4f}, {row['gain_ci_hi']:+.4f}]")
        logger.result(
            f"{row['metric']} {row['scored_on']}, picked on {row['picked_on']} -> c{row['config']:03d}",
            f"{row['score']:.4f} [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]{gain}", width=44
        )


def interval_tables(
        rows: List[dict],
        cohort: str,
        split: str,
        run_name: str,
        folds: int,
        target: Optional[str],
        stem: str,
        resamples: int,
        seed: int
) -> List[Path]:
    directory = reports_dir(cohort=cohort)
    extra = {f"c{row['config']:03d}": {name: row[name] for name in HP_NAMES} for row in rows}
    parts = [(TEST, 'test_ci', f'{cohort} own test set')]
    if target:
        parts.append((target, f'external_{target.replace("/", "-")}', f'{target} as an external test set'))

    paths = []
    for part, name, title in parts:
        runs = []
        for row in rows:
            model_name = hp_run_name(run_name, row['config'])
            detections = detections_dir(cohort, model_name, split)
            runs += [
                ExternalRun(
                    f"c{row['config']:03d}", fold, hp_run(model_name, cohort, split, fold),
                    pool_path(detections, fold, part)
                )
                for fold in range(folds)
            ]
        paths += score_runs(
            runs, part, directory / f'{stem}_{name}', extra, resamples=resamples, seed=seed, title=title)[1]

    picked = picked_rows(rows, cohort, split, run_name, folds, target, resamples, seed)
    print_picked(picked)
    paths.append(write_csv(picked, directory / f'{stem}_picked_ci.csv'))
    return paths


def analyze(
        cohort: str,
        split: str,
        configs: List[dict],
        run_name: str,
        folds: int,
        target: Optional[str] = None,
        resamples: int = 1000,
        seed: int = 0
) -> List[Path]:
    rows = load_runs(cohort, split, run_name, configs, folds, config.get('midog.splits.test_seed', 1234), target)
    if not rows:
        raise FileNotFoundError(
            f'No config with all {folds} folds predicted under '
            f'{detections_dir(cohort, hp_run_name(run_name, 0), split).parent.parent}; run midog-hp-predict first'
        )

    directory = reports_dir(cohort=cohort)
    stem = f'{run_name}_{split}_hp'
    rng = np.random.default_rng(seed)
    logger.result('Configs', f'{len(rows)} of {len(configs)} predicted')
    logger.result('External', target if f'{EXTERNAL}_{F1}' in rows[0] else 'not scored')
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    table = {row['config']: row for row in rows}
    selection = [row for metric in METRICS for row in selection_curve(table, metric, resamples, rng)]
    for metric in METRICS:
        logger.section(f'Best of N configurations, {metric}: reported (tuning half) vs sealed half')
        for row in selection:
            if row['metric'] == metric:
                logger.result(
                    f"N={row['n']:<4} picked on {row['selected_by']}",
                    f"tune {row[f'{TUNE}_mean']:.4f}  sealed {row[f'{SEALED}_mean']:.4f}  "
                    f"optimism {row['optimism']:+.4f}",
                    width=36
                )
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(
        write_selection_plot(
            selection, METRICS,
            f'{run_name} | {cohort} | {split} | best of N configs',
            directory / f'{stem}_selection.png'
        )
    )
    paths += interval_tables(
        rows, cohort, split, run_name, folds, target if f'{EXTERNAL}_{F1}' in rows[0] else None, stem, resamples, seed)
    return [path for path in paths if path]
