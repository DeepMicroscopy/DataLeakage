from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data.pipelines import MILSpec
from training.comparison import METRIC_LABELS
from training.mil_mlp.augmented import TREND_CONDITION_COLOURS
from training.mil_mlp.cross_cohort import cohort_slug
from training.mil_mlp.finetune import (
    BASE, FROM_EXTERNAL, FROM_TRAIN, ORIGINS, STUDY, TRAINED, TUNED, predictions_dir, results_dir,
)
from training.mil_mlp.hp_analysis import EXTERNAL, SCORE_METRICS, _fold_mean, _pyplot, _save_figure, score, write_csv
from training.mil_mlp.val_absorb import _bootstrap_ci
from utils.logger import logger

VAL, TEST = 'val', 'test'
SIDES = (VAL, TEST, EXTERNAL)
SIDE_LABELS = {VAL: 'Validation', TEST: 'Test', EXTERNAL: 'External cohort'}

WITHOUT, JOINT, SEQUENTIAL = 'without', 'joint', 'sequential'
ARMS = (WITHOUT, JOINT, SEQUENTIAL)
SEEN = (JOINT, SEQUENTIAL)
DIFFERENCE = 'difference'
ARM_LABELS = {
    WITHOUT: 'Never saw the slides',
    JOINT: 'Slides in the training data',
    SEQUENTIAL: 'Fine-tuned on the slides',
}
ARM_COLOURS = dict(zip(SEEN, TREND_CONDITION_COLOURS))
ARM_SOURCES = {
    FROM_TRAIN: {WITHOUT: TRAINED, JOINT: BASE, SEQUENTIAL: TUNED},
    FROM_EXTERNAL: {WITHOUT: BASE, JOINT: TRAINED, SEQUENTIAL: TUNED},
}
K_LABEL = 'Patients per class in the slide set'
ORIGIN_LABELS = {FROM_TRAIN: 'slides from the training split', FROM_EXTERNAL: 'slides from the external cohort'}


def side_scores(
        oof_probs: np.ndarray,
        test_probs: np.ndarray,
        ext_probs: np.ndarray,
        base: dict,
        ext_mask: np.ndarray
) -> dict:
    folds = np.unique(base['oof_fold'])
    row = {}
    for metric in SCORE_METRICS:
        row[f'{VAL}_{metric}'] = float(np.mean([
            score(oof_probs[base['oof_fold'] == fold], base['oof_labels'][base['oof_fold'] == fold], metric)
            for fold in folds
        ]))
        row[f'{TEST}_{metric}'] = _fold_mean(
            test_probs, base['test_labels'], np.ones(len(base['test_labels']), dtype=bool), metric
        )
        row[f'{EXTERNAL}_{metric}'] = _fold_mean(ext_probs, base['ext_labels'], ext_mask, metric)
    return row


def compared_arms(arms: Dict[str, dict]) -> dict:
    row = {}
    for arm in ARMS:
        row.update({f'{arm}_{key}': round(value, 6) for key, value in arms[arm].items()})
    for key in arms[WITHOUT]:
        for arm in SEEN:
            row[f'gain_{arm}_{key}'] = round(arms[arm][key] - arms[WITHOUT][key], 6)
        row[f'{DIFFERENCE}_{key}'] = round(arms[SEQUENTIAL][key] - arms[JOINT][key], 6)
    return row


def load_rows(spec: MILSpec, plan: dict) -> List[dict]:
    directory = predictions_dir(spec)
    bases = sorted(path for path in directory.glob(f'{BASE}_s*.npz') if '.partial' not in path.name)
    if not bases:
        raise FileNotFoundError(f'No base scores under {directory}; run ft-train first')
    cases = {(draw['origin'], draw['k'], draw['draw']): draw['cases'][0] for draw in plan['draws']}

    rows = []
    for base_path in bases:
        seed = int(base_path.stem.rsplit('_s', 1)[1])
        base = dict(np.load(base_path))
        everything = np.ones(len(base['ext_labels']), dtype=bool)

        for origin in ORIGINS:
            for path in sorted(directory.glob(f'{origin}_k*_s{seed}.npz')):
                k = int(path.stem.split('_')[1][1:])
                group = dict(np.load(path))
                for i, draw in enumerate(group['draws']):
                    kept = everything
                    if origin == FROM_EXTERNAL:
                        kept = ~np.isin(base['ext_case_ids'], cases[origin, k, int(draw)])
                    scores = {BASE: side_scores(base['oof_probs'], base['test_probs'], base['ext_probs'], base, kept)}
                    for source in (TRAINED, TUNED):
                        scores[source] = side_scores(
                            group[f'{source}_oof_probs'][i], group[f'{source}_test_probs'][i],
                            group[f'{source}_ext_probs'][i], base, kept
                        )
                    arms = {arm: scores[source] for arm, source in ARM_SOURCES[origin].items()}

                    rows.append({
                        'seed': seed, 'origin': origin, 'k': k, 'draw': int(draw),
                        'slides': round(float(np.mean(group['slides'][i])), 2),
                        'external_slides': int(kept.sum()),
                        **compared_arms(arms),
                    })
    if not rows:
        raise FileNotFoundError(f'Base scores but no slide-set scores under {directory}; run ft-train first')
    return rows


def _values(rows: List[dict], column: str) -> np.ndarray:
    return np.array([row[column] for row in rows], dtype=float)


def _mean_ci(prefix: str, values: np.ndarray, resamples: int, rng: np.random.Generator) -> dict:
    lo, hi = _bootstrap_ci(values, resamples, rng)
    return {
        f'{prefix}_mean': round(float(values.mean()), 6),
        f'{prefix}_lo': round(lo, 6),
        f'{prefix}_hi': round(hi, 6),
    }


def _grouped(rows: List[dict]) -> Dict[Tuple[str, int], List[dict]]:
    grouped: Dict[Tuple[str, int], List[dict]] = {}
    for row in rows:
        grouped.setdefault((row['origin'], row['k']), []).append(row)
    return dict(sorted(grouped.items(), key=lambda item: (ORIGINS.index(item[0][0]), item[0][1])))


def summary_rows(rows: List[dict], metric: str, resamples: int, rng: np.random.Generator) -> List[dict]:
    out = []
    for (origin, k), group in _grouped(rows).items():
        row = {
            'metric': metric, 'origin': origin, 'k': k, 'runs': len(group),
            'slides': round(float(_values(group, 'slides').mean()), 2),
        }
        for side in SIDES:
            for arm in ARMS:
                row[f'{arm}_{side}'] = round(float(_values(group, f'{arm}_{side}_{metric}').mean()), 6)
            for arm in SEEN:
                row.update(_mean_ci(f'gain_{arm}_{side}', _values(group, f'gain_{arm}_{side}_{metric}'),
                                    resamples, rng))
            row.update(_mean_ci(f'{DIFFERENCE}_{side}', _values(group, f'{DIFFERENCE}_{side}_{metric}'),
                                resamples, rng))
        out.append(row)
    return out


def _errors(points: List[dict], prefix: str) -> Tuple[List[float], List[List[float]]]:
    means = [row[f'{prefix}_mean'] for row in points]
    spread = [
        [max(0.0, row[f'{prefix}_mean'] - row[f'{prefix}_lo']) for row in points],
        [max(0.0, row[f'{prefix}_hi'] - row[f'{prefix}_mean']) for row in points],
    ]
    return means, np.nan_to_num(spread).tolist()


def _k_axis(axis, points: List[dict]) -> np.ndarray:
    positions = np.arange(len(points))
    axis.axhline(0.0, color='0.4', linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels([str(row['k']) for row in points])
    return positions


def write_gain_plot(
        summary: List[dict],
        metrics: Sequence[str],
        origin: str,
        title: str,
        path: Path,
        xlabel: str = K_LABEL
) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    figure, axes = plt.subplots(
        len(metrics), len(SIDES), figsize=(4.8 * len(SIDES), 4.2 * len(metrics)), squeeze=False, sharey='row'
    )
    for line, metric in zip(axes, metrics):
        points = [row for row in summary if row['metric'] == metric and row['origin'] == origin]
        for axis, side in zip(line, SIDES):
            positions = _k_axis(axis, points)
            for offset, arm in enumerate(SEEN):
                means, spread = _errors(points, f'gain_{arm}_{side}')
                axis.errorbar(positions + (offset - 0.5) * 0.12, means, yerr=spread, marker='o', capsize=3,
                              color=ARM_COLOURS[arm], label=ARM_LABELS[arm])
            axis.set(title=f'{SIDE_LABELS[side]}\n{METRIC_LABELS.get(metric, metric)}', xlabel=xlabel)
        line[0].set_ylabel('Gain over the model that never saw them\n(mean, 95% CI)')
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return _save_figure(plt, figure, path)


def write_difference_plot(
        summary: List[dict],
        metrics: Sequence[str],
        title: str,
        path: Path,
        xlabel: str = K_LABEL
) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    origins = [origin for origin in ORIGINS if any(row['origin'] == origin for row in summary)]
    figure, axes = plt.subplots(len(metrics), len(origins), figsize=(5.8 * len(origins), 4.2 * len(metrics)),
                                squeeze=False, sharey='row')
    for line, metric in zip(axes, metrics):
        for axis, origin in zip(line, origins):
            points = [row for row in summary if row['metric'] == metric and row['origin'] == origin]
            positions = _k_axis(axis, points)
            for offset, (side, colour) in enumerate(zip(SIDES, TREND_CONDITION_COLOURS)):
                means, spread = _errors(points, f'{DIFFERENCE}_{side}')
                axis.errorbar(positions + (offset - 1) * 0.1, means, yerr=spread, marker='o', capsize=3,
                              color=colour, label=SIDE_LABELS[side])
            axis.set(title=f'{ORIGIN_LABELS[origin].capitalize()}\n{METRIC_LABELS.get(metric, metric)}', xlabel=xlabel)
        line[0].set_ylabel('Fine-tuned minus jointly trained\n(mean, 95% CI)')
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return _save_figure(plt, figure, path)


def print_summary(summary: List[dict], metric: str):
    for origin in ORIGINS:
        points = [row for row in summary if row['metric'] == metric and row['origin'] == origin]
        if not points:
            continue
        logger.section(f'{METRIC_LABELS.get(metric, metric)}: {ORIGIN_LABELS[origin]}, gain over the model that '
                       f'never saw them')
        for row in points:
            parts = [
                f"{side} {row[f'{WITHOUT}_{side}']:.4f}  joint {row[f'gain_{JOINT}_{side}_mean']:+.4f}  "
                f"fine-tuned {row[f'gain_{SEQUENTIAL}_{side}_mean']:+.4f}  "
                f"difference {row[f'{DIFFERENCE}_{side}_mean']:+.4f} "
                f"[{row[f'{DIFFERENCE}_{side}_lo']:+.4f}, {row[f'{DIFFERENCE}_{side}_hi']:+.4f}]"
                for side in SIDES
            ]
            logger.result(f"k={row['k']} ({row['runs']} runs, {row['slides']:.1f} slides)", '   '.join(parts),
                          width=36)


def analyze(
        spec: MILSpec,
        plan: dict,
        run_name: str,
        resamples: int = 1000,
        metrics: Optional[Sequence[str]] = None,
        seed: int = 0,
) -> List[Path]:
    metrics = list(metrics or SCORE_METRICS)
    directory = results_dir(spec)
    target = plan['target_cohort']
    stem = f'{run_name}_{STUDY}__{cohort_slug(target)}'
    heading = f'{run_name} | {spec.cohort} | {spec.encoder} | {spec.split} | external {target}'
    rng = np.random.default_rng(seed)

    rows = load_rows(spec, plan)
    logger.result('Slide sets', f"{len(rows)} runs over {len({row['seed'] for row in rows})} seed(s)")
    logger.result('External cohort', f"{target}, {plan['external_slides']:,} slides; a slide set drawn from it is "
                                     f'left out of its score')
    logger.result('Fine-tuning', f"{plan['epochs']} epochs at {plan['lr_scale']:g} x the base learning rate")
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    summary = [row for metric in metrics for row in summary_rows(rows, metric, resamples, rng)]
    for metric in metrics:
        print_summary(summary, metric)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))

    for origin in ORIGINS:
        if any(row['origin'] == origin for row in summary):
            paths.append(write_gain_plot(
                summary, metrics, origin, f'{heading} | {ORIGIN_LABELS[origin]}',
                directory / f'{stem}_{origin}_gain.png'))
    paths.append(write_difference_plot(
        summary, metrics, f'{heading} | fine-tuning against joint training', directory / f'{stem}_difference.png'))
    return [path for path in paths if path]
