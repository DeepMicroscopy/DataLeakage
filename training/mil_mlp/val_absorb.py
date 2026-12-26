import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data.pipelines import MILSpec
from training.comparison import METRIC_LABELS
from training.mil_mlp.augmented import TREND_CONDITION_COLOURS
from training.mil_mlp.cross_cohort import cohort_slug
from training.mil_mlp.evaluation import BEST_CKPT
from training.mil_mlp.hp_analysis import EXTERNAL, SCORE_METRICS, _pyplot, _save_figure, run_scores, tune_cases, \
    write_csv
from training.mil_mlp.hp_search import HP_NAMES, default_hparams, hp_label, hp_overrides
from training.mil_mlp.trainer import run_directory
from training.results import load_run, reports_dir
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

STUDY = 'val_absorb'
HP_STUDY = 'hp_leakage'
POOLS_SUBDIR = 'pools'
FINAL_CKPT = 'final.ckpt'

CLEAN, REFIT, LEAKY = 'clean', 'refit', 'leaky'
CONDITIONS = (CLEAN, LEAKY, REFIT)
CONDITION_LABELS = {
    CLEAN: 'Clean (train only, early stop on val)',
    REFIT: 'Honest refit (train+val, fixed epochs)',
    LEAKY: 'Leaky refit (train+val, early stop on val)',
}
CONDITION_COLOURS = {
    CLEAN: TREND_CONDITION_COLOURS[0],
    LEAKY: TREND_CONDITION_COLOURS[1],
    REFIT: TREND_CONDITION_COLOURS[2]
}

VAL, TEST = 'val', 'test'
SIDE_LABELS = {VAL: 'Validation',TEST: 'Test', EXTERNAL: 'External cohort'}
DEFAULT_ORIGIN = 'default'
TOP = 10
SEEDS = 3
FOLDS = 3


def study_output(study: str) -> Path:
    root = config.output_dir.parent if config.study else config.output_dir
    return root / study


def hp_runs_csv(spec: MILSpec, plan: str, run_name: str, hp_study: str = HP_STUDY) -> Path:
    return (study_output(hp_study) / 'results' / spec.cohort / spec.encoder / spec.split / plan
            / f'{run_name}_hp_{plan}_runs.csv')


def hp_configs_json(plan: str, hp_study: str = HP_STUDY) -> Path:
    return study_output(hp_study) / f'hp_{plan}.json'


def top_hp_configs(runs_csv: Path, top: int, metric: str = 'val_auroc') -> List[Tuple[int, float]]:
    if not runs_csv.is_file():
        raise FileNotFoundError(f'No hyperparameter runs at {runs_csv}; run hp-analyze in the {HP_STUDY} study first')
    scores: Dict[int, List[float]] = {}
    with open(runs_csv, encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            if row.get(metric):
                scores.setdefault(int(row['config']), []).append(float(row[metric]))
    ranked = sorted(
        ((config_id, float(np.mean(values))) for config_id, values in scores.items()),
        key=lambda item: -item[1]
    )
    return ranked[:top]


def pool_configs(spec: MILSpec, plan: str, run_name: str, top: int, hp_study: str = HP_STUDY) -> List[dict]:
    configs_path = hp_configs_json(plan, hp_study)
    if not configs_path.is_file():
        raise FileNotFoundError(f'No hyperparameter configs at {configs_path}')
    source = {entry['id']: entry for entry in json.loads(configs_path.read_text(encoding='utf-8'))['configs']}

    pool = [{'id': 0, 'origin': DEFAULT_ORIGIN, 'hp_config': None, 'hp_val_auroc': None, **default_hparams()}]
    for config_id, score in top_hp_configs(hp_runs_csv(spec, plan, run_name, hp_study), top):
        hp = {name: source[config_id][name] for name in HP_NAMES}
        pool.append({
            'id': len(pool),
            'origin': f'{hp_study}:{plan}',
            'hp_config': config_id,
            'hp_val_auroc': round(score, 6), **hp
        })
    return pool


def pool_path(spec: MILSpec) -> Path:
    return config.output_dir / POOLS_SUBDIR / spec.cohort / spec.encoder / f'{spec.split}.json'


def write_pool(spec: MILSpec, pool: List[dict], meta: dict) -> Path:
    path = refuse_existing(pool_path(spec), 'The configuration pool')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, 'configs': pool}, indent=2) + '\n', encoding='utf-8')
    return path


def load_pool(spec: MILSpec) -> List[dict]:
    path = pool_path(spec)
    if not path.is_file():
        raise FileNotFoundError(
            f'No configuration pool at {path}; run va-configs --cohort {spec.cohort} --encoder {spec.encoder} '
            f'--split {spec.split} first')
    return json.loads(path.read_text(encoding='utf-8'))['configs']


def va_run_name(run_name: str, condition: str, config_id: int, seed: int) -> str:
    return f'{run_name}/{condition}/c{config_id:03d}/s{seed}'


def va_runs(name: str, spec: MILSpec, folds: int) -> List[Path]:
    return [isolated(run_directory(name, spec.cohort, spec.encoder, spec.split, fold)) for fold in range(folds)]


def refit_epochs(clean_runs: Sequence[Path]) -> int:
    epochs = []
    for run in clean_runs:
        result = load_run(run)
        if result is None:
            raise FileNotFoundError(f'Clean run {run} is incomplete; the refit needs every clean fold first')
        epochs.append(result.best_epoch)
    return max(1, int(round(float(np.median(epochs)))))


def overrides(hp: dict, seed: int, condition: str, epochs: Optional[int] = None) -> dict:
    values = hp_overrides(hp, seed)
    if condition == CLEAN:
        return values
    values['mil.absorb_val'] = True
    if condition == REFIT:
        if epochs is None:
            raise ValueError('The refit needs the epoch count taken from the clean run')
        values['mil_mlp.early_stopping.enabled'] = False
        values['mil_mlp.num_epochs'] = epochs
    return values


def checkpoint_name(condition: str) -> str:
    return FINAL_CKPT if condition == REFIT else BEST_CKPT


def predictions_dir(spec: MILSpec) -> Path:
    return reports_dir(cohort=spec.cohort, encoder=spec.encoder) / spec.split


def predictions_path(spec: MILSpec, condition: str, config_id: int, seed: int, target: Optional[str] = None) -> Path:
    suffix = f'__{cohort_slug(target)}' if target else ''
    return isolated(predictions_dir(spec) / f'{condition}_c{config_id:03d}_s{seed}{suffix}.npz')


def _parse(path: Path) -> Tuple[str, int, int]:
    condition, config_id, seed = path.stem.split('_')
    return condition, int(config_id[1:]), int(seed[1:])


def load_runs(spec: MILSpec, pool: List[dict], target: Optional[str] = None) -> Tuple[List[dict], set]:
    directory = predictions_dir(spec)
    paths = sorted(
        path for path in directory.glob('*_c*_s*.npz')
        if '__' not in path.stem and not path.stem.endswith('.partial')
    )
    if not paths:
        raise FileNotFoundError(f'No predictions under {directory}; run va-train first')

    test_seed = config.get('splits.test_seed', 1234)
    rows, tune = [], None
    for path in paths:
        condition, config_id, seed = _parse(path)
        record = dict(np.load(path))
        if tune is None:
            tune = tune_cases(record['test_case_ids'], record['test_labels'], test_seed)
        external = None
        if target:
            external_file = predictions_path(spec, condition, config_id, seed, target)
            if not external_file.is_file():
                logger.warning(f'No {target} predictions for {condition} config {config_id} seed {seed}')
            else:
                external = dict(np.load(external_file))
        hp = pool[config_id]
        epochs = None
        if condition == REFIT:
            hyperparams = _hyperparams(spec, condition, config_id, seed)
            epochs = hyperparams.get('num_epochs') if hyperparams else None
        rows.append({
            'condition': condition, 'config': config_id, 'seed': seed, 'origin': hp['origin'],
            **{name: hp_label(name, hp[name]) for name in HP_NAMES},
            'refit_epochs': epochs if epochs is not None else '',
            **run_scores(record, tune, external),
        })
    return rows, tune


def _hyperparams(spec: MILSpec, condition: str, config_id: int, seed: int) -> Optional[dict]:
    run = run_directory(va_run_name(config.training_config['model_name'], condition, config_id, seed),
                        spec.cohort, spec.encoder, spec.split, 0)
    path = run / 'hyperparams.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def sides(rows: List[dict]) -> List[str]:
    scored = any(key.startswith(f'{EXTERNAL}_') and value is not None for row in rows for key, value in row.items())
    return [TEST] + ([EXTERNAL] if scored else [])


def _column(rows: List[dict], name: str) -> np.ndarray:
    return np.array([row[name] if row.get(name) is not None else np.nan for row in rows], dtype=float)


def _stats(prefix: str, values: np.ndarray) -> dict:
    values = values[~np.isnan(values)]
    if not len(values):
        return {f'{prefix}_mean': None, f'{prefix}_sd': None}
    return {
        f'{prefix}_mean': round(float(values.mean()), 6),
        f'{prefix}_sd': round(float(values.std(ddof=1)), 6) if len(values) > 1 else 0.0,
    }


def _paired(rows: List[dict], condition: str, column: str) -> np.ndarray:
    clean = {(row['config'], row['seed']): row.get(column) for row in rows if row['condition'] == CLEAN}
    deltas = [
        row[column] - clean[(row['config'], row['seed'])]
        for row in rows
        if row['condition'] == condition and row.get(column) is not None
        and clean.get((row['config'], row['seed'])) is not None
    ]
    return np.array(deltas, dtype=float)


def _bootstrap_ci(values: np.ndarray, resamples: int, rng: np.random.Generator) -> Tuple[float, float]:
    if len(values) < 2:
        return float('nan'), float('nan')
    means = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(resamples)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summary_rows(rows: List[dict], metric: str, resamples: int, rng: np.random.Generator) -> List[dict]:
    out = []
    for condition in CONDITIONS:
        group = [row for row in rows if row['condition'] == condition]
        if not group:
            continue
        val = _column(group, f'{VAL}_{metric}')
        row = {'metric': metric, 'condition': condition, 'runs': len(group), **_stats(VAL, val)}
        for side in sides(rows):
            held_out = _column(group, f'{side}_{metric}')
            row.update(_stats(side, held_out))
            row.update(_stats(f'optimism_{side}', val - held_out))
        if condition != CLEAN:
            for side in sides(rows):
                deltas = _paired(rows, condition, f'{side}_{metric}')
                lo, hi = _bootstrap_ci(deltas, resamples, rng)
                row.update({
                    f'delta_{side}_mean': round(float(deltas.mean()), 6) if len(deltas) else None,
                    f'delta_{side}_lo': round(lo, 6) if len(deltas) else None,
                    f'delta_{side}_hi': round(hi, 6) if len(deltas) else None,
                    f'delta_{side}_pairs': len(deltas),
                })
        out.append(row)
    return out


def _seed_means(rows: List[dict], condition: str, column: str) -> Dict[int, float]:
    grouped: Dict[int, List[float]] = {}
    for row in rows:
        if row['condition'] == condition and row.get(column) is not None:
            grouped.setdefault(row['config'], []).append(row[column])
    return {config_id: float(np.mean(values)) for config_id, values in grouped.items()}


def selection_rows(rows: List[dict], metric: str) -> List[dict]:
    picks = [(CLEAN, CLEAN), (REFIT, CLEAN), (LEAKY, CLEAN), (LEAKY, LEAKY)]
    out = []
    for condition, picked_on in picks:
        reported = _seed_means(rows, picked_on, f'{VAL}_{metric}')
        if not reported:
            continue
        chosen = max(reported, key=reported.get)
        row = {
            'metric': metric, 'condition': condition, 'picked_on': picked_on, 'config': chosen,
            'picked_val': round(reported[chosen], 6),
        }
        own = _seed_means(rows, condition, f'{VAL}_{metric}')
        row['reported_val'] = round(own[chosen], 6) if chosen in own else None
        for side in sides(rows):
            held_out = _seed_means(rows, condition, f'{side}_{metric}')
            row[side] = round(held_out[chosen], 6) if chosen in held_out else None
            row[f'optimism_{side}'] = (round(row['reported_val'] - row[side], 6)
                                       if row['reported_val'] is not None and row[side] is not None else None)
        out.append(row)
    return out


def write_condition_plot(summary: List[dict], metrics: Sequence[str], title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.patches import Patch

    shown = [VAL] + [side for side in (TEST, EXTERNAL) if any(f'{side}_mean' in row for row in summary)]
    hatches = {VAL: '', TEST: '//', EXTERNAL: '..'}
    figure, axes = plt.subplots(1, len(metrics), figsize=(5.8 * len(metrics), 4.8), squeeze=False)
    width = 0.8 / len(shown)
    for axis, metric in zip(axes[0], metrics):
        points = [row for row in summary if row['metric'] == metric]
        positions = np.arange(len(points))
        for offset, side in enumerate(shown):
            means = [row.get(f'{side}_mean') or np.nan for row in points]
            sds = [row.get(f'{side}_sd') or 0.0 for row in points]
            axis.bar(
                positions + (offset - (len(shown) - 1) / 2) * width, means, width, yerr=sds, capsize=3,
                color=[CONDITION_COLOURS[row['condition']] for row in points],
                alpha=1.0 if side == VAL else 0.55, hatch=hatches[side], edgecolor='white', linewidth=0.8,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels([CONDITION_LABELS[row['condition']].split(' (')[0] for row in points])
        finite = [row.get(f'{side}_mean') for row in points for side in shown if row.get(f'{side}_mean')]
        if finite:
            axis.set_ylim(max(0.0, min(finite) - 0.08), min(1.0, max(finite) + 0.04))
        axis.set(title=METRIC_LABELS.get(metric, metric), ylabel='Score (mean +- sd over configs x seeds)')

    handles = [Patch(facecolor='0.4', alpha=1.0 if side == VAL else 0.55, hatch=hatches[side], edgecolor='white',
                     label=SIDE_LABELS[side]) for side in shown]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    return _save_figure(plt, figure, path)


def write_selection_plot(selection: List[dict], metrics: Sequence[str], title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.lines import Line2D

    shown = [side for side in (TEST, EXTERNAL) if any(row.get(side) is not None for row in selection)]
    markers = {TEST: 'o', EXTERNAL: 's'}
    figure, axes = plt.subplots(1, len(metrics), figsize=(5.8 * len(metrics), 4.8), squeeze=False)
    for axis, metric in zip(axes[0], metrics):
        points = [row for row in selection if row['metric'] == metric]
        positions = np.arange(len(points))
        reported = [row['reported_val'] if row['reported_val'] is not None else np.nan for row in points]
        axis.bar(positions, reported, 0.55, color=[CONDITION_COLOURS[row['condition']] for row in points],
                 alpha=0.35, label=SIDE_LABELS[VAL])
        for side in shown:
            values = [row[side] if row.get(side) is not None else np.nan for row in points]
            axis.scatter(positions, values, marker=markers[side], s=70, zorder=3,
                         color=[CONDITION_COLOURS[row['condition']] for row in points], edgecolor='black')
        axis.set_xticks(positions)
        axis.set_xticklabels([f"{row['condition']}\npicked on {row['picked_on']} (c{row['config']})"
                              for row in points], fontsize=8)
        finite = [value for row in points for value in (row['reported_val'], *(row.get(side) for side in shown))
                  if value is not None]
        if finite:
            axis.set_ylim(max(0.0, min(finite) - 0.08), min(1.0, max(finite) + 0.04))
        axis.set(title=METRIC_LABELS.get(metric, metric), ylabel='Score (seed mean of the picked config)')

    handles = [Line2D([], [], color='0.6', linewidth=8, alpha=0.5, label=SIDE_LABELS[VAL])]
    handles += [Line2D([], [], color='0.3', marker=markers[side], linestyle='', markersize=8,
                       markeredgecolor='black', label=SIDE_LABELS[side]) for side in shown]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    return _save_figure(plt, figure, path)


def print_summary(summary: List[dict], metric: str):
    logger.section(f'{METRIC_LABELS.get(metric, metric)} per condition (mean +- sd over configs x seeds)')
    for row in summary:
        if row['metric'] != metric:
            continue
        parts = [f"reported {row['val_mean']:.4f} +- {row['val_sd']:.4f}"]
        for side in (TEST, EXTERNAL):
            if row.get(f'{side}_mean') is not None:
                parts.append(f"{side} {row[f'{side}_mean']:.4f} +- {row[f'{side}_sd']:.4f}"
                             f" (optimism {row[f'optimism_{side}_mean']:+.4f})")
        for side in (TEST, EXTERNAL):
            if row.get(f'delta_{side}_mean') is not None:
                parts.append(f"{side} vs clean {row[f'delta_{side}_mean']:+.4f}"
                             f" [{row[f'delta_{side}_lo']:+.4f}, {row[f'delta_{side}_hi']:+.4f}]")
        logger.result(f"{CONDITION_LABELS[row['condition']]} ({row['runs']} runs)", '  '.join(parts), width=48)


def print_selection(selection: List[dict], metric: str):
    logger.section(f'{METRIC_LABELS.get(metric, metric)}: config picked on validation, scored held out')
    for row in selection:
        if row['metric'] != metric:
            continue
        parts = [f"reported {row['reported_val']:.4f}" if row['reported_val'] is not None else 'reported n/a']
        for side in (TEST, EXTERNAL):
            if row.get(side) is not None:
                parts.append(f"{side} {row[side]:.4f} (optimism {row[f'optimism_{side}']:+.4f})")
        logger.result(f"{row['condition']} picked on {row['picked_on']} -> c{row['config']:03d}", '  '.join(parts),
                      width=48)


def analyze(
        spec: MILSpec,
        pool: List[dict],
        run_name: str,
        target: Optional[str] = None,
        resamples: int = 1000,
        metrics: Optional[Sequence[str]] = None,
        seed: int = 0,
) -> List[Path]:
    metrics = list(metrics or SCORE_METRICS)
    directory = predictions_dir(spec)
    stem = f'{run_name}_{STUDY}' + (f'__{cohort_slug(target)}' if target else '')
    heading = f'{run_name} | {spec.cohort} | {spec.encoder} | {spec.split}'
    rng = np.random.default_rng(seed)

    rows, tune = load_runs(spec, pool, target)
    counts = {condition: sum(row['condition'] == condition for row in rows) for condition in CONDITIONS}
    logger.result('Runs', '  '.join(f'{condition} {count}' for condition, count in counts.items()))
    logger.result('Test halves', f'{len(tune)} tuning patients, the rest sealed')
    if target:
        logger.result('External cohort', target)
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    summary = [row for metric in metrics for row in summary_rows(rows, metric, resamples, rng)]
    for metric in metrics:
        print_summary(summary, metric)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))
    paths.append(
        write_condition_plot(
            summary,
            metrics, f'{heading} | validation vs held out per condition',
            directory / f'{stem}_conditions.png'
        )
    )

    selection = [row for metric in metrics for row in selection_rows(rows, metric)]
    for metric in metrics:
        print_selection(selection, metric)
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(
        write_selection_plot(
            selection,
            metrics,
            f'{heading} | picked config, validation vs held out',
            directory / f'{stem}_selection.png'
        )
    )
    return [path for path in paths if path]
