import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from data.pipelines import MILSpec
from training.comparison import METRIC_LABELS
from training.curves import _apply_style
from training.metrics import auroc_macro, balanced_accuracy, confusion_matrix
from training.mil_mlp.augmented import TREND_CONDITION_COLOURS
from training.mil_mlp.hp_search import (
    CONTINUOUS, HP_GRID, HP_NAMES, RANDOM, SWEEP, hp_label, predictions_dir, predictions_path,
)
from utils.config import config
from utils.logger import logger
from utils.study import isolated

SCORE_METRICS = ('auroc', 'balanced_acc')
TUNE, SEALED, EXTERNAL = 'tune', 'sealed', 'external'

REPORTED = (TUNE, SEALED, EXTERNAL)
SIDE_LABELS = {TUNE: 'Test (tuning half)', SEALED: 'Test (sealed half)', EXTERNAL: 'External cohort'}
SIDE_LINESTYLES = {TUNE: '-', SEALED: '--', EXTERNAL: ':'}
SELECTORS = {'val': 'Picked on validation', 'test': 'Picked on test'}
SELECTOR_COLOURS = {'val': TREND_CONDITION_COLOURS[0], 'test': TREND_CONDITION_COLOURS[1]}

N_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500)
BINS = 4
INERT = ('dropout',)
PERMUTATIONS = 200
SHOWN_PAIRS = 8
MEAN = 'mean'


def score(probs: np.ndarray, labels: np.ndarray, metric: str) -> float:
    if metric == 'auroc':
        return auroc_macro(probs, labels, probs.shape[1])
    return balanced_accuracy(confusion_matrix(probs.argmax(axis=1), labels, probs.shape[1]))


def tune_cases(case_ids: np.ndarray, labels: np.ndarray, seed: int) -> set:
    first = {}
    for case, label in zip(case_ids, labels):
        first.setdefault(str(case), int(label))
    rng = np.random.default_rng(seed)
    chosen = set()
    for label in sorted(set(first.values())):
        cases = sorted(case for case, value in first.items() if value == label)
        rng.shuffle(cases)
        chosen.update(cases[:len(cases) // 2])
    return chosen


def _fold_mean(probs: np.ndarray, labels: np.ndarray, mask: np.ndarray, metric: str) -> float:
    return float(np.mean([score(fold[mask], labels[mask], metric) for fold in probs]))


def run_scores(record, tune: set, external=None) -> dict:
    mask = np.isin(record['test_case_ids'], list(tune))
    folds = np.unique(record['oof_fold'])
    row = {}
    for metric in SCORE_METRICS:
        row[f'val_{metric}'] = float(np.mean([
            score(record['oof_probs'][record['oof_fold'] == fold], record['oof_labels'][record['oof_fold'] == fold],
                  metric)
            for fold in folds
        ]))
        for side, chosen in (('test', np.ones_like(mask)), (TUNE, mask), (SEALED, ~mask)):
            row[f'{side}_{metric}'] = _fold_mean(record['test_probs'], record['test_labels'], chosen, metric)
        if external is not None:
            row[f'{EXTERNAL}_{metric}'] = _fold_mean(
                external['probs'], external['labels'],
                np.ones(len(external['labels']), bool),
                metric
            )
    return row


def _parse(path: Path):
    config_id, seed = path.stem.split('_')
    return int(config_id[1:]), int(seed[1:])


def load_runs(spec: MILSpec, plan: str, configs: List[dict], target: Optional[str] = None):
    paths = sorted(
        path for path in predictions_dir(spec, plan).glob('c*_s*.npz')
        if '__' not in path.stem and not path.stem.endswith('.partial')
    )
    if not paths:
        raise FileNotFoundError(f'No predictions under {predictions_dir(spec, plan)}; run hp-train first')

    seed = config.get('splits.test_seed', 1234)
    rows, records, tune = [], {}, None
    for path in paths:
        config_id, train_seed = _parse(path)
        record = dict(np.load(path))
        if tune is None:
            tune = tune_cases(record['test_case_ids'], record['test_labels'], seed)
        external = None
        if target:
            external_path = predictions_path(spec, plan, config_id, train_seed, target)
            if not external_path.is_file():
                logger.warning(f'No {target} predictions for config {config_id} seed {train_seed}, external left empty')
            else:
                external = dict(np.load(external_path))
        hp = configs[config_id]
        rows.append({
            'config': config_id, 'seed': train_seed, 'varied': hp.get('varied') or '',
            **{name: hp_label(name, hp[name]) for name in HP_NAMES},
            **run_scores(record, tune, external)
        })
        records[(config_id, train_seed)] = (record, external)
    return rows, records, tune


def _columns(rows: List[dict]) -> List[str]:
    return [key for key in rows[0] if key.split('_')[0] in ('val', 'test', *REPORTED) and key != 'varied']


def seed_means(rows: List[dict]) -> Dict[int, dict]:
    columns = _columns(rows)
    grouped = {}
    for row in rows:
        grouped.setdefault(row['config'], []).append(row)
    means = {}
    for config_id, group in grouped.items():
        means[config_id] = {
            **{key: group[0][key] for key in group[0] if key not in columns and key != 'seed'},
            'seeds': len(group)
        }
        for column in columns:
            values = [row[column] for row in group if row.get(column) is not None]
            means[config_id][column] = float(np.mean(values)) if values else None
            means[config_id][f'{column}_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return means


def selection_curve(table: Dict[int, dict], metric: str, resamples: int, rng: np.random.Generator) -> List[dict]:
    ids = sorted(table)
    picks = {
        'val': np.array([table[i][f'val_{metric}'] for i in ids]),
        'test': np.array([table[i][f'{TUNE}_{metric}'] for i in ids])
    }
    sides = {
        side: np.array([table[i].get(f'{side}_{metric}') for i in ids], dtype=float) for side in REPORTED
        if table[ids[0]].get(f'{side}_{metric}') is not None
    }

    rows = []
    for n in sorted({n for n in N_GRID if n <= len(ids)} | {len(ids)}):
        draws = [rng.choice(len(ids), n, replace=False) for _ in range(resamples if n < len(ids) else 1)]
        for selector, values in picks.items():
            chosen = np.array([draw[np.nanargmax(values[draw])] for draw in draws])
            row = {'metric': metric, 'n': n, 'selected_by': selector}
            for side, reported in sides.items():
                lo, hi = np.percentile(reported[chosen], [2.5, 97.5])
                row.update(
                    {
                        f'{side}_mean': round(float(reported[chosen].mean()), 6),
                        f'{side}_lo': round(float(lo), 6), f'{side}_hi': round(float(hi), 6)
                    }
                )
            row['optimism'] = round(row[f'{TUNE}_mean'] - row[f'{SEALED}_mean'], 6)
            rows.append(row)
    return rows


def _levels(name: str, values: list) -> list:
    if name not in CONTINUOUS:
        return [None if value is None and name in INERT else json.dumps(value) for value in values]
    logs = np.log10([value for value in values if value])
    edges = np.quantile(logs, np.linspace(0, 1, BINS + 1)[1:-1]) if len(logs) else []
    return [
        None if value is None else ('0' if value == 0 else str(int(np.searchsorted(edges, np.log10(value)))))
        for value in values
    ]


def _eta(groups: np.ndarray, y: np.ndarray) -> float:
    total = ((y - y.mean()) ** 2).sum()
    if total == 0:
        return float('nan')
    return float(
        sum(
            (groups == group).sum() * (y[groups == group].mean() - y.mean()) ** 2
            for group in np.unique(groups)
        ) / total
    )


def _interaction(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> float:
    cells = np.array([f'{x}|{z}' for x, z in zip(a, b)])
    return _eta(cells, y) - _eta(a, y) - _eta(b, y)


def importance(table: Dict[int, dict], configs: List[dict], target: str, rng: np.random.Generator) -> List[dict]:
    ids = sorted(table)
    y_all = np.array([table[i][target] for i in ids])
    levels = {name: np.array(_levels(name, [configs[i][name] for i in ids]), dtype=object) for name in HP_NAMES}

    def effect(names, statistic):
        defined = np.all([levels[name] != None for name in names], axis=0)
        groups = [levels[name][defined].astype(str) for name in names]
        y = y_all[defined]
        observed = statistic(*groups, y)
        null = [statistic(*groups, rng.permutation(y)) for _ in range(PERMUTATIONS)]
        return {
            'target': target, 'kind': 'main' if len(names) == 1 else 'pair', 'hparams': ' x '.join(names),
            'share': round(observed, 6), 'null_mean': round(float(np.mean(null)), 6),
            'null_p95': round(float(np.percentile(null, 95)), 6), 'configs': int(defined.sum())
        }

    rows = [effect([name], _eta) for name in HP_NAMES]
    rows += [effect([a, b], _interaction) for a, b in combinations(HP_NAMES, 2)]
    return rows


def noise_floor(table: Dict[int, dict], target: str) -> dict:
    within = [row[f'{target}_sd'] for row in table.values() if row['seeds'] > 1]
    between = [row[target] for row in table.values()]
    return {
        'target': target, 'kind': 'noise', 'hparams': 'seed sd (within config) / config sd (between)',
        'share': round(float(np.mean(within)), 6) if within else '',
        'null_mean': round(float(np.std(between, ddof=1)), 6) if len(between) > 1 else '',
        'null_p95': '', 'configs': len(between)
    }


def best_threshold(p: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-p, kind='mergesort')
    ranked, positive = p[order], labels[order] == 1
    tp, fp = np.cumsum(positive), np.cumsum(~positive)
    pos, neg = max(tp[-1], 1), max(fp[-1], 1)
    cuts = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    balanced = (tp[cuts] / pos + (neg - fp[cuts]) / neg) / 2
    return float(ranked[cuts[np.argmax(balanced)]])


def _balanced(p: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    predicted = (p >= threshold).astype(np.int64)
    return balanced_accuracy(confusion_matrix(predicted, labels, 2))


def threshold_rows(records: dict, tune: set) -> List[dict]:
    scores = {source: {side: [] for side in REPORTED} for source in ('default', 'val', 'test')}
    cuts = {source: [] for source in scores}
    for record, external in records.values():
        mask = np.isin(record['test_case_ids'], list(tune))
        labels = record['test_labels']
        per_run = {source: {side: [] for side in REPORTED} for source in scores}
        for fold, probs in enumerate(record['test_probs']):
            val = record['oof_fold'] == fold
            p = probs[:, 1]
            chosen = {
                'default': 0.5,
                'val': best_threshold(record['oof_probs'][val, 1], record['oof_labels'][val]),
                'test': best_threshold(p[mask], labels[mask])
            }

            for source, cut in chosen.items():
                cuts[source].append(cut)
                per_run[source][TUNE].append(_balanced(p[mask], labels[mask], cut))
                per_run[source][SEALED].append(_balanced(p[~mask], labels[~mask], cut))
                if external is not None:
                    per_run[source][EXTERNAL].append(_balanced(external['probs'][fold, :, 1], external['labels'], cut))

        for source in scores:
            for side, values in per_run[source].items():
                if values:
                    scores[source][side].append(np.mean(values))

    rows = []
    for source in scores:
        row = {'threshold_from': source, 'threshold_mean': round(float(np.mean(cuts[source])), 6),
               'threshold_sd': round(float(np.std(cuts[source])), 6), 'runs': len(scores[source][TUNE])}
        for side, values in scores[source].items():
            if values:
                row[f'{side}_balanced_acc_mean'] = round(float(np.mean(values)), 6)
                row[f'{side}_balanced_acc_sd'] = round(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 6)
        rows.append(row)
    return rows


def sweep_rows(table: Dict[int, dict], configs: List[dict], metric: str) -> List[dict]:
    default = next(entry['id'] for entry in configs if entry.get('varied') is None)
    rows = []
    for name in dict.fromkeys(entry['varied'] for entry in configs if entry.get('varied')):
        ids = [default] + [entry['id'] for entry in configs if entry.get('varied') == name]
        ids = sorted((i for i in ids if i in table), key=lambda i: HP_GRID[name].index(configs[i][name])
        if configs[i][name] in HP_GRID[name] else -1)
        if not ids:
            continue
        by_val = max(ids, key=lambda i: table[i][f'val_{metric}'])
        by_test = max(ids, key=lambda i: table[i][f'{TUNE}_{metric}'])
        for i in ids:
            row = {'hparam': name, 'value': hp_label(name, configs[i][name]), 'config': i, 'default': i == default,
                   'seeds': table[i]['seeds'], 'picked_by_val': i == by_val, 'picked_by_test': i == by_test}
            for side in ('val', 'test', *REPORTED):
                if table[i].get(f'{side}_{metric}') is not None:
                    row[f'{side}_{metric}_mean'] = round(table[i][f'{side}_{metric}'], 6)
                    row[f'{side}_{metric}_sd'] = round(table[i][f'{side}_{metric}_sd'], 6)
            rows.append(row)
    return rows


def write_csv(rows: List[dict], path: Path) -> Path:
    path = isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n', restval='')
        writer.writeheader()
        writer.writerows(rows)
    return path


def _pyplot():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning('matplotlib is not installed, skipping the plots (pip install matplotlib)')
        return None
    _apply_style(plt)
    return plt


def _save_figure(plt, figure, path: Path) -> Path:
    path = isolated(path)
    figure.savefig(path, dpi=config.get('plotting.dpi', 300), facecolor='white')
    plt.close(figure)
    return path


def write_selection_plot(rows: List[dict], metrics: Sequence[str], title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    figure, axes = plt.subplots(1, len(metrics), figsize=(5.8 * len(metrics), 4.8), squeeze=False)
    sides = [side for side in REPORTED if f'{side}_mean' in rows[0]]
    for axis, metric in zip(axes[0], metrics):
        for selector, colour in SELECTOR_COLOURS.items():
            points = [row for row in rows if row['metric'] == metric and row['selected_by'] == selector]
            n = [row['n'] for row in points]
            for side in sides:
                axis.plot(
                    n,
                    [row[f'{side}_mean'] for row in points],
                    color=colour, linestyle=SIDE_LINESTYLES[side],
                    marker='o', markersize=4
                )
        axis.set_xscale('log')
        axis.set_xticks(n)
        axis.set_xticklabels([str(value) for value in n])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set(xlim=(n[0] / 1.3, n[-1] * 1.3), title=METRIC_LABELS.get(metric, metric),
                 xlabel='Configurations tried (N)')

    handles = [
        Line2D([], [], color=colour, linewidth=2.5, label=SELECTORS[selector])
        for selector, colour in SELECTOR_COLOURS.items()
    ]
    handles += [
        Line2D([], [], color='0.35', linestyle=SIDE_LINESTYLES[side], linewidth=2, label=SIDE_LABELS[side])
        for side in sides
    ]
    figure.legend(handles=handles, loc='lower center', ncol=3, frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    return _save_figure(plt, figure, path)


def write_importance_plot(rows: List[dict], target: str, title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    mains = [row for row in rows if row['target'] == target and row['kind'] == 'main']
    pairs = sorted(
        (row for row in rows if row['target'] == target and row['kind'] == 'pair'),
        key=lambda row: row['share'], reverse=True
    )[:SHOWN_PAIRS]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, group, heading in ((axes[0], mains, 'Main effects'), (axes[1], pairs, f'Top {SHOWN_PAIRS} interactions')):
        group = sorted(group, key=lambda row: row['share'])
        y = np.arange(len(group))
        axis.barh(y, [row['share'] for row in group], color=TREND_CONDITION_COLOURS[0])
        axis.scatter([row['null_p95'] for row in group], y, marker='|', s=200, color='0.2', zorder=3)
        axis.set_yticks(y, [row['hparams'] for row in group])
        axis.set(title=heading, xlabel='Share of variance')
    figure.suptitle(title)
    figure.tight_layout()
    return _save_figure(plt, figure, path)


def write_sweep_plot(rows: List[dict], metric: str, title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.lines import Line2D

    names = list(dict.fromkeys(row['hparam'] for row in rows))
    columns = min(3, len(names))
    lines = (
        ('val', TREND_CONDITION_COLOURS[0], '-'), (TUNE, TREND_CONDITION_COLOURS[1], '-'),
        (SEALED, TREND_CONDITION_COLOURS[1], '--'), (EXTERNAL, TREND_CONDITION_COLOURS[2], ':')
    )
    lines = [line for line in lines if f'{line[0]}_{metric}_mean' in rows[0]]
    grid = -(-len(names) // columns)
    figure, axes = plt.subplots(grid, columns, figsize=(4.8 * columns, 3.4 * grid + 0.8), squeeze=False)

    for axis, name in zip(axes.flat, names):
        points = [row for row in rows if row['hparam'] == name]
        x = np.arange(len(points))
        for side, colour, style in lines:
            axis.errorbar(
                x, [row[f'{side}_{metric}_mean'] for row in points],
                yerr=[row[f'{side}_{metric}_sd'] for row in points], color=colour, linestyle=style,
                marker='o', markersize=4, capsize=3
            )
        axis.set_xticks(x, [row['value'] + (' *' if row['default'] else '') for row in points])
        axis.set_title(name)
    for axis in list(axes.flat)[len(names):]:
        axis.set_visible(False)

    labels = {
        'val': 'Validation',
        TUNE: SIDE_LABELS[TUNE],
        SEALED: SIDE_LABELS[SEALED],
        EXTERNAL: SIDE_LABELS[EXTERNAL]
    }

    handles = [
        Line2D([], [], color=colour, linestyle=style, linewidth=2, label=labels[side])
        for side, colour, style in lines
    ]

    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(f'{title} ({METRIC_LABELS.get(metric, metric)}, mean ± sd over seeds, * = default)')
    figure.tight_layout(rect=(0, 0.6 / (3.4 * grid + 0.8), 1, 1))
    return _save_figure(plt, figure, path)


def print_selection(rows: List[dict], metric: str):
    logger.section(f'Best of N configurations, seed-mean {metric}: reported (tuning half) vs sealed half')
    for row in rows:
        if row['metric'] == metric:
            logger.result(
                f"N={row['n']:<4} {SELECTORS[row['selected_by']]}",
                f"tune {row[f'{TUNE}_mean']:.4f}  sealed {row[f'{SEALED}_mean']:.4f}  "
                f"optimism {row['optimism']:+.4f}", width=36
            )


def analyze(
        spec: MILSpec,
        plan: str,
        configs: List[dict],
        run_name: str,
        target: Optional[str] = None,
        resamples: int = 1000,
        metrics: Optional[Sequence[str]] = None,
        seed: int = 0
) -> List[Path]:
    metrics = list(metrics or SCORE_METRICS)
    directory = predictions_dir(spec, plan)
    stem = f'{run_name}_hp_{plan}'
    heading = f'{run_name} | {spec.cohort} | {spec.encoder} | {spec.split}'
    rng = np.random.default_rng(seed)

    rows, records, tune = load_runs(spec, plan, configs, target)
    table = seed_means(rows)
    logger.result('Runs', f'{len(rows)} ({len(table)} configs)')
    logger.result('Test halves', f'{len(tune)} tuning patients, the rest sealed')
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    if plan == RANDOM:
        selection = [
            row for metric in metrics
            for row in selection_curve(table, metric, resamples, rng)
        ]
        for metric in metrics:
            print_selection(selection, metric)
        paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
        paths.append(
            write_selection_plot(
                selection,
                metrics,
                f'{heading} | best of N random configs (seed mean)',
                directory / f'{stem}_selection.png'
            )
        )

        effects = [
            row for metric in metrics for side in ('val', 'test')
            for row in
            importance(table, configs, f'{side}_{metric}', rng) + [noise_floor(table, f'{side}_{metric}')]
        ]
        paths.append(write_csv(effects, directory / f'{stem}_importance.csv'))
        paths += [
            write_importance_plot(
                effects,
                f'test_{metric}',
                f'{heading} | test {METRIC_LABELS.get(metric, metric)}',
                directory / f'{stem}_importance_{metric}.png'
            )
            for metric in metrics
        ]

    if plan == SWEEP:
        for metric in metrics:
            swept = sweep_rows(table, configs, metric)
            paths.append(write_csv(swept, directory / f'{stem}_{metric}.csv'))
            paths.append(
                write_sweep_plot(swept, metric, f'{heading} | one at a time', directory / f'{stem}_{metric}.png'))

    classes = next(iter(records.values()))[0]['classes']
    if len(classes) == 2:
        paths.append(write_csv(threshold_rows(records, tune), directory / f'{stem}_threshold.csv'))
    else:
        logger.warning(f'{len(classes)} classes: the threshold analysis needs a binary task, skipped')
    return [path for path in paths if path]
