import csv
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from training.mil_mlp.augmented import TREND_CONDITION_COLOURS
from training.mil_mlp.hp_analysis import _pyplot, _save_figure
from training.results import reports_dir
from training.retinanet.threshold_analysis import table_stem

REPORTED, SEALED, EXTERNAL = TREND_CONDITION_COLOURS[:3]
NEUTRAL = '0.45'
INK = '0.25'
EXTERNAL_LABELS = {'MIDOG2021_TEST': 'MIDOG 2021 test set'}


def _number(value: str):
    try:
        return float(value)
    except ValueError:
        return value


def read_table(path: Path) -> List[dict]:
    with open(path, encoding='utf-8', newline='') as handle:
        return [{key: _number(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def _has(rows: Sequence[dict], key: str) -> bool:
    return bool(rows) and rows[0].get(key, '') != ''


def _dumbbell(axis, labels: Sequence[str], start: Sequence[float], end: Sequence[float], colour: str):
    positions = list(range(len(labels)))
    for position, (low, high) in enumerate(zip(start, end)):
        axis.plot([low, high], [position, position], color=NEUTRAL, linewidth=1.5, zorder=1)
    axis.scatter(start, positions, s=60, facecolor='white', edgecolor=colour, linewidth=1.8, zorder=2)
    axis.scatter(end, positions, s=60, color=colour, zorder=3)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.margins(x=0.12, y=0.18)
    axis.grid(axis='y', visible=False)


def _threshold_legend(figure):
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [], [], linestyle='', marker='o', markersize=8, markerfacecolor='white', markeredgecolor=INK,
            markeredgewidth=1.8, label='Validation threshold'
        ),
        Line2D([], [], linestyle='', marker='o', markersize=8, color=INK, label='Threshold tuned on the test set'),
    ]
    figure.legend(handles=handles, loc='lower center', ncol=2, frameon=False)


def write_size_plot(rows: List[dict], external_label: str, title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.ticker import NullLocator

    series = [
        ('reported', 'Tuning cases', REPORTED, '-', 'o'),
        ('sealed', 'Sealed test half', SEALED, '--', 'o'),
    ]
    if _has(rows, 'external_gain_mean'):
        series.append(('external', external_label, EXTERNAL, '-.', 's'))

    n = [int(row['tune_cases']) for row in rows]
    figure, axis = plt.subplots(figsize=(6.6, 4.9))
    axis.axhline(0, color=NEUTRAL, linestyle=':', linewidth=1.2)
    for position, (key, label, colour, style, marker) in enumerate(series):
        mean = np.array([row[f'{key}_gain_mean'] for row in rows])
        deviation = np.array([row[f'{key}_gain_sd'] for row in rows])
        dodged = np.array(n) * (1 + 0.035 * (position - (len(series) - 1) / 2))
        axis.errorbar(
            dodged, mean, yerr=deviation, color=colour, linestyle=style, marker=marker, markersize=4.5,
            linewidth=2, elinewidth=1.3, capsize=3, label=label
        )

    axis.set_xscale('log')
    axis.set_xticks(n)
    axis.set_xticklabels([str(value) for value in n])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set(xlim=(n[0] / 1.2, n[-1] * 1.2), title=title,
             xlabel='Test cases used to tune the threshold',
             ylabel='F1 gain over the validation threshold\n(mean ± SD over folds)')
    figure.legend(loc='lower center', ncol=len(series), frameon=False)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return _save_figure(plt, figure, path)


def write_source_plot(rows: List[dict], external_label: str, title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    sides = [('tune', 'Tuning half', REPORTED, 'o'), ('sealed', 'Sealed test half', SEALED, 'o'),
             ('external', external_label, EXTERNAL, 's')]
    tuned = {row['scored_on']: row for row in rows if row['threshold_from'] == 'test'}
    sides = [side for side in sides if side[0] in tuned]
    if not sides:
        return None

    figure, axis = plt.subplots(figsize=(6.6, 0.8 * len(sides) + 1.4))
    axis.axvline(0, color=NEUTRAL, linestyle=':', linewidth=1.2)
    for position, (side, _, colour, marker) in enumerate(reversed(sides)):
        row = tuned[side]
        axis.errorbar(row['gain_over_val_mean'], position, xerr=row['gain_over_val_sd'], linestyle='',
                      marker=marker, markersize=7, color=colour, elinewidth=1.6, capsize=3)

    axis.set_yticks(range(len(sides)))
    axis.set_yticklabels([label for _, label, _, _ in reversed(sides)])
    axis.set_ylim(-0.6, len(sides) - 0.4)
    axis.grid(axis='y', visible=False)
    axis.set(title=title, xlabel='F1 gain over the validation threshold (mean ± SD over folds)')
    figure.tight_layout()
    return _save_figure(plt, figure, path)


def write_fold_plot(rows: List[dict], external_label: str, title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    folds = [row for row in rows if not isinstance(row['fold'], str)][::-1]
    panels = [('test', 'Test set', REPORTED)]
    if _has(rows, 'external_f1_val_threshold'):
        panels.append(('external', external_label, EXTERNAL))

    labels = [f'Fold {int(row["fold"])}  ({row["val_threshold"]:g} to {row["test_threshold"]:g})' for row in folds]
    figure, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels) + 1.6, 4.2), sharey=True, squeeze=False)
    for axis, (key, name, colour) in zip(axes[0], panels):
        _dumbbell(
            axis, labels, [row[f'{key}_f1_val_threshold'] for row in folds],
            [row[f'{key}_f1_test_threshold'] for row in folds], colour
        )
        axis.set(title=name, xlabel='F1')
    axes[0][0].set_ylabel('Fold (validation to test-tuned threshold)')

    _threshold_legend(figure)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return _save_figure(plt, figure, path)


def write_domain_plot(rows: List[dict], external_label: str, title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    rows = sorted(rows, key=lambda row: row['f1_val_threshold_mean'])
    labels = [f'{row["domain"].replace("_", " ")} (n={int(row["cases"])})' for row in rows]
    figure, axis = plt.subplots(figsize=(7.4, 4.2))
    _dumbbell(axis, labels, [row['f1_val_threshold_mean'] for row in rows],
              [row['f1_test_threshold_mean'] for row in rows], EXTERNAL)
    axis.set(xlabel=f'F1 on {external_label} (mean over folds)')

    _threshold_legend(figure)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return _save_figure(plt, figure, path)


def plot_thresholds(cohort: str, run_name: str, split: str, target: Optional[str] = None) -> List[Path]:
    directory = reports_dir(cohort=cohort)
    stem = table_stem(run_name, split, target)
    external_label = EXTERNAL_LABELS.get(target, target or 'External')
    scope = f'{cohort}, {split}'

    figures = (
        ('tune_size', write_size_plot, f'Threshold tuned on test cases ({scope})'),
        ('sources', write_source_plot, f'Threshold tuned on half of the test set ({scope})'),
        ('folds', write_fold_plot, f'Threshold tuned on the whole test set ({scope})'),
        ('external', write_domain_plot, f'{external_label} by scanner ({scope} models)'),
    )

    paths = []
    for name, writer, title in figures:
        table = directory / f'{stem}_{name}.csv'
        if not table.is_file():
            continue
        path = writer(read_table(table), external_label, title, directory / f'{stem}_{name}.png')
        if path:
            paths.append(path)
    return paths
