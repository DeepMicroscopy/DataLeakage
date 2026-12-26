import csv
from pathlib import Path
from typing import Dict, List, Optional

from data.splits.augmented import aug_grid, aug_split_name
from preprocessing.features.augment import NONE
from training.comparison import (
    ENCODER_LABELS, METRIC_LABELS, MISSING, ComparisonTable, _cell, _resolve_metrics, _winners,
    format_table, write_comparison, write_png,
)
from training.curves import _apply_style
from training.mil_mlp.evaluation import ENSEMBLE, TEST_METRICS
from training.results import reports_dir, spread
from utils.config import config
from utils.logger import logger
from utils.study import isolated

SUMMARY_METRICS = ('auroc', 'balanced_acc')

AUG_CORNER = 'Copied test slides'
TREND_XLABEL = 'Test slides copied into dev (%)'
TREND_MARKERS = 'osD^v<>'
TREND_LINESTYLES = ('-', '--', '-.', ':')
TREND_CONDITION_COLOURS = ('#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300')
AUG_LABELS = {
    NONE: 'Clean', 'identity': 'Identity', 'geom': 'Geom', 'stain': 'Stain', 'strong': 'Strong',
    'synthetic': 'Synthetic', 'synthetic_test': 'Synthetic (test pairs)',
    'synthetic_test_dev': 'Synthetic (test-dev pairs)', 'synthetic_dev': 'Synthetic (dev)',
}


def read_test_report(path: Path) -> Optional[Dict[str, dict]]:
    if not path.is_file():
        return None
    with open(path, encoding='utf-8', newline='') as handle:
        return {row['fold']: row for row in csv.DictReader(handle)}


def aug_rows(
        cohort: str,
        encoder: str,
        base: str,
        run_name: str,
        augs: List[str],
        levels: List[int],
        directory: Optional[Path] = None,
        suffix: str = ''
) -> List[dict]:
    directory = directory or reports_dir(cohort=cohort, encoder=encoder)
    rows = []
    for aug, level in aug_grid(augs, levels):
        split = aug_split_name(base, aug, level)
        report = read_test_report(directory / f'{run_name}_test_{split}{suffix}.csv')
        if report is None:
            continue
        rows.append({'base': base, 'aug': aug, 'level': level, 'split': split, **fold_stats(report)})
    return rows


def fold_stats(report: Dict[str, dict]) -> dict:
    """Mean and sd over the folds of a test report, plus its ensemble row."""
    folds = [row for fold, row in report.items() if fold != ENSEMBLE]
    stats = {'folds': len(folds), 'n_test': folds[0]['n'] if folds else ''}
    for metric in TEST_METRICS:
        average, deviation = spread([float(fold[f'test_{metric}']) for fold in folds])
        stats[f'{metric}_mean'] = round(average, 6)
        stats[f'{metric}_sd'] = round(deviation, 6)
        stats[f'{metric}_ensemble'] = round(float(report[ENSEMBLE][f'test_{metric}']), 6) if ENSEMBLE in report else ''
    return stats


def write_aug_summary(rows: List[dict], cohort: str, encoder: str, base: str, run_name: str,
                      directory: Optional[Path] = None) -> Path:
    path = isolated((directory or reports_dir(cohort=cohort, encoder=encoder)) / f'{run_name}_aug_{base}.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def print_aug_summary(rows: List[dict], base: str):
    logger.section(f'Augmented copies of test slides in dev: {base} (test, mean ± sd over folds)')
    for row in rows:
        cells = '  '.join(f"{metric} {row[f'{metric}_mean']:.4f} ± {row[f'{metric}_sd']:.4f}"
                          for metric in SUMMARY_METRICS)
        logger.result(f"{row['aug']:<8} {row['level']:>3}%", cells)


def _aug_label(aug: str, level: int) -> str:
    return f'{AUG_LABELS.get(aug, aug)} {level}%'


def aug_table(
        cohort: str,
        encoders: List[str],
        base: str,
        run_name: str,
        augs: List[str],
        levels: List[int],
        metrics: Optional[List[str]] = None,
        digits: int = 4
) -> ComparisonTable:
    metrics = _resolve_metrics(metrics, test=True)
    grid = sorted(aug_grid(augs, levels),
                  key=lambda entry: (entry[0] != NONE, augs.index(entry[0]) if entry[0] in augs else -1, entry[1]))

    columns = {}
    for encoder in encoders:
        rows = {(row['aug'], row['level']): row for row in aug_rows(cohort, encoder, base, run_name, augs, levels)}
        if not rows:
            logger.warning(f'No augmented-copy test reports for encoder {encoder!r}, dropping its columns')
            continue
        columns[encoder] = {
            key: {metric: _cell(row[f'{metric}_mean'], row[f'{metric}_sd'], digits) for metric in metrics}
            for key, row in rows.items()}

    chosen = [encoder for encoder in encoders if encoder in columns]
    if not chosen:
        raise FileNotFoundError(f'No augmented-copy test reports for {cohort} / {base}; run aug-eval first')

    top = [AUG_CORNER] + [label for encoder in chosen
                          for label in [ENCODER_LABELS.get(encoder, encoder)] + [''] * (len(metrics) - 1)]
    second = [''] + [METRIC_LABELS.get(metric, metric) for _ in chosen for metric in metrics]
    table = ComparisonTable(rows=[top, second], bold=[[True] * len(top), [True] * len(top)],
                            encoders=chosen, metrics=metrics)

    for key in grid:
        if not any(key in columns[encoder] for encoder in chosen):
            continue
        cells = {encoder: columns[encoder].get(key, {}) for encoder in chosen}
        best = {metric: _winners([cells[encoder].get(metric, (MISSING, None))[1] for encoder in chosen], metric)
                for metric in metrics}
        row, flags = [_aug_label(*key)], [False]
        for position, encoder in enumerate(chosen):
            for metric in metrics:
                row.append(cells[encoder].get(metric, (MISSING, None))[0])
                flags.append(best[metric][position])
        table.rows.append(row)
        table.bold.append(flags)
    return table


def write_aug_table(table: ComparisonTable, cohort: str, base: str, run_name: str, aug: str) -> List[Path]:
    directory = isolated(reports_dir(cohort=cohort))
    stem = f'{run_name}_aug_{base}_{aug}'
    label = AUG_LABELS.get(aug, aug)
    logger.header(f'{label} copies in dev | {cohort} | {base}')
    logger.print(format_table(table))
    written = write_comparison(table, directory, stem)
    png = write_png(table, directory, stem, title=f'{run_name} | {cohort} | test | {base} + {label} copies in dev')
    return written + ([png] if png else [])


def _condition_points(rows: List[dict], aug: str) -> List[dict]:
    clean = [row for row in rows if row['aug'] == NONE]
    points = sorted((row for row in rows if row['aug'] == aug), key=lambda row: row['level'])
    return clean + points if points else []


def _draw_trend(plt, curves: Dict[str, List[dict]], augs: List[str], levels: List[int], metrics: List[str],
                title: str):
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(1, len(metrics), figsize=(5.6 * len(metrics), 4.6), sharex=True, squeeze=False)
    axes = axes[0]
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for position, (encoder, rows) in enumerate(curves.items()):
        colour = colours[position % len(colours)]
        points = _condition_points(rows, augs[0])
        if not points:
            continue
        x = [row['level'] for row in points]
        for axis, metric in zip(axes, metrics):
            mean = [row[f'{metric}_mean'] for row in points]
            sd = [row[f'{metric}_sd'] for row in points]
            axis.plot(x, mean, color=colour, marker=TREND_MARKERS[0], markersize=4)
            axis.fill_between(x, [m - s for m, s in zip(mean, sd)], [m + s for m, s in zip(mean, sd)],
                              color=colour, alpha=0.15, linewidth=0)

    for axis, metric in zip(axes, metrics):
        axis.set(title=METRIC_LABELS.get(metric, metric), xlabel=TREND_XLABEL, xticks=levels)

    handles = [Line2D([], [], color=colours[position % len(colours)], linewidth=2.5,
                      label=ENCODER_LABELS.get(encoder, encoder)) for position, encoder in enumerate(curves)]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def _draw_trend_grid(plt, curves: Dict[str, List[dict]], augs: List[str], levels: List[int], metrics: List[str],
                     title: str):
    """One row per encoder, one column per metric; colour + marker + line style encode the condition."""
    from matplotlib.lines import Line2D

    height = 3.0 * len(curves) + 1.0
    figure, axes = plt.subplots(len(curves), len(metrics), figsize=(4.8 * len(metrics), height),
                                sharex=True, squeeze=False)

    def style(index):
        return dict(
            color=TREND_CONDITION_COLOURS[index % len(TREND_CONDITION_COLOURS)],
            linestyle=TREND_LINESTYLES[index % len(TREND_LINESTYLES)],
            marker=TREND_MARKERS[index % len(TREND_MARKERS)]
        )

    for row_axes, (encoder, rows) in zip(axes, curves.items()):
        clean = {row['aug']: row for row in rows}.get(NONE)
        for axis, metric in zip(row_axes, metrics):
            if clean:
                axis.axhline(clean[f'{metric}_mean'], color='0.55', linestyle=':', linewidth=1.2, zorder=1)
            for index, aug in enumerate(augs):
                points = _condition_points(rows, aug)
                if points:
                    axis.plot(
                        [row['level'] for row in points], [row[f'{metric}_mean'] for row in points],
                        linewidth=2, markersize=6, markeredgecolor='white', markeredgewidth=0.8,
                        zorder=2 + index, **style(index)
                    )
            axis.set_xticks(levels)
        row_axes[0].set_ylabel(ENCODER_LABELS.get(encoder, encoder), fontweight='bold')

    for axis, metric in zip(axes[0], metrics):
        axis.set_title(METRIC_LABELS.get(metric, metric))
    for axis in axes[-1]:
        axis.set_xlabel(TREND_XLABEL)

    handles = [Line2D([], [], linewidth=2, markersize=6, label=AUG_LABELS.get(aug, aug), **style(index))
               for index, aug in enumerate(augs)]
    handles.append(Line2D([], [], color='0.55', linestyle=':', linewidth=1.2, label=f'{AUG_LABELS[NONE]} (0%)'))
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.6 / height, 1, 1))
    return figure


def write_aug_trends(
        cohort: str,
        encoders: List[str],
        base: str,
        run_name: str,
        augs: List[str],
        levels: List[int],
        metrics: Optional[List[str]] = None,
        name: Optional[str] = None
) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning('matplotlib is not installed, skipping the trend plot (pip install matplotlib)')
        return None

    metrics = _resolve_metrics(metrics, test=True)
    levels = sorted({0, *levels})
    curves = {encoder: aug_rows(cohort, encoder, base, run_name, augs, levels) for encoder in encoders}
    curves = {encoder: rows for encoder, rows in curves.items() if rows}
    if not curves:
        raise FileNotFoundError(f'No augmented-copy test reports for {cohort} / {base}; run aug-eval first')

    _apply_style(plt)
    draw = _draw_trend if len(augs) == 1 else _draw_trend_grid
    title = AUG_LABELS.get(augs[0], augs[0]) if len(augs) == 1 else 'all conditions'
    spread_note = 'mean ± sd over folds' if len(augs) == 1 else 'mean over folds'
    figure = draw(
        plt, curves, augs, levels, metrics,
        f'{run_name} | {cohort} | test | {base} + {title} ({spread_note})'
    )

    directory = isolated(reports_dir(cohort=cohort))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{run_name}_aug_{base}_{name or "_".join(augs)}_trend.png'
    figure.savefig(path, dpi=config.get('plotting.dpi', 300), facecolor='white')
    plt.close(figure)
    return path
