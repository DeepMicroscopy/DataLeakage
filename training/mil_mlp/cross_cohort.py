from pathlib import Path
from typing import Dict, List, Optional, Sequence

from data.pipelines import MILSpec, bag_index, pooled_bags, test_loader
from data.splits import aug_grid, load_split
from preprocessing.features.augment import NONE
from training.comparison import (
    ENCODER_LABELS, METRIC_LABELS, MISSING, ComparisonTable, _cell, format_table, write_comparison, write_png,
)
from training.curves import _apply_style
from training.mil_mlp.augmented import (
    AUG_CORNER, AUG_LABELS, SUMMARY_METRICS, TREND_CONDITION_COLOURS, TREND_MARKERS, TREND_XLABEL, _aug_label,
    _condition_points, aug_rows,
)
from training.mil_mlp.evaluation import BEST_CKPT, TEST_METRICS, predict_folds
from training.mil_mlp.trainer import run_directory
from training.results import reports_dir
from training.utils import load_hyperparams
from utils.config import config
from utils.logger import logger
from utils.study import isolated

CLASS_ALIASES = {'LUSC': 'LSCC'}
CROSS_SUBDIR = 'cross'
COHORT, TEST = 'cohort', 'test'
SCOPES = (COHORT, TEST)
STUDY_SUFFIXES = {COHORT: f'__{COHORT}', TEST: ''}
SIDES = ('internal', COHORT, TEST)
SIDE_LABELS = {'internal': 'Internal (own test set)', COHORT: 'External (whole cohort)', TEST: 'External (test set)'}
SIDE_LINESTYLES = {'internal': '-', COHORT: '--'}
CROSS_COLUMNS = ('Internal', 'External cohort', 'External test', 'Internal gain', 'Cohort gain', 'Test gain')


def cohort_slug(cohort: str) -> str:
    return cohort.replace('/', '-')


def scope_split(split: str, scope: str) -> str:
    return f'{split}__{scope}'


def cross_dir(source: str, target: str, encoder: Optional[str] = None) -> Path:
    return reports_dir(cohort=target, encoder=encoder) / CROSS_SUBDIR / cohort_slug(source)


def class_order(source_classes: Sequence[str], target_classes: Sequence[str]) -> List[int]:
    names = [CLASS_ALIASES.get(name, name) for name in source_classes]
    missing = [name for name in target_classes if CLASS_ALIASES.get(name, name) not in names]
    if missing:
        raise ValueError(f'No source class matches target class(es) {missing}: source {list(source_classes)}, '
                         f'target {list(target_classes)}. Extend CLASS_ALIASES')
    return [names.index(CLASS_ALIASES.get(name, name)) for name in target_classes]


def target_bags(target: str, encoder: str, split: str, pooled: bool = True):
    spec = MILSpec.from_config(cohort=target, encoder=encoder, split=split)
    index = bag_index(spec)
    return index, spec, pooled_bags(index, spec) if pooled else None


def target_loaders(target: str, encoder: str, split: str, pooled: bool = True):
    index, spec, means = target_bags(target, encoder, split, pooled)
    return index, {COHORT: test_loader(index, spec, pooled=means, bags=index.bags),
                   TEST: test_loader(index, spec, pooled=means)}


def source_checkpoints(run_name: str, source: str, encoder: str, split: str) -> Optional[List[Path]]:
    folds = load_split(source, split).spec.k_folds
    checkpoints = [run_directory(run_name, source, encoder, split, fold) / BEST_CKPT for fold in range(folds)]
    missing = [path for path in checkpoints if not path.is_file()]
    if missing:
        logger.warning(f'Skipping {split}: {len(missing)} of {folds} fold checkpoint(s) missing, e.g. {missing[0]}')
        return None
    return checkpoints


def cross_evaluate(index, loader, checkpoints: List[Path]):
    hyperparams = load_hyperparams(checkpoints[0].parent)
    if hyperparams['embed_dim'] != index.embed_dim:
        raise ValueError(f'{checkpoints[0].parent}: embed_dim {hyperparams["embed_dim"]} != target {index.embed_dim}')
    return predict_folds(index, loader, checkpoints, class_order(hyperparams['classes'], index.classes))


def cross_rows(
        source: str,
        target: str,
        encoder: str,
        base: str,
        run_name: str,
        augs: List[str],
        levels: List[int]
) -> List[dict]:
    directory = cross_dir(source, target, encoder)
    reports = {'internal': aug_rows(source, encoder, base, run_name, augs, levels)}
    reports.update(
        {
            scope: aug_rows(source, encoder, base, run_name, augs, levels, directory, STUDY_SUFFIXES[scope])
            for scope in SCOPES
        }
    )
    reports = {side: {(row['aug'], row['level']): row for row in rows} for side, rows in reports.items()}
    clean = {side: reports[side].get((NONE, 0)) for side in SIDES}

    rows = []
    for key in aug_grid(augs, levels):
        if not any(key in reports[scope] for scope in SCOPES):
            continue
        sides = {side: reports[side].get(key) for side in SIDES}
        first = next(row for row in sides.values() if row)
        merged = {
            'source': source, 'target': target, 'base': base, 'aug': key[0], 'level': key[1],
            'split': first['split'], 'folds': first['folds'],
            **{f'n_{side}': (sides[side] or {}).get('n_test', '') for side in SIDES}
        }
        for metric in TEST_METRICS:
            for side in SIDES:
                values, reference = sides[side], clean[side]
                merged[f'{side}_{metric}_mean'] = values[f'{metric}_mean'] if values else ''
                merged[f'{side}_{metric}_sd'] = values[f'{metric}_sd'] if values else ''
                merged[f'{side}_{metric}_gain'] = (
                    round(values[f'{metric}_mean'] - reference[f'{metric}_mean'], 6) if values and reference else '')
        rows.append(merged)
    return rows


def _side(row: dict, side: str, metric: str) -> str:
    mean, gain = row[f'{side}_{metric}_mean'], row[f'{side}_{metric}_gain']
    if mean == '':
        return f'{side} -'
    return f'{side} {mean:.4f}' + (f' ({gain:+.4f})' if gain != '' else '')


def print_cross_summary(rows: List[dict], source: str, target: str, base: str):
    logger.section(
        f'{source} {base} models: own test set (internal) vs {target} whole cohort and test set (external), mean over folds (gain over clean)'
    )
    for row in rows:
        cells = '   '.join(
            f'{metric} ' + '  '.join(_side(row, side, metric) for side in SIDES)
            for metric in SUMMARY_METRICS
        )
        logger.result(f"{row['aug']:<8} {row['level']:>3}%", cells)


def _cross_cells(row: Optional[dict], metric: str, digits: int) -> List[str]:
    if row is None:
        return [MISSING] * len(CROSS_COLUMNS)
    values = [
        MISSING if row[f'{side}_{metric}_mean'] == ''
        else _cell(row[f'{side}_{metric}_mean'], row[f'{side}_{metric}_sd'], digits)[0] for side in SIDES
    ]
    gains = [
        MISSING if row[f'{side}_{metric}_gain'] == '' else f"{row[f'{side}_{metric}_gain']:+.{digits}f}"
        for side in SIDES
    ]
    return values + gains


def cross_curves(
        source: str,
        target: str,
        encoders: List[str],
        base: str,
        run_name: str,
        augs: List[str],
        levels: List[int]
) -> Dict[str, List[dict]]:
    curves = {encoder: cross_rows(source, target, encoder, base, run_name, augs, levels) for encoder in encoders}
    curves = {encoder: rows for encoder, rows in curves.items() if rows}
    if not curves:
        raise FileNotFoundError(
            f'No cross-cohort reports for {source} / {base} on {target}; run aug-cross / synthetic-cross first'
        )
    return curves


def cross_table(curves: Dict[str, List[dict]], augs: List[str], metric: str, digits: int = 4) -> ComparisonTable:
    columns = {encoder: {(row['aug'], row['level']): row for row in rows} for encoder, rows in curves.items()}
    keys = {key for rows in columns.values() for key in rows}
    grid = sorted(keys, key=lambda key: (key[0] != NONE, augs.index(key[0]) if key[0] in augs else -1, key[1]))

    top = [AUG_CORNER] + [
        label for encoder in columns for label in
        [ENCODER_LABELS.get(encoder, encoder)] + [''] * (len(CROSS_COLUMNS) - 1)
    ]
    second = [''] + [label for _ in columns for label in CROSS_COLUMNS]
    table = ComparisonTable(rows=[top, second], bold=[[True] * len(top), [True] * len(top)],
                            encoders=list(columns), metrics=list(CROSS_COLUMNS))
    for key in grid:
        row = [_aug_label(*key)] + [
            cell for encoder in columns
            for cell in _cross_cells(columns[encoder].get(key), metric, digits)
        ]
        table.rows.append(row)
        table.bold.append([False] * len(row))
    return table


def write_cross_table(
        table: ComparisonTable,
        source: str,
        target: str,
        base: str,
        run_name: str,
        metric: str
) -> List[Path]:
    directory = isolated(cross_dir(source, target))
    stem = f'{run_name}_cross_{base}_{metric}'
    label = METRIC_LABELS.get(metric, metric)
    logger.header(f'{source} ({base}) models on {target} | {label}')
    logger.print(format_table(table))
    written = write_comparison(table, directory, stem)
    png = write_png(table, directory, stem,
                    title=f'{run_name} | {source} ({base}) on {target} | test {label} | mean ± sd over folds, Δ over clean')
    return written + ([png] if png else [])


def _points(rows: List[dict], side: str, metric: str):
    kept = [row for row in rows if row[f'{side}_{metric}_mean'] != '']
    return (
        [row['level'] for row in kept], [row[f'{side}_{metric}_mean'] for row in kept],
        [row[f'{side}_{metric}_sd'] for row in kept], [row[f'{side}_{metric}_gain'] for row in kept]
    )


def _side_handles(Line2D) -> list:
    return [
        Line2D([], [], color='0.35', linestyle=SIDE_LINESTYLES[side], linewidth=2, label=SIDE_LABELS[side])
        for side in SIDE_LINESTYLES
    ]


def _draw_cross_trend(
        plt,
        curves: Dict[str, List[dict]],
        aug: str,
        levels: List[int],
        metrics: List[str],
        title: str
):
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(1, len(metrics), figsize=(5.6 * len(metrics), 4.8), sharex=True, squeeze=False)
    axes = axes[0]
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for position, (encoder, rows) in enumerate(curves.items()):
        colour = colours[position % len(colours)]
        points = _condition_points(rows, aug)
        for axis, metric in zip(axes, metrics):
            for side in SIDE_LINESTYLES:
                x, mean, sd, _ = _points(points, side, metric)
                axis.plot(x, mean, color=colour, linestyle=SIDE_LINESTYLES[side], marker=TREND_MARKERS[0],
                          markersize=4)
                axis.fill_between(
                    x,
                    [m - s for m, s in zip(mean, sd)],
                    [m + s for m, s in zip(mean, sd)],
                    color=colour,
                    alpha=0.12, linewidth=0
                )

    for axis, metric in zip(axes, metrics):
        axis.set(title=METRIC_LABELS.get(metric, metric), xlabel=TREND_XLABEL, xticks=levels)

    handles = [
        Line2D(
            [], [],
            color=colours[position % len(colours)],
            linewidth=2.5,
            label=ENCODER_LABELS.get(encoder, encoder)
        )
        for position, encoder in enumerate(curves)
    ]
    figure.legend(handles=handles + _side_handles(Line2D), loc='lower center', ncol=len(handles) + 2, frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def _draw_cross_gains(
        plt,
        curves: Dict[str, List[dict]],
        augs: List[str],
        levels: List[int],
        metrics: List[str],
        title: str
):
    from matplotlib.lines import Line2D

    height = 3.0 * len(curves) + 1.0
    figure, axes = plt.subplots(len(curves), len(metrics), figsize=(4.8 * len(metrics), height),
                                sharex=True, squeeze=False)
    colour = lambda index: TREND_CONDITION_COLOURS[index % len(TREND_CONDITION_COLOURS)]
    marker = lambda index: TREND_MARKERS[index % len(TREND_MARKERS)]

    for row_axes, (encoder, rows) in zip(axes, curves.items()):
        for axis, metric in zip(row_axes, metrics):
            axis.axhline(0, color='0.55', linestyle=':', linewidth=1.2, zorder=1)
            for index, aug in enumerate(augs):
                for side in SIDE_LINESTYLES:
                    x, _, _, gain = _points(_condition_points(rows, aug), side, metric)
                    kept = [(level, value) for level, value in zip(x, gain) if value != '']
                    if kept:
                        axis.plot(*zip(*kept), color=colour(index), marker=marker(index),
                                  linestyle=SIDE_LINESTYLES[side], linewidth=2, markersize=5,
                                  markeredgecolor='white', markeredgewidth=0.8, zorder=2 + index)
            axis.set_xticks(levels)
        row_axes[0].set_ylabel(ENCODER_LABELS.get(encoder, encoder), fontweight='bold')

    for axis, metric in zip(axes[0], metrics):
        axis.set_title(f'Δ {METRIC_LABELS.get(metric, metric)} over clean')
    for axis in axes[-1]:
        axis.set_xlabel(TREND_XLABEL)

    handles = [Line2D([], [], color=colour(index), marker=marker(index), linewidth=2, markersize=6,
                      label=AUG_LABELS.get(aug, aug)) for index, aug in enumerate(augs)]
    entries = handles + _side_handles(Line2D)
    figure.legend(handles=entries, loc='lower center', ncol=-(-len(entries) // 2), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 1.0 / height, 1, 1))
    return figure


def write_cross_trends(
        curves: Dict[str, List[dict]],
        source: str,
        target: str,
        base: str,
        run_name: str,
        augs: List[str],
        levels: List[int],
        metrics: List[str]
) -> List[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning('matplotlib is not installed, skipping the cross-cohort plots (pip install matplotlib)')
        return []

    _apply_style(plt)
    directory = isolated(cross_dir(source, target))
    directory.mkdir(parents=True, exist_ok=True)
    heading = f'{run_name} | {source} ({base}) on {target} | test'
    figures = [
        (
            _draw_cross_trend(
                plt, curves, aug, levels, metrics,
                f'{heading} | {AUG_LABELS.get(aug, aug)} (mean ± sd over folds)'
            ),
            f'{run_name}_cross_{base}_{aug}_trend.png'
        ) for aug in augs
    ]
    figures.append((
        _draw_cross_gains(
            plt, curves, augs, levels, metrics,
            f'{heading} | all conditions (mean over folds)'
        ),
        f'{run_name}_cross_{base}_all_gain.png'
    ))

    paths = []
    for figure, name in figures:
        path = directory / name
        figure.savefig(path, dpi=config.get('plotting.dpi', 300), facecolor='white')
        plt.close(figure)
        paths.append(path)
    return paths
