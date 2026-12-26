import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from training.comparison import (
    ENCODER_LABELS, METRIC_LABELS, MISSING, SPLIT_LABELS, SPLIT_ORDER, ComparisonTable, _cell, format_table,
    write_comparison, write_png,
)
from training.curves import _apply_style
from training.mil_mlp.augmented import SUMMARY_METRICS, TREND_MARKERS, fold_stats, read_test_report
from training.mil_mlp.cross_cohort import COHORT, SCOPES, TEST, cross_dir, scope_split
from training.mil_mlp.evaluation import TEST_METRICS
from training.results import reports_dir
from utils.config import config
from utils.logger import logger

SIDES = ('internal', COHORT, TEST)
SIDE_LABELS = {'internal': 'Internal (own test set)', COHORT: 'External (whole cohort)', TEST: 'External (test set)'}
SIDE_LINESTYLES = {'internal': '-', COHORT: '--'}
LADDER_COLUMNS = ('Internal', 'External cohort', 'External test', 'Gap')
LADDER_CORNER = 'Trained on'
OWN = 'own'


def ladder_order(splits: Sequence[str]) -> List[str]:
    return sorted(splits, key=lambda split: (SPLIT_ORDER.index(split) if split in SPLIT_ORDER else len(SPLIT_ORDER),
                                             split))


def _sides(row: dict, side: str, report: Optional[Dict[str, dict]]):
    stats = fold_stats(report) if report else {}
    row[f'n_{side}'] = stats.get('n_test', '')
    for metric in TEST_METRICS:
        for stat in ('mean', 'sd', 'ensemble'):
            row[f'{side}_{metric}_{stat}'] = stats.get(f'{metric}_{stat}', '')


def ladder_rows(
        source: str,
        target: str,
        encoder: str,
        run_name: str,
        target_split: str,
        splits: Sequence[str]
) -> List[dict]:
    directory = cross_dir(source, target, encoder)
    rows = []
    for split in ladder_order(splits):
        external = {scope: read_test_report(directory / f'{run_name}_test_{scope_split(split, scope)}.csv')
                    for scope in SCOPES}
        if not any(external.values()):
            continue
        row = {'source': source, 'target': target, 'split': split}
        _sides(row, 'internal', read_test_report(reports_dir(cohort=source, encoder=encoder) / f'{run_name}_test_{split}.csv'))
        for scope in SCOPES:
            _sides(row, scope, external[scope])
        for metric in TEST_METRICS:
            internal, cohort = row[f'internal_{metric}_mean'], row[f'{COHORT}_{metric}_mean']
            row[f'{metric}_gap'] = round(internal - cohort, 6) if internal != '' and cohort != '' else ''
        rows.append(row)

    own = read_test_report(reports_dir(cohort=target, encoder=encoder) / f'{run_name}_test_{target_split}.csv')
    if rows and own:
        row = {'source': target, 'target': target, 'split': OWN}
        for side in SIDES:
            _sides(row, side, own if side == TEST else None)
        row.update({f'{metric}_gap': '' for metric in TEST_METRICS})
        rows.append(row)
    return rows


def write_ladder_summary(rows: List[dict], source: str, target: str, encoder: str, run_name: str) -> Path:
    path = cross_dir(source, target, encoder) / f'{run_name}_ladder.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def _label(split: str, target: str) -> str:
    return f'{target} own models' if split == OWN else SPLIT_LABELS.get(split, split)


def print_ladder_summary(rows: List[dict], source: str, target: str):
    logger.section(f'{source} models: own test set (internal) vs {target} (external), mean over folds')
    for row in rows:
        cells = '   '.join(
            f'{metric} ' + '  '.join(f'{side} {row[f"{side}_{metric}_mean"]:.4f}' for side in SIDES
                                     if row[f'{side}_{metric}_mean'] != '')
            for metric in SUMMARY_METRICS)
        logger.result(_label(row['split'], target), cells)


def ladder_curves(
        source: str,
        target: str,
        encoders: List[str],
        run_name: str,
        target_split: str,
        splits: Sequence[str]
) -> Dict[str, List[dict]]:
    curves = {encoder: ladder_rows(source, target, encoder, run_name, target_split, splits) for encoder in encoders}
    curves = {encoder: rows for encoder, rows in curves.items() if rows}
    if not curves:
        raise FileNotFoundError(f'No cross-cohort reports for {source} on {target}; run cross-eval first')
    return curves


def _ladder_cells(row: Optional[dict], metric: str, digits: int) -> List[str]:
    if row is None:
        return [MISSING] * len(LADDER_COLUMNS)
    cells = [MISSING if row[f'{side}_{metric}_mean'] == ''
             else _cell(row[f'{side}_{metric}_mean'], row[f'{side}_{metric}_sd'], digits)[0] for side in SIDES]
    gap = row[f'{metric}_gap']
    return cells + [MISSING if gap == '' else f'{gap:+.{digits}f}']


def ladder_table(curves: Dict[str, List[dict]], target: str, metric: str, digits: int = 4) -> ComparisonTable:
    """One row per source split, per encoder internal, external cohort and test mean ± sd and internal - cohort."""
    columns = {encoder: {row['split']: row for row in rows} for encoder, rows in curves.items()}
    splits = ladder_order({split for rows in columns.values() for split in rows if split != OWN})
    splits += [OWN] * any(OWN in rows for rows in columns.values())

    top = [LADDER_CORNER] + [label for encoder in columns
                             for label in [ENCODER_LABELS.get(encoder, encoder)] + [''] * (len(LADDER_COLUMNS) - 1)]
    second = [''] + [label for _ in columns for label in LADDER_COLUMNS]
    table = ComparisonTable(rows=[top, second], bold=[[True] * len(top), [True] * len(top)],
                            encoders=list(columns), metrics=list(LADDER_COLUMNS))
    for split in splits:
        row = [_label(split, target)] + [cell for encoder in columns
                                         for cell in _ladder_cells(columns[encoder].get(split), metric, digits)]
        table.rows.append(row)
        table.bold.append([False] * len(row))
    return table


def write_ladder_table(table: ComparisonTable, source: str, target: str, run_name: str, metric: str) -> List[Path]:
    directory = cross_dir(source, target)
    stem = f'{run_name}_ladder_{metric}'
    label = METRIC_LABELS.get(metric, metric)
    logger.header(f'{source} models on {target} | {label}')
    logger.print(format_table(table))
    written = write_comparison(table, directory, stem)
    png = write_png(table, directory, stem, title=f'{run_name} | {source} models on {target} | test {label} | '
                                                  f'mean ± sd over folds, gap = internal - external cohort')
    return written + ([png] if png else [])


def _draw_ladder(plt, curves: Dict[str, List[dict]], metrics: List[str], title: str):
    """One panel per metric, the source splits on x; colour encodes the encoder, line style internal vs external."""
    from matplotlib.lines import Line2D

    splits = ladder_order({row['split'] for rows in curves.values() for row in rows if row['split'] != OWN})
    figure, axes = plt.subplots(1, len(metrics), figsize=(5.6 * len(metrics), 4.8), squeeze=False)
    axes = axes[0]
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for position, (encoder, rows) in enumerate(curves.items()):
        colour = colours[position % len(colours)]
        by_split = {row['split']: row for row in rows}
        for axis, metric in zip(axes, metrics):
            for side, linestyle in SIDE_LINESTYLES.items():
                kept = [(x, by_split[split]) for x, split in enumerate(splits)
                        if split in by_split and by_split[split][f'{side}_{metric}_mean'] != '']
                if not kept:
                    continue
                x = [point for point, _ in kept]
                mean = [row[f'{side}_{metric}_mean'] for _, row in kept]
                sd = [row[f'{side}_{metric}_sd'] for _, row in kept]
                axis.errorbar(x, mean, yerr=sd, color=colour, linestyle=linestyle, marker=TREND_MARKERS[0],
                              markersize=5, capsize=3, linewidth=2)

    for axis, metric in zip(axes, metrics):
        axis.set(title=METRIC_LABELS.get(metric, metric), xlabel='Training split',
                 xticks=range(len(splits)), xticklabels=[SPLIT_LABELS.get(split, split) for split in splits])

    handles = [Line2D([], [], color=colours[position % len(colours)], linewidth=2.5,
                      label=ENCODER_LABELS.get(encoder, encoder)) for position, encoder in enumerate(curves)]
    handles += [Line2D([], [], color='0.35', linestyle=linestyle, linewidth=2, label=SIDE_LABELS[side])
                for side, linestyle in SIDE_LINESTYLES.items()]
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    return figure


def write_ladder_plot(curves: Dict[str, List[dict]], source: str, target: str, run_name: str,
                      metrics: List[str]) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning('matplotlib is not installed, skipping the ladder plot (pip install matplotlib)')
        return None

    _apply_style(plt)
    figure = _draw_ladder(plt, curves, metrics, f'{run_name} | {source} models on {target} | (mean ± sd over folds)')
    directory = cross_dir(source, target)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{run_name}_ladder_trend.png'
    figure.savefig(path, dpi=config.get('plotting.dpi', 300), facecolor='white')
    plt.close(figure)
    return path
