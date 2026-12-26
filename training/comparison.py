import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from data.splits import LADDER
from training.results import (
    METRICS, RunResult, collect_runs, ladder_rows, reports_dir, runs_root, spread,
)
from utils.config import config
from utils.logger import logger

DEFAULT_METRICS = ('acc', 'auroc', 'f1')

METRIC_LABELS = {
    'acc': 'Accuracy',
    'auroc': 'AUROC',
    'f1': 'Macro F1-score',
    'balanced_acc': 'Balanced accuracy',
    'loss': 'Loss',
    'dice': 'Dice',
    'det_f1': 'F1-score',
    'ap': 'Average precision',
}

LOWER_IS_BETTER = ('loss',)
NOT_IN_TEST = ('loss',)
ENSEMBLE = 'ensemble'

ENCODER_LABELS = {
    'resnet50': 'ResNet50',
    'resnet50_trunc': 'ResNet50-trunc',
    'uni': 'UNI',
    'kimianet': 'KimiaNet',
}

SPLIT_LABELS = {f'{scheme.unit}-wise': f'{scheme.unit.capitalize()}-wise' for scheme in LADDER}
SPLIT_ORDER = tuple(f'{scheme.unit}-wise' for scheme in LADDER)

CORNER = 'Splitting method'
MISSING = '-'
PLUS_MINUS = '±'

BOLD, RESET = '\033[1m', '\033[0m'

CELL_PAD = 2.6
CHAR_WIDTH = 0.62
ROW_HEIGHT = 2.1


@dataclass
class ComparisonTable:
    rows: List[List[str]] = field(default_factory=list)
    bold: List[List[bool]] = field(default_factory=list)
    encoders: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=list)

    @property
    def body(self) -> List[List[str]]:
        return self.rows[2:]


def _resolve_metrics(metrics: Optional[Sequence[str]], test: bool = False) -> List[str]:
    chosen = list(metrics) if metrics else list(DEFAULT_METRICS)
    allowed = [m for m in METRICS if not (test and m in NOT_IN_TEST)]
    unknown = [m for m in chosen if m not in allowed]
    if unknown:
        raise ValueError(f'Unknown metric(s) {unknown}, pick from {allowed}')
    return chosen


def configured_encoders(cohort: Optional[str]) -> List[str]:
    configured = config.get('results.encoders', {}) or {}
    return list(configured.get(cohort, []) if cohort else [])


def discover_encoders(
        root: Optional[Path] = None,
        model_name: str = 'mil_mlp',
        cohort: Optional[str] = None
) -> List[str]:
    base = runs_root(root, model_name, cohort)
    if not base.is_dir():
        raise FileNotFoundError(f'No checkpoints at {base}')

    names = [path.name for path in base.iterdir()
             if path.is_dir() and any(path.glob('*/fold*'))]
    return _encoder_order(names)


def discover_test_encoders(
        out_dir: Optional[Path] = None,
        model_name: str = 'mil_mlp',
        cohort: Optional[str] = None
) -> List[str]:
    base = reports_dir(out_dir, cohort)
    if not base.is_dir():
        raise FileNotFoundError(f'No results at {base}')

    names = [path.name for path in base.iterdir()
             if path.is_dir() and any(path.glob(f'{model_name}_test_*.csv'))]
    return _encoder_order(names)


def _encoder_order(names: Sequence[str]) -> List[str]:
    known = list(ENCODER_LABELS)
    return sorted(names, key=lambda name: (known.index(name) if name in known else len(known), name))


def _cell(average: float, deviation: float, digits: int) -> tuple:
    return f'{average:.{digits}f} {PLUS_MINUS} {deviation:.{digits}f}', round(average, digits)


def _column(runs: Sequence[RunResult], metrics: Sequence[str], digits: int) -> Dict[str, Dict[str, tuple]]:
    column = {}
    for row in ladder_rows(runs):
        column[row['split']] = {
            metric: _cell(row[f'val_{metric}_mean'], row[f'val_{metric}_sd'], digits) for metric in metrics
        }
    return column


def _test_column(
        directory: Path,
        model_name: str,
        metrics: Sequence[str],
        digits: int
) -> Dict[str, Dict[str, tuple]]:
    column = {}
    for path in sorted(directory.glob(f'{model_name}_test_*.csv')):
        with open(path, encoding='utf-8', newline='') as handle:
            folds = [row for row in csv.DictReader(handle) if row['fold'] != ENSEMBLE]
        if not folds:
            continue
        column[folds[0]['split']] = {
            metric: _cell(*spread([float(row[f'test_{metric}']) for row in folds]), digits) for metric in metrics
        }
    return column


def _winners(values: Sequence[Optional[float]], metric: str) -> List[bool]:
    clean = [value for value in values if value is not None and value == value]
    if not clean:
        return [False] * len(values)
    best = min(clean) if metric in LOWER_IS_BETTER else max(clean)
    return [value is not None and value == best for value in values]


def comparison_table(
        model_name: str = 'mil_mlp',
        root: Optional[Path] = None,
        cohort: Optional[str] = None,
        encoders: Optional[Sequence[str]] = None,
        metrics: Optional[Sequence[str]] = None,
        digits: int = 4,
        test: bool = False,
        out_dir: Optional[Path] = None,
) -> ComparisonTable:
    metrics = _resolve_metrics(metrics, test)
    wanted = list(encoders) if encoders else configured_encoders(cohort) or (
        discover_test_encoders(out_dir, model_name, cohort) if test
        else discover_encoders(root, model_name, cohort))
    source = 'test results' if test else 'finished runs'

    columns: Dict[str, Dict[str, Dict[str, tuple]]] = {}
    for encoder in wanted:
        if test:
            column = _test_column(reports_dir(out_dir, cohort, encoder), model_name, metrics, digits)
        else:
            try:
                runs = collect_runs(root, model_name, cohort, encoder)
            except FileNotFoundError:
                runs = []
            column = _column(runs, metrics, digits) if runs else {}
        if not column:
            logger.warning(f'No {source} for encoder {encoder!r}, dropping its columns')
            continue
        columns[encoder] = column

    chosen = [encoder for encoder in wanted if encoder in columns]
    if not chosen:
        where = reports_dir(out_dir, cohort) if test else runs_root(root, model_name, cohort)
        raise FileNotFoundError(f'No encoder {source} under {where}')

    splits = [split for split in SPLIT_ORDER if any(split in column for column in columns.values())]
    splits += sorted({split for column in columns.values() for split in column} - set(SPLIT_ORDER))

    top = [CORNER] + [label for encoder in chosen
                      for label in [ENCODER_LABELS.get(encoder, encoder)] + [''] * (len(metrics) - 1)]
    second = [''] + [METRIC_LABELS.get(metric, metric) for _ in chosen for metric in metrics]

    table = ComparisonTable(
        rows=[top, second],
        bold=[[True] * len(top), [True] * len(top)],
        encoders=chosen, metrics=metrics
    )

    for split in splits:
        cells = {encoder: columns[encoder].get(split, {}) for encoder in chosen}
        best = {metric: _winners([cells[encoder].get(metric, (MISSING, None))[1] for encoder in chosen], metric)
                for metric in metrics}

        row, flags = [SPLIT_LABELS.get(split, split)], [False]
        for position, encoder in enumerate(chosen):
            for metric in metrics:
                row.append(cells[encoder].get(metric, (MISSING, None))[0])
                flags.append(best[metric][position])
        table.rows.append(row)
        table.bold.append(flags)

    return table


def _widths(rows: Sequence[Sequence[str]]) -> List[int]:
    return [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]


def format_table(table: ComparisonTable, colour: bool = True) -> str:
    widths = _widths(table.rows)
    lines, plain = [], []
    for row, flags in zip(table.rows, table.bold):
        cells = []
        for cell, width, is_best in zip(row, widths, flags):
            padded = cell.ljust(width)
            cells.append(f'{BOLD}{padded}{RESET}' if colour and is_best and cell else padded)
        lines.append('  '.join(cells).rstrip())
        plain.append('  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())

    rule = '-' * max(len(line) for line in plain)
    return '\n'.join([*lines[:2], rule, *lines[2:]])


def _markdown(table: ComparisonTable) -> str:
    def render(row, flags):
        cells = [f'**{cell}**' if is_best and cell else cell for cell, is_best in zip(row, flags)]
        return '| ' + ' | '.join(cells) + ' |'

    lines = [render(table.rows[0], table.bold[0]),
             '|' + '|'.join('---' for _ in table.rows[0]) + '|',
             render(table.rows[1], table.bold[1])]
    lines += [render(row, flags) for row, flags in zip(table.body, table.bold[2:])]
    return '\n'.join(lines) + '\n'


def write_comparison(
        table: ComparisonTable,
        directory: Path,
        model_name: str = 'mil_mlp'
) -> List[Path]:
    directory.mkdir(parents=True, exist_ok=True)

    csv_path = directory / f'{model_name}_comparison.csv'
    with open(csv_path, 'w', encoding='utf-8', newline='') as handle:
        csv.writer(handle, lineterminator='\n').writerows(table.rows)

    md_path = directory / f'{model_name}_comparison.md'
    md_path.write_text(_markdown(table), encoding='utf-8')
    return [csv_path, md_path]


def _column_edges(table: ComparisonTable) -> List[float]:
    labels = max(len(row[0]) for row in table.rows)
    body = max((len(cell) for row in table.rows[1:] for cell in row[1:]), default=len(MISSING))
    encoders = max((len(cell) for cell in table.rows[0][1:] if cell), default=0)
    cell = max(body, encoders / max(len(table.metrics), 1)) + CELL_PAD

    edges, position = [], 0.0
    for index in range(len(table.rows[0])):
        edges.append(position)
        position += (labels + CELL_PAD) if index == 0 else cell
    edges.append(position)
    return edges


def write_png(
        table: ComparisonTable,
        directory: Path,
        model_name: str = 'mil_mlp',
        title: Optional[str] = None
) -> Optional[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning('matplotlib is not installed, skipping the table PNG (pip install matplotlib)')
        return None

    rows, span = table.rows, len(table.metrics)
    edges = _column_edges(table)
    font = float(config.get('plotting.font_size', 11))

    width = edges[-1] * CHAR_WIDTH * font / 72
    height = (len(rows) + (1.6 if title else 0.4)) * ROW_HEIGHT * font / 72

    figure = plt.figure(figsize=(width, height))
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set(xlim=(0, edges[-1]), ylim=(0, len(rows) + (1.2 if title else 0.2)))
    axis.axis('off')

    top = len(rows) - 0.4
    centre = lambda index: (edges[index] + edges[index + 1]) / 2

    for offset, (row, flags) in enumerate(zip(rows, table.bold)):
        y = top - offset
        if offset >= 2 and offset % 2 == 1:
            axis.add_patch(plt.Rectangle((0, y - 0.5), edges[-1], 1.0, facecolor='0.94', edgecolor='none', zorder=0))
        for index, (cell, is_best) in enumerate(zip(row, flags)):
            if not cell:
                continue
            weight = 'bold' if is_best else 'normal'
            if index == 0:
                axis.text(edges[0] + CELL_PAD / 2, y, cell, ha='left', va='center',
                          fontsize=font, fontweight=weight, zorder=2)
            elif offset == 0:
                axis.text((edges[index] + edges[index + span]) / 2, y, cell,
                          ha='center', va='center', fontsize=font, fontweight=weight, zorder=2)
                axis.plot([edges[index] + 0.4, edges[index + span] - 0.4], [y - 0.42, y - 0.42],
                          color='0.35', linewidth=0.8, zorder=2)
            else:
                axis.text(centre(index), y, cell, ha='center', va='center',
                          fontsize=font, fontweight=weight, zorder=2)

    for y in (top + 0.5, top - 1.5, top - len(rows) + 0.5):
        axis.plot([0, edges[-1]], [y, y], color='0.15', linewidth=1.4, zorder=3)

    if title:
        axis.text(0, len(rows) + 0.5, title, ha='left', va='center', fontsize=font * 1.15, fontweight='bold')

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{model_name}_comparison.png'
    figure.savefig(path, dpi=config.get('plotting.dpi', 300), bbox_inches='tight', facecolor='white')
    plt.close(figure)
    return path


def compare(
        model_name: str = 'mil_mlp',
        root: Optional[Path] = None,
        out_dir: Optional[Path] = None,
        cohort: Optional[str] = None,
        encoders: Optional[Sequence[str]] = None,
        metrics: Optional[Sequence[str]] = None,
        digits: int = 4,
        test: bool = False,
) -> ComparisonTable:
    table = comparison_table(model_name, root, cohort, encoders, metrics, digits, test, out_dir)
    stem = f'{model_name}_test' if test else model_name
    title = ' | '.join([model_name, *([cohort] if cohort else []), *(['test'] if test else [])])

    logger.header(f'Encoder comparison | {title if cohort else f"{model_name} | all"}')
    logger.print(format_table(table))

    directory = reports_dir(out_dir, cohort)
    written = write_comparison(table, directory, stem)
    png = write_png(table, directory, stem, title=title)
    for path in written + ([png] if png else []):
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)
    return table
