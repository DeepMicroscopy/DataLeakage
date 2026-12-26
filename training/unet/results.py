import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES
from training.curves import write_curves
from training.results import (
    HYPERPARAMS_JSON, best_epoch_index, read_history, reports_dir, run_tag, runs_root, spread,
)
from training.unet.metrics import class_key
from utils.config import config
from utils.logger import logger

MODEL_BLOCK = 'scc_unet'
MANIFEST_JSON = 'manifest.json'

CLASS_PREFIX = 'val_dice_'
CLASS_NAMES = tuple(name for index, name in sorted(INDEX_NAMES.items()) if index != BACKGROUND)
CLASS_FIELDS = ('split', 'class', 'folds_scored', 'dice_mean', 'dice_sd')

METRICS = ('dice', 'iou', 'pixel_acc', 'loss')
LADDER_ORDER = {'tile-wise': 0, 'slide-wise': 1, 'sample-wise': 2, 'scanner-wise': 3}

PANELS = (('val_dice', 'Validation Dice'),
          ('val_iou', 'Validation IoU'))

STAT_KEYS = ('bags', 'slides', 'samples', 'scanners')
MANIFEST_KEYS = ('bags', 'slides', 'samples', 'test_bags')

FOLD_FIELDS = (
    'split', 'fold', 'epochs', 'best_epoch', 'monitor', *(f'val_{m}' for m in METRICS),
    *(f'train_{k}' for k in STAT_KEYS), *(f'val_{k}' for k in STAT_KEYS),
    'val_scanners_held', 'shared_samples',
)

LADDER_FIELDS = (
    'split', 'folds', *(f'val_{m}_mean' for m in METRICS), *(f'val_{m}_sd' for m in METRICS),
    *MANIFEST_KEYS, 'shared_samples', 'test_scanner',
)

TEST_METRICS = ('dice', 'iou', 'pixel_acc')
TEST_LADDER_FIELDS = ('split', 'folds', *(f'test_{m}' for m in TEST_METRICS))


@dataclass
class SegmentationRun:
    split: str
    fold: int
    epochs: int
    best_epoch: int
    monitor: str
    metrics: Dict[str, float]
    stats: Dict[str, dict] = field(default_factory=dict)
    history: Dict[str, list] = field(default_factory=dict)
    class_dice: Dict[str, float] = field(default_factory=dict)

    @property
    def order(self) -> tuple:
        return (LADDER_ORDER.get(self.split, len(LADDER_ORDER)), self.split, self.fold)


def _policy(hyperparams: dict) -> tuple:
    saved = hyperparams.get('checkpointing', {})
    monitor = saved.get('monitor') or config.get(f'{MODEL_BLOCK}.checkpointing.monitor', 'dice')
    mode = saved.get('mode') or config.get(f'{MODEL_BLOCK}.checkpointing.mode', 'max')

    enabled = hyperparams.get('early_stopping_enabled', config.get(f'{MODEL_BLOCK}.early_stopping.enabled', True))
    warmup = hyperparams.get('early_stopping_warmup', config.get(f'{MODEL_BLOCK}.early_stopping.warmup_epochs', 0))

    return monitor, mode, (warmup if enabled else 0)


def load_run(run: Path) -> Optional[SegmentationRun]:
    history = read_history(run)
    if not history or not history.get('val_loss'):
        return None

    hyperparams = {}
    path = run / HYPERPARAMS_JSON
    if path.is_file():
        hyperparams = json.loads(path.read_text(encoding='utf-8'))

    monitor, mode, warmup = _policy(hyperparams)
    best = best_epoch_index(history, monitor, mode, warmup)

    return SegmentationRun(
        split=hyperparams.get('split', run.parent.name),
        fold=int(hyperparams.get('fold', run.name.replace('fold', '') or 0)),
        epochs=len(history['val_loss']),
        best_epoch=best + 1,
        monitor=monitor,
        metrics={m: history[f'val_{m}'][best] for m in METRICS if f'val_{m}' in history},
        stats=hyperparams.get('fold_stats', {}),
        history=history,
        class_dice=_class_dice(history, best),
    )


def _class_dice(history: dict, best: int) -> Dict[str, float]:
    out = {}
    for name in CLASS_NAMES:
        values = history.get(f'{CLASS_PREFIX}{class_key(name)}') or []
        if best < len(values):
            out[name] = values[best]
    return out


EPOCH_LINE = re.compile(r'^Epoch (\d+)/\d+ \(')
RUN_LINE = re.compile(r'^Checkpoint dir\s+:\s*(?P<path>\S.*?)\s*$')
CLASS_LINE = re.compile(
    r'^(?P<name>\S[^\d]*?)\s{2,}(?P<dice>n/a|[\d.]+)\s+(?P<iou>n/a|[\d.]+)\s+(?P<pixels>[\d,]+)')


def read_log_tables(path: Path) -> Tuple[Optional[Tuple[str, int]], Dict[int, Dict[str, float]]]:
    run, epoch, tables = None, None, {}

    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        identity = RUN_LINE.match(line)
        if identity:
            parts = Path(identity.group('path').replace('\\', '/')).parts
            if len(parts) >= 2 and parts[-1].startswith('fold'):
                run = (parts[-2], int(parts[-1][4:] or 0))
            continue

        marker = EPOCH_LINE.match(line)
        if marker:
            epoch = int(marker.group(1))
            continue

        entry = CLASS_LINE.match(line)
        if entry and epoch is not None:
            name = entry.group('name').strip()
            if name in CLASS_NAMES and entry.group('dice') != 'n/a':
                tables.setdefault(epoch, {})[name] = float(entry.group('dice'))

    return run, tables


def attach_class_dice(runs: Sequence[SegmentationRun], logs: Optional[Path]):
    if not logs:
        return

    directory = Path(logs)
    if not directory.is_dir():
        logger.warning(f'No class logs at {directory}')
        return

    parsed: Dict[Tuple[str, int], Dict[int, Dict[str, float]]] = {}
    for path in sorted(directory.glob('*.out')) + sorted(directory.glob('*.log')):
        run, tables = read_log_tables(path)
        if run and tables:
            parsed.setdefault(run, {}).update(tables)

    for run in runs:
        if run.class_dice:
            continue
        table = parsed.get((run.split, run.fold), {}).get(run.best_epoch)
        if table:
            run.class_dice = table


def collect_runs(
        root: Optional[Path] = None,
        model_name: Optional[str] = None,
        cohort: Optional[str] = None
) -> List[SegmentationRun]:
    base = runs_root(root, model_name, cohort)
    if not base.is_dir():
        raise FileNotFoundError(f'No checkpoints at {base}')

    runs = [load_run(path) for path in sorted(base.glob('*/fold*')) if path.is_dir()]
    return sorted([run for run in runs if run], key=lambda run: run.order)


def _counts(rows: Sequence[dict]) -> Dict[str, int]:
    return {
        'bags': len(rows),
        'slides': len({row['slide_key'] for row in rows}),
        'samples': len({row['sample_id'] for row in rows}),
        'scanners': len({row['scanner'] for row in rows}),
    }


def _fold_stats(train: Sequence[dict], val: Sequence[dict]) -> dict:
    train_samples = {row['sample_id'] for row in train}
    val_samples = {row['sample_id'] for row in val}
    return {
        'train': _counts(train),
        'val': _counts(val),
        'val_scanners_held': sorted({row['scanner'] for row in val}),
        'shared_samples': len(train_samples & val_samples),
    }


def split_stats(cohort: str, split: str, splits_root: Optional[Path] = None) -> Dict[int, dict]:
    from preprocessing.scc import load_split

    try:
        plan = load_split(cohort, split, splits_root)
    except (FileNotFoundError, KeyError, ValueError) as error:
        logger.warning(f'No fold stats for {split}: {error}')
        return {}

    return {fold: _fold_stats(train, val) for fold, train, val in plan.folds()}


def attach_stats(
        runs: Sequence[SegmentationRun],
        cohort: Optional[str],
        splits_root: Optional[Path] = None
):
    if not cohort:
        return

    cache: Dict[str, Dict[int, dict]] = {}
    for run in runs:
        if run.stats:
            continue
        if run.split not in cache:
            cache[run.split] = split_stats(cohort, run.split, splits_root)
        run.stats = cache[run.split].get(run.fold, {})


def split_manifest(cohort: str, split: str, splits_root: Optional[Path] = None) -> dict:
    base = Path(splits_root) if splits_root else config.data_splits_dir
    path = base / cohort / split / MANIFEST_JSON
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def ladder_rows(
        runs: Sequence[SegmentationRun],
        cohort: Optional[str] = None,
        splits_root: Optional[Path] = None
) -> List[dict]:
    by_split: Dict[str, List[SegmentationRun]] = {}
    for run in runs:
        by_split.setdefault(run.split, []).append(run)

    rows = []
    for split, group in sorted(by_split.items(), key=lambda item: LADDER_ORDER.get(item[0], len(LADDER_ORDER))):
        row = {'split': split, 'folds': len(group)}
        for metric in METRICS:
            average, deviation = spread([run.metrics.get(metric, float('nan')) for run in group])
            row[f'val_{metric}_mean'], row[f'val_{metric}_sd'] = average, deviation

        manifest = split_manifest(cohort, split, splits_root) if cohort else {}
        for key in MANIFEST_KEYS:
            row[key] = manifest.get(key, 0)

        shared = [run.stats.get('shared_samples') for run in group if run.stats]
        row['shared_samples'] = max([n for n in shared if n is not None], default='')
        row['test_scanner'] = (manifest.get('spec') or {}).get('held_out_scanner') or ''
        rows.append(row)
    return rows


def class_rows(runs: Sequence[SegmentationRun]) -> List[dict]:
    by_split: Dict[str, List[SegmentationRun]] = {}
    for run in runs:
        if run.class_dice:
            by_split.setdefault(run.split, []).append(run)

    rows = []
    for split, group in sorted(by_split.items(), key=lambda item: LADDER_ORDER.get(item[0], len(LADDER_ORDER))):
        for name in CLASS_NAMES:
            values = [run.class_dice[name] for run in group
                      if name in run.class_dice and run.class_dice[name] == run.class_dice[name]]
            average, deviation = spread(values)
            rows.append({
                'split': split,
                'class': name,
                'folds_scored': len(values),
                'dice_mean': average,
                'dice_sd': deviation
            })
    return rows


def write_class_report(rows: Sequence[dict], directory: Path, model_name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{model_name}_classes.csv'

    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=CLASS_FIELDS, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (round(value, 6) if isinstance(value, float) else value)
                             for key, value in row.items()})
    return path


def log_class_table(rows: Sequence[dict], splits: Sequence[str]):
    logger.subsection('Per class | validation Dice at the best epoch, (n) folds scoring it')
    logger.print(f'  {"class":<18}' + ''.join(f'{split:>18}' for split in splits))
    logger.print('  ' + '-' * (18 + 18 * len(splits)))

    by_key = {(row['split'], row['class']): row for row in rows}
    covered = {row['split'] for row in rows}
    for name in CLASS_NAMES:
        cells = []
        for split in splits:
            row = by_key.get((split, name))
            if split not in covered:
                cells.append(f'{"no log":>18}')
            elif not row or not row['folds_scored']:
                cells.append(f'{"absent":>18}')
            else:
                cells.append(f'{row["dice_mean"]:>12.4f} ({row["folds_scored"]})')
        logger.print(f'  {name:<18}' + ''.join(cells))

    if len(covered) < len(splits):
        logger.print('  no log = no stdout log for that rung; absent = the class is not in the '
                     "fold's ground truth, so it is not scored")


SPLIT_LABELS = {'tile-wise': 'Tile-wise', 'slide-wise': 'Slide-wise',
                'sample-wise': 'Sample-wise', 'scanner-wise': 'Scanner-wise'}
TABLE_METRICS = ('dice', 'iou', 'pixel_acc', 'folds')
TABLE_LABELS = {'dice': 'Dice', 'iou': 'IoU', 'pixel_acc': 'Pixel accuracy', 'folds': 'Folds'}


def ladder_table(rows: Sequence[dict], label: str = 'nnU-Net', digits: int = 4):
    from training.comparison import CORNER, PLUS_MINUS, ComparisonTable

    metrics = list(TABLE_METRICS)
    top = [CORNER, label] + [''] * (len(metrics) - 1)
    second = [''] + [TABLE_LABELS[metric] for metric in metrics]

    table = ComparisonTable(
        rows=[top, second],
        bold=[[True] * len(top), [True] * len(second)],
        encoders=[label],
        metrics=metrics
    )

    for row in rows:
        cells = [SPLIT_LABELS.get(row['split'], row['split'])]
        for metric in metrics:
            if metric == 'folds':
                cells.append(str(row['folds']))
            else:
                cells.append(
                    f'{row[f"val_{metric}_mean"]:.{digits}f} {PLUS_MINUS} {row[f"val_{metric}_sd"]:.{digits}f}')
        table.rows.append(cells)
        table.bold.append([False] * len(cells))

    return table


def write_reports(
        runs: Sequence[SegmentationRun],
        rows: Sequence[dict],
        directory: Path,
        model_name: str
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)

    folds_csv = directory / f'{model_name}_folds.csv'
    with open(folds_csv, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FOLD_FIELDS, lineterminator='\n')
        writer.writeheader()
        for run in runs:
            train, val = run.stats.get('train', {}), run.stats.get('val', {})
            writer.writerow(
                {
                    'split': run.split, 'fold': run.fold, 'epochs': run.epochs,
                    'best_epoch': run.best_epoch, 'monitor': run.monitor,
                    **{f'val_{m}': round(run.metrics.get(m, float('nan')), 6) for m in METRICS},
                    **{f'train_{k}': train.get(k, '') for k in STAT_KEYS},
                    **{f'val_{k}': val.get(k, '') for k in STAT_KEYS},
                    'val_scanners_held': ' '.join(run.stats.get('val_scanners_held', [])),
                    'shared_samples': run.stats.get('shared_samples', ''),
                }
            )

    ladder_csv = directory / f'{model_name}_ladder.csv'
    with open(ladder_csv, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=LADDER_FIELDS, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (round(value, 6) if isinstance(value, float) else value)
                             for key, value in row.items()})

    return ladder_csv


def test_ladder_rows(
        root: Optional[Path] = None,
        model_name: Optional[str] = None,
        cohort: Optional[str] = None
) -> List[dict]:
    from training.unet.predict import RESULTS_FILENAME

    rows = []
    for path in runs_root(root, model_name, cohort).glob(f'*/{RESULTS_FILENAME}'):
        results = json.loads(path.read_text(encoding='utf-8'))
        raw = results['raw']
        rows.append({
            'split': results.get('split', path.parent.name),
            'folds': len(results.get('folds', [])),
            **{f'test_{m}': raw.get(m, float('nan')) for m in TEST_METRICS},
        })
    return sorted(rows, key=lambda row: (LADDER_ORDER.get(row['split'], len(LADDER_ORDER)), row['split']))


def write_test_ladder(rows: Sequence[dict], directory: Path, model_name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{model_name}_ladder_test.csv'
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=TEST_LADDER_FIELDS, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (f'{value:.4f}' if isinstance(value, float) else value)
                    for key, value in row.items()
                }
            )
    return path


def report(
        model_name: str = 'nnunet_v1',
        root: Optional[Path] = None,
        out_dir: Optional[Path] = None,
        cohort: Optional[str] = None,
        splits_root: Optional[Path] = None,
        class_logs: Optional[Path] = None
) -> List[dict]:
    runs = collect_runs(root, model_name, cohort)
    tag = run_tag(model_name, cohort)
    if not runs:
        raise FileNotFoundError(f'No finished runs found for {tag!r}')

    attach_stats(runs, cohort, splits_root)
    attach_class_dice(runs, class_logs)
    rows = ladder_rows(runs, cohort, splits_root)

    logger.header(f'Segmentation ladder | {tag}')
    logger.print(
        f'{"split":<16} {"folds":>5} {"val Dice":>18} {"IoU":>18} '
        f'{"pixel acc":>18} {"samples":>8} {"shared":>7}'
    )
    logger.print('-' * 98)
    for row in rows:
        logger.print(
            f'{row["split"]:<16} {row["folds"]:>5} '
            f'{row["val_dice_mean"]:>10.4f} +- {row["val_dice_sd"]:<5.4f} '
            f'{row["val_iou_mean"]:>10.4f} +- {row["val_iou_sd"]:<5.4f} '
            f'{row["val_pixel_acc_mean"]:>10.4f} +- {row["val_pixel_acc_sd"]:<5.4f} '
            f'{row["samples"]:>8,} {row["shared_samples"]:>7}'
        )
    logger.print('shared = samples the fold trains on and validates on, the tissue the rung does not actually hold out')

    logger.subsection('Per fold')
    for run in runs:
        val = run.stats.get('val', {})
        held = ' '.join(run.stats.get('val_scanners_held', []))
        logger.print(
            f'  {run.split:<16} fold {run.fold}  '
            f'epoch {run.best_epoch}/{run.epochs}  '
            f'dice {run.metrics.get("dice", float("nan")):.4f}  '
            f'iou {run.metrics.get("iou", float("nan")):.4f}  '
            f'pix-acc {run.metrics.get("pixel_acc", float("nan")):.4f}  '
            f'loss {run.metrics.get("loss", float("nan")):.4f}  '
            f'val bags {val.get("bags", "-"):<5} '
            f'{"val on " + held if len(run.stats.get("val_scanners_held", [])) == 1 else ""}'
        )

    classes = class_rows(runs)
    if classes:
        log_class_table(classes, [row['split'] for row in rows])
    else:
        logger.subsection('Per class')
        logger.print('  No per-class dice in these histories. The runs printed per_class_table() to stdout only,')
        logger.print(
            '  so pull the slurm logs and pass --class-logs <dir>; runs started from now record it in history.json.')

    logger.subsection('Reading the rungs')
    logger.print('  Dice and IoU are macro averages over the classes scored in the fold, background excluded, and')
    logger.print('  they are read at the best epoch of the monitored metric, so they are tuned on the validation fold.')
    for row in rows:
        if row['test_scanner']:
            logger.print(
                f'  {row["split"]}: dev is leave-one-scanner-out, so each fold validates on a '
                f'scanner it did not train on;'
            )
            logger.print(
                f'  {row["test_scanner"]} is the test scanner and is not in these numbers. Every '
                f'val sample is also in train on'
            )
            logger.print(
                '  another scanner, so this rung reads the acquisition shift with the tissue '
                'held constant, not generalisation.'
            )

    for run in [run for run in runs if run.epochs < 2]:
        logger.warning(f'{run.split} fold {run.fold} has only {run.epochs} epoch(s)')

    directory = reports_dir(out_dir, cohort)
    logger.result('Reports', write_reports(runs, rows, directory, model_name).parent)
    if classes:
        logger.result('Per class', write_class_report(classes, directory, model_name).name)

    tests = test_ladder_rows(root, model_name, cohort)
    if tests:
        logger.subsection('Test set (fold ensemble, raw predictions)')
        for row in tests:
            logger.print(
                f'  {row["split"]:<16} folds {row["folds"]}  '
                f'dice {row["test_dice"]:.4f}  iou {row["test_iou"]:.4f}  '
                f'pix-acc {row["test_pixel_acc"]:.4f}'
            )
        logger.result('Test ladder', write_test_ladder(tests, directory, model_name).name)

    from training.comparison import write_comparison, write_png

    table = ladder_table(rows)
    written = write_comparison(table, directory, model_name)
    png = write_png(table, directory, model_name, title=f'{model_name} | {cohort}' if cohort else model_name)

    for path in written + ([png] if png else []):
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)

    histories = [(run.split, run.fold, run.history) for run in runs]
    written = write_curves(histories, directory, model_name, title=tag)
    written += write_curves(
        histories,
        directory,
        model_name,
        title=tag,
        panels=PANELS,
        ylabel='score',
        suffix='segmentation'
    )
    for path in written:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)
    return rows
