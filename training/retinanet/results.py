import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from training.curves import write_curves
from training.results import (
    HYPERPARAMS_JSON, best_epoch_index, read_history, reports_dir, run_tag, runs_root, spread,
)
from utils.config import config
from utils.logger import logger

MODEL_BLOCK = 'midog_retinanet'
MANIFEST_JSON = 'manifest.json'

METRICS = ('f1', 'precision', 'recall', 'ap', 'best_f1', 'best_threshold', 'loss')
LADDER_ORDER = {'tile-wise': 0, 'case-wise': 1, 'scanner-wise': 2}

PANELS = (('val_f1', 'Validation F1 (tuned threshold)'),
          ('val_ap', 'Validation average precision'))

STAT_KEYS = ('patches', 'cases', 'mitoses', 'scanners')
MANIFEST_KEYS = ('patches', 'cases', 'mitoses', 'test_patches')

FOLD_FIELDS = (
    'split', 'fold', 'epochs', 'best_epoch', 'monitor', *(f'val_{m}' for m in METRICS),
    *(f'train_{k}' for k in STAT_KEYS), *(f'val_{k}' for k in STAT_KEYS),
)

LADDER_FIELDS = (
    'split', 'folds', *(f'val_{m}_mean' for m in METRICS), *(f'val_{m}_sd' for m in METRICS),
    *MANIFEST_KEYS, 'held_out_scanner',
)


@dataclass
class DetectionRun:
    split: str
    fold: int
    epochs: int
    best_epoch: int
    monitor: str
    metrics: Dict[str, float]
    stats: Dict[str, dict] = field(default_factory=dict)
    history: Dict[str, list] = field(default_factory=dict)

    @property
    def order(self) -> tuple:
        return (LADDER_ORDER.get(self.split, len(LADDER_ORDER)), self.split, self.fold)


def _policy(hyperparams: dict) -> tuple:
    saved = hyperparams.get('checkpointing', {})
    monitor = saved.get('monitor') or config.get(f'{MODEL_BLOCK}.checkpointing.monitor', 'f1')
    mode = saved.get('mode') or config.get(f'{MODEL_BLOCK}.checkpointing.mode', 'max')

    enabled = hyperparams.get('early_stopping_enabled',
                              config.get(f'{MODEL_BLOCK}.early_stopping.enabled', True))
    warmup = hyperparams.get('early_stopping_warmup',
                             config.get(f'{MODEL_BLOCK}.early_stopping.warmup_epochs', 0))
    return monitor, mode, (warmup if enabled else 0)


def load_run(run: Path) -> Optional[DetectionRun]:
    history = read_history(run)
    if not history or not history.get('val_loss'):
        return None

    hyperparams = {}
    path = run / HYPERPARAMS_JSON
    if path.is_file():
        hyperparams = json.loads(path.read_text(encoding='utf-8'))

    monitor, mode, warmup = _policy(hyperparams)
    best = best_epoch_index(history, monitor, mode, warmup)

    return DetectionRun(
        split=hyperparams.get('split', run.parent.name),
        fold=int(hyperparams.get('fold', run.name.replace('fold', '') or 0)),
        epochs=len(history['val_loss']),
        best_epoch=best + 1,
        monitor=monitor,
        metrics={m: history[f'val_{m}'][best] for m in METRICS if f'val_{m}' in history},
        stats=hyperparams.get('fold_stats', {}),
        history=history,
    )


def collect_runs(
        root: Optional[Path] = None,
        model_name: Optional[str] = None,
        cohort: Optional[str] = None
) -> List[DetectionRun]:
    base = runs_root(root, model_name, cohort)
    if not base.is_dir():
        raise FileNotFoundError(f'No checkpoints at {base}')

    runs = [load_run(path) for path in sorted(base.glob('*/fold*')) if path.is_dir()]
    return sorted([run for run in runs if run], key=lambda run: run.order)


def split_manifest(cohort: str, split: str, splits_root: Optional[Path] = None) -> dict:
    base = Path(splits_root) if splits_root else config.data_splits_dir
    path = base / cohort / split / MANIFEST_JSON
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def ladder_rows(
        runs: Sequence[DetectionRun],
        cohort: Optional[str] = None,
        splits_root: Optional[Path] = None
) -> List[dict]:
    by_split: Dict[str, List[DetectionRun]] = {}
    for run in runs:
        by_split.setdefault(run.split, []).append(run)

    rows = []
    for split, group in sorted(by_split.items(),
                               key=lambda item: LADDER_ORDER.get(item[0], len(LADDER_ORDER))):
        row = {'split': split, 'folds': len(group)}
        for metric in METRICS:
            average, deviation = spread([run.metrics.get(metric, float('nan')) for run in group])
            row[f'val_{metric}_mean'], row[f'val_{metric}_sd'] = average, deviation

        manifest = split_manifest(cohort, split, splits_root) if cohort else {}
        for key in MANIFEST_KEYS:
            row[key] = manifest.get(key, 0)
        row['held_out_scanner'] = (manifest.get('spec') or {}).get('held_out_scanner') or ''
        rows.append(row)
    return rows


def write_reports(
        runs: Sequence[DetectionRun],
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


def report(model_name: str = 'retinanet_r18', root: Optional[Path] = None,
           out_dir: Optional[Path] = None, cohort: Optional[str] = None,
           splits_root: Optional[Path] = None) -> List[dict]:
    runs = collect_runs(root, model_name, cohort)
    tag = run_tag(model_name, cohort)
    if not runs:
        raise FileNotFoundError(f'No finished runs found for {tag!r}')
    rows = ladder_rows(runs, cohort, splits_root)

    logger.header(f'Detection ladder | {tag}')
    logger.print(
        f'{"split":<16} {"folds":>5} {"val F1":>18} {"AP":>18} '
        f'{"precision":>18} {"recall":>18} {"cases":>6}'
    )
    logger.print('-' * 108)
    for row in rows:
        logger.print(
            f'{row["split"]:<16} {row["folds"]:>5} '
            f'{row["val_f1_mean"]:>10.4f} +- {row["val_f1_sd"]:<5.4f} '
            f'{row["val_ap_mean"]:>10.4f} +- {row["val_ap_sd"]:<5.4f} '
            f'{row["val_precision_mean"]:>10.4f} +- {row["val_precision_sd"]:<5.4f} '
            f'{row["val_recall_mean"]:>10.4f} +- {row["val_recall_sd"]:<5.4f} '
            f'{row["cases"]:>6,}'
        )

    logger.subsection('Per fold')
    for run in runs:
        logger.print(
            f'  {run.split:<16} fold {run.fold}  '
            f'epoch {run.best_epoch}/{run.epochs}  '
            f'f1 {run.metrics.get("f1", float("nan")):.4f}  '
            f'ap {run.metrics.get("ap", float("nan")):.4f}  '
            f'best-f1 {run.metrics.get("best_f1", float("nan")):.4f} '
            f'@ {run.metrics.get("best_threshold", float("nan")):.2f}'
        )

    logger.subsection('Threshold tuning (validation)')
    logger.print('  F1 / precision / recall are read at the per-epoch best threshold, '
                 'so they are tuned on the validation fold; AP is threshold-free.')
    logger.result('Mean tuned F1',
                  f'{spread([run.metrics.get("best_f1", float("nan")) for run in runs])[0]:.4f}')
    logger.result('Mean tuned threshold',
                  f'{spread([run.metrics.get("best_threshold", float("nan")) for run in runs])[0]:.2f}')

    for run in [run for run in runs if run.epochs < 2]:
        logger.warning(f'{run.split} fold {run.fold} has only {run.epochs} epoch(s)')

    directory = reports_dir(out_dir, cohort)
    logger.result('Reports', write_reports(runs, rows, directory, model_name).parent)

    histories = [(run.split, run.fold, run.history) for run in runs]
    written = write_curves(histories, directory, model_name, title=tag)
    written += write_curves(histories, directory, model_name, title=tag,
                            panels=PANELS, ylabel='score', suffix='detection')
    for path in written:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)
    return rows
