import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Sequence

from data.splits import LADDER
from training.curves import write_curves
from utils.config import config
from utils.logger import logger

HISTORY_JSON = 'history.json'
HYPERPARAMS_JSON = 'hyperparams.json'
LATEST_CKPT = 'latest.ckpt'

METRICS = ('auroc', 'balanced_acc', 'acc', 'f1', 'loss')
LADDER_ORDER = {f'{scheme.unit}-wise': index for index, scheme in enumerate(LADDER)}

FOLD_FIELDS = (
    'split', 'fold', 'epochs', 'best_epoch', 'monitor', *(f'val_{m}' for m in METRICS),
    'train_bags', 'train_slides', 'train_patients', 'train_institutions',
    'val_bags', 'val_slides', 'val_patients', 'val_institutions'
)

LADDER_FIELDS = (
    'split', 'folds', *(f'val_{m}_mean' for m in METRICS),
    *(f'val_{m}_sd' for m in METRICS),
    'slides', 'patients', 'institutions', 'bags_per_fold'
)


@dataclass
class RunResult:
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


def read_history(run: Path) -> Optional[dict]:
    path = run / HISTORY_JSON
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))

    checkpoint = run / LATEST_CKPT
    if not checkpoint.is_file():
        return None

    import torch
    return torch.load(checkpoint, map_location='cpu', weights_only=False).get('history')


def best_epoch_index(history: dict, monitor: str, mode: str, warmup: int = 0) -> int:
    values = history.get(f'val_{monitor}') or []
    best_index, best_value = -1, None
    for index, value in enumerate(values):
        if index < warmup or value != value:
            continue
        if best_value is None or (value > best_value if mode == 'max' else value < best_value):
            best_index, best_value = index, value
    return best_index if best_index >= 0 else max(len(values) - 1, 0)


def load_run(run: Path) -> Optional[RunResult]:
    history = read_history(run)
    if not history or not history.get('val_loss'):
        return None

    hyperparams = {}
    path = run / HYPERPARAMS_JSON
    if path.is_file():
        hyperparams = json.loads(path.read_text(encoding='utf-8'))

    policy = hyperparams.get('checkpointing', {})
    monitor = policy.get('monitor', 'auroc')
    warmup = (hyperparams.get('early_stopping_warmup', 0)
              if hyperparams.get('early_stopping_enabled', True) else 0)
    best = best_epoch_index(history, monitor, policy.get('mode', 'max'), warmup)

    return RunResult(
        split=hyperparams.get('split', run.parent.name),
        fold=int(hyperparams.get('fold', run.name.replace('fold', '') or 0)),
        epochs=len(history['val_loss']),
        best_epoch=best + 1,
        monitor=monitor,
        metrics={m: history[f'val_{m}'][best] for m in METRICS if f'val_{m}' in history},
        stats=hyperparams.get('fold_stats', {}),
        history=history,
    )


def runs_root(
        root: Optional[Path] = None,
        model_name: Optional[str] = None,
        cohort: Optional[str] = None,
        encoder: Optional[str] = None
) -> Path:
    base = Path(root) if root else config.checkpoint_dir
    for part in (model_name, cohort, encoder):
        if part:
            base = base / part
    return base


def run_tag(model_name: str, cohort: Optional[str] = None, encoder: Optional[str] = None) -> str:
    parts = [model_name, *(part.replace('/', '-') for part in (cohort, encoder) if part)]
    return '_'.join(parts)


def collect_runs(
        root: Optional[Path] = None,
        model_name: Optional[str] = None,
        cohort: Optional[str] = None,
        encoder: Optional[str] = None
) -> List[RunResult]:
    base = runs_root(root, model_name, cohort, encoder)
    if not base.is_dir():
        raise FileNotFoundError(f'No checkpoints at {base}')

    runs = [load_run(path) for path in sorted(base.glob('*/fold*')) if path.is_dir()]
    return sorted([run for run in runs if run], key=lambda run: run.order)


def spread(values: Sequence[float]) -> tuple:
    clean = [v for v in values if v == v]
    if not clean:
        return float('nan'), float('nan')
    return mean(clean), (stdev(clean) if len(clean) > 1 else 0.0)


def ladder_rows(runs: Sequence[RunResult]) -> List[dict]:
    by_split: Dict[str, List[RunResult]] = {}
    for run in runs:
        by_split.setdefault(run.split, []).append(run)

    rows = []
    for split, group in sorted(by_split.items(), key=lambda item: LADDER_ORDER.get(item[0], len(LADDER_ORDER))):
        row = {'split': split, 'folds': len(group)}
        for metric in METRICS:
            average, deviation = spread([run.metrics.get(metric, float('nan')) for run in group])
            row[f'val_{metric}_mean'], row[f'val_{metric}_sd'] = average, deviation

        train = [run.stats.get('train', {}) for run in group if run.stats]
        row['slides'] = max((s.get('slides', 0) for s in train), default=0)
        row['patients'] = max((s.get('patients', 0) for s in train), default=0)
        row['institutions'] = max((s.get('institutions', 0) for s in train), default=0)
        row['bags_per_fold'] = round(mean([s.get('bags', 0) for s in train])) if train else 0
        rows.append(row)
    return rows


def reports_dir(
        out_dir: Optional[Path] = None,
        cohort: Optional[str] = None,
        encoder: Optional[str] = None
) -> Path:
    base = Path(out_dir) if out_dir else config.output_dir / 'results'
    for part in (cohort, encoder):
        if part:
            base = base / part
    return base


def write_reports(
        runs: Sequence[RunResult],
        rows: Sequence[dict],
        directory: Path,
        model_name: str = 'mil_mlp'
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
                    **{f'train_{k}': train.get(k, '') for k in ('bags', 'slides', 'patients', 'institutions')},
                    **{f'val_{k}': val.get(k, '') for k in ('bags', 'slides', 'patients', 'institutions')},
                }
            )

    ladder_csv = directory / f'{model_name}_ladder.csv'
    with open(ladder_csv, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=LADDER_FIELDS, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (round(value, 6) if isinstance(value, float) else value) for key, value in row.items()
                }
            )

    return ladder_csv


def report(
        model_name: str = 'mil_mlp', root: Optional[Path] = None,
        out_dir: Optional[Path] = None, cohort: Optional[str] = None,
        encoder: Optional[str] = None
) -> List[dict]:
    runs = collect_runs(root, model_name, cohort, encoder)
    tag = run_tag(model_name, cohort, encoder)
    if not runs:
        raise FileNotFoundError(f'No finished runs found for {tag!r}')
    rows = ladder_rows(runs)

    logger.header(f'Leakage ladder | {tag}')
    logger.print(
        f'{"split":<20} {"folds":>5} {"val AUROC":>18} {"bal-acc":>16} {"slides":>8} {"patients":>9} {"inst":>6}'
    )
    logger.print('-' * 88)
    for row in rows:
        logger.print(
            f'{row["split"]:<20} {row["folds"]:>5} '
            f'{row["val_auroc_mean"]:>10.4f} +- {row["val_auroc_sd"]:<5.4f} '
            f'{row["val_balanced_acc_mean"]:>8.4f} +- {row["val_balanced_acc_sd"]:<5.4f} '
            f'{row["slides"]:>8,} {row["patients"]:>9,} {row["institutions"]:>6,}'
        )

    logger.subsection('Per fold')
    for run in runs:
        logger.print(
            f'  {run.split:<20} fold {run.fold}  '
            f'epoch {run.best_epoch}/{run.epochs}  '
            f'auroc {run.metrics.get("auroc", float("nan")):.4f}  '
            f'bal-acc {run.metrics.get("balanced_acc", float("nan")):.4f}'
        )

    incomplete = [run for run in runs if run.epochs < 2]
    for run in incomplete:
        logger.warning(f'{run.split} fold {run.fold} has only {run.epochs} epoch(s)')

    directory = reports_dir(out_dir, cohort, encoder)
    logger.result('Reports', write_reports(runs, rows, directory, model_name).parent)

    curves = write_curves([(run.split, run.fold, run.history) for run in runs], directory, model_name, title=tag)

    for path in curves:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)
    return rows
