import csv
from pathlib import Path
from typing import List

from data.splits.augmented import aug_grid, aug_split_name
from training.results import reports_dir, spread
from training.retinanet.evaluation import ALL_SCANNERS, LADDER_METRICS
from utils.logger import logger
from utils.study import isolated

SUMMARY_METRICS = ('f1', 'ap')


def midog_aug_rows(cohort: str, base: str, run_name: str, augs: List[str], levels: List[int]) -> List[dict]:
    directory = reports_dir(cohort=cohort)
    rows = []
    for aug, level in aug_grid(augs, levels):
        split = aug_split_name(base, aug, level)
        path = directory / f'{run_name}_test_{split}.csv'
        if not path.is_file():
            continue
        with open(path, encoding='utf-8', newline='') as handle:
            folds = [row for row in csv.DictReader(handle) if row.get('scope') == ALL_SCANNERS]
        if not folds:
            continue

        row = {'base': base, 'aug': aug, 'level': level, 'split': split, 'folds': len(folds)}
        for metric in LADDER_METRICS:
            average, deviation = spread([float(fold[metric] or 'nan') for fold in folds])
            row[f'{metric}_mean'] = round(average, 6)
            row[f'{metric}_sd'] = round(deviation, 6)
        rows.append(row)
    return rows


def write_midog_aug_summary(rows: List[dict], cohort: str, base: str, run_name: str) -> Path:
    path = isolated(reports_dir(cohort=cohort) / f'{run_name}_aug_{base}.csv')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def print_midog_aug_summary(rows: List[dict], base: str):
    logger.section(f'Augmented copies of test cases in dev: {base} (test, mean ± sd over folds)')
    for row in rows:
        cells = '  '.join(
            f"{metric} {row[f'{metric}_mean']:.4f} ± {row[f'{metric}_sd']:.4f}" for metric in SUMMARY_METRICS
        )
        logger.result(f"{row['aug']:<8} {row['level']:>3}%", cells)
