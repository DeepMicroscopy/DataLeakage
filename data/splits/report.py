from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

from data.splits.schemes import GROUP_FIELD, INSTITUTION, LEAK_AXES, PATIENT, SLIDE
from data.splits.spec import SplitPlan
from data.utils.cohort import LABEL_FIELD, class_key, write_csv
from utils.logger import logger

COUNTS_CSV = 'split_counts.csv'
LEAKAGE_CSV = 'split_leakage.csv'
SUMMARY_CSV = 'split_summary.csv'

UNIQUE_COUNTS = (
    ('bags', 'bag_id'),
    ('slides', 'file_id'),
    ('patients', 'case_id'),
    ('samples', 'sample_id'),
    ('institutions', 'institution'),
    ('tss_codes', 'tss'),
)

COUNT_FIELDS = ('scheme', 'split_by', 'partition', 'fold', 'rows') + tuple(name for name, _ in UNIQUE_COUNTS)

LEAKAGE_FIELDS = (
    'scheme', 'split_by', 'comparison', 'fold',
    'train_rows', 'train_slides', 'eval_rows', 'eval_slides',
    'shared_bags', 'shared_slides', 'shared_patients', 'shared_institutions',
    'eval_rows_sharing_slide', 'eval_rows_sharing_patient',
    'slide_leak_share', 'patient_leak_share', 'unexpected',
)

SUMMARY_FIELDS = (
    'scheme', 'split_by', 'k_folds', 'bags_per_slide', 'slides', 'bags', 'rows',
    'dev_rows', 'dev_slides', 'test_rows', 'test_slides',
    'tiles_cross', 'slides_cross', 'patients_cross', 'institutions_cross',
    'mean_val_slide_leak', 'mean_val_patient_leak', 'mean_val_shared_institutions',
    'test_shared_slides', 'test_shared_patients', 'test_shared_institutions',
    'shared_bags', 'unexpected',
)


def class_labels(plans: Sequence[SplitPlan]) -> List[str]:
    return sorted({
        class_key(row, plan.spec.label_by)
        for plan in plans for row in plan.rows
    })


def partitions(plan: SplitPlan) -> Iterator[Tuple[str, str, List[dict]]]:
    yield 'total', '', plan.rows
    yield 'dev', '', plan.dev_rows
    if plan.test_rows:
        yield 'test', '', plan.test_rows
    for index, train, val in plan.folds():
        yield 'fold_train', str(index), train
        yield 'fold_val', str(index), val


def distinct(rows: List[dict], field: str) -> int:
    return len({row[field] for row in rows if row.get(field)})


def counts(rows: List[dict], labels: Sequence[str], label_by: str = LABEL_FIELD) -> dict:
    balance = Counter(class_key(row, label_by) for row in rows)
    return {
        'rows': len(rows),
        **{name: distinct(rows, field) for name, field in UNIQUE_COUNTS},
        **{f'class_{label}': balance.get(label, 0) for label in labels},
    }


def count_table(plans: Sequence[SplitPlan], labels: Sequence[str]) -> List[dict]:
    return [
        {
            'scheme': plan.spec.name,
            'split_by': plan.spec.split_by,
            'partition': partition,
            'fold': fold,
            **counts(rows, labels, plan.spec.label_by),
        }
        for plan in plans
        for partition, fold, rows in partitions(plan)
    ]


def overlap(train: List[dict], evaluated: List[dict], field: str) -> Tuple[int, int]:
    keys = {row[field] for row in train if row.get(field)}
    shared = {row[field] for row in evaluated if row.get(field)} & keys
    return len(shared), sum(1 for row in evaluated if row.get(field) in keys)


def _comparison(plan: SplitPlan, name: str, fold: str, train: List[dict], evaluated: List[dict]) -> dict:
    shared, rows_sharing = {}, {}
    for axis in LEAK_AXES:
        shared[axis], rows_sharing[axis] = overlap(train, evaluated, GROUP_FIELD[axis])

    unexpected = plan.spec.scheme.unexpected(shared)
    evaluated_rows = len(evaluated) or 1

    shared_bags, _ = overlap(train, evaluated, 'bag_id')

    return {
        'scheme': plan.spec.name,
        'split_by': plan.spec.split_by,
        'comparison': name,
        'fold': fold,
        'train_rows': len(train),
        'train_slides': len({row['file_id'] for row in train}),
        'eval_rows': len(evaluated),
        'eval_slides': len({row['file_id'] for row in evaluated}),
        'shared_bags': shared_bags,
        'shared_slides': shared[SLIDE],
        'shared_patients': shared[PATIENT],
        'shared_institutions': shared[INSTITUTION],
        'eval_rows_sharing_slide': rows_sharing[SLIDE],
        'eval_rows_sharing_patient': rows_sharing[PATIENT],
        'slide_leak_share': rows_sharing[SLIDE] / evaluated_rows,
        'patient_leak_share': rows_sharing[PATIENT] / evaluated_rows,
        'unexpected': ' ; '.join(unexpected),
    }


def comparisons(plan: SplitPlan) -> List[dict]:
    rows = [
        _comparison(plan, 'train_vs_val', str(index), train, val)
        for index, train, val in plan.folds()
    ]
    if plan.test_rows:
        rows.append(_comparison(plan, 'dev_vs_test', '', plan.dev_rows, plan.test_rows))
    return rows


def leakage_table(plans: Sequence[SplitPlan]) -> List[dict]:
    return [row for plan in plans for row in comparisons(plan)]


def violations(plan: SplitPlan) -> List[str]:
    return [
        f"{row['comparison']} {row['fold']}: "
        + (f"unexpected {row['unexpected']} overlap" if row['unexpected']
           else f"{row['shared_bags']:,} bag(s) duplicated across the boundary")
        for row in comparisons(plan)
        if row['unexpected'] or row['shared_bags']
    ]


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summary_table(plans: Sequence[SplitPlan]) -> List[dict]:
    rows = []
    for plan in plans:
        folds = [row for row in comparisons(plan) if row['comparison'] == 'train_vs_val']
        test = next((row for row in comparisons(plan) if row['comparison'] == 'dev_vs_test'), {})
        crosses = plan.spec.scheme.crosses

        rows.append({
            'scheme': plan.spec.name,
            'split_by': plan.spec.split_by,
            'k_folds': plan.spec.k_folds,
            'bags_per_slide': plan.spec.bags_per_slide,
            'slides': plan.slide_count,
            'bags': plan.bag_count,
            'rows': len(plan.rows),
            'dev_rows': len(plan.dev_rows),
            'dev_slides': len({row['file_id'] for row in plan.dev_rows}),
            'test_rows': len(plan.test_rows),
            'test_slides': len({row['file_id'] for row in plan.test_rows}),
            'tiles_cross': 'tile' in crosses,
            'slides_cross': SLIDE in crosses,
            'patients_cross': PATIENT in crosses,
            'institutions_cross': INSTITUTION in crosses,
            'mean_val_slide_leak': _mean([row['slide_leak_share'] for row in folds]),
            'mean_val_patient_leak': _mean([row['patient_leak_share'] for row in folds]),
            'mean_val_shared_institutions': _mean([row['shared_institutions'] for row in folds]),
            'test_shared_slides': test.get('shared_slides', 0),
            'test_shared_patients': test.get('shared_patients', 0),
            'test_shared_institutions': test.get('shared_institutions', 0),
            'shared_bags': sum(row['shared_bags'] for row in folds) + test.get('shared_bags', 0),
            'unexpected': len(violations(plan)),
        })
    return rows


def _cell(value):
    return f'{value:.6f}' if isinstance(value, float) else value


def _write(path: Path, fields: Sequence[str], rows: List[dict]) -> Path:
    write_csv(path, fields,
              [[_cell(row.get(field, '')) for field in fields] for row in rows])
    return path


def write_reports(plans: Sequence[SplitPlan], out_dir: Path) -> List[Path]:
    labels = class_labels(plans)
    out_dir.mkdir(parents=True, exist_ok=True)
    count_fields = COUNT_FIELDS + tuple(f'class_{label}' for label in labels)

    return [
        _write(out_dir / COUNTS_CSV, count_fields, count_table(plans, labels)),
        _write(out_dir / LEAKAGE_CSV, LEAKAGE_FIELDS, leakage_table(plans)),
        _write(out_dir / SUMMARY_CSV, SUMMARY_FIELDS, summary_table(plans)),
    ]


def print_plan(plan: SplitPlan, notes: Sequence[str] = ()):
    spec = plan.spec
    logger.subsection(f"{spec.name}  (split_by={spec.split_by}, k={spec.k_folds}, seed={spec.seed})")
    logger.result('leaks', spec.scheme.summary, width=22)
    for note in notes:
        logger.print(f"    - {note}")

    for partition, fold, rows in partitions(plan):
        if partition == 'fold_train':
            continue

        name = f'fold {fold} val' if partition == 'fold_val' else partition
        line = (f'{len(rows):>6,} bags  {distinct(rows, "file_id"):>5,} slides  '
                f'{distinct(rows, "case_id"):>5,} patients')
        if distinct(plan.rows, 'institution'):
            line += f'  {distinct(rows, "institution"):>4,} institutions'
        logger.result(f'  {name}', line, width=22)

    problems = violations(plan)
    if problems:
        logger.warning(f"{len(problems)} unexpected overlap(s):")
        for problem in problems:
            logger.print(f"    {problem}")
    else:
        logger.success(f"Overlap matches a '{spec.split_by}' split exactly")


def print_ladder(plans: Sequence[SplitPlan]):
    logger.subsection("Leakage ladder, what crosses train/val, mean over folds")
    logger.result('scheme', 'split_by        slides   patients   institutions   dev<->test patients', width=22)
    for row in summary_table(plans):
        logger.result(
            row['scheme'],
            f'{row["split_by"]:<12} {row["mean_val_slide_leak"]:>8.1%} '
            f'{row["mean_val_patient_leak"]:>10.1%} '
            f'{row["mean_val_shared_institutions"]:>14.1f} '
            f'{row["test_shared_patients"]:>21,}',
            width=22
        )
