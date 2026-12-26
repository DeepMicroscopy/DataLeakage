from dataclasses import replace
from typing import Iterable

from data.splits.reroll import reroll_split_name
from preprocessing.midog.splits import CASE, SCANNER, TEST, TILE, MidogSplitPlan, _grouped, balanced_buckets


def dealt_plan(base: MidogSplitPlan, folds: int, seed: int, name: str) -> MidogSplitPlan:
    spec = base.spec
    if spec.split_by == TILE:
        raise ValueError(f"'{spec.name}' cannot be re-rolled; only case- and scanner-wise splits can")

    fold_of = balanced_buckets(_grouped(base.dev_rows, CASE), folds, seed, SCANNER)
    rows = [row if row['role'] == TEST else {**row, 'fold': fold_of[str(row['case_id'])]} for row in base.rows]
    rows.sort(key=lambda row: (row['role'] != TEST, row['fold'], row['patch_id']))
    return MidogSplitPlan(
        spec=replace(spec, name=name, k_folds=folds, seed=seed),
        cohort_name=base.cohort_name,
        rows=rows,
    )


def reroll_plan(base: MidogSplitPlan, folds: int, seed: int) -> MidogSplitPlan:
    return dealt_plan(base, folds, seed, reroll_split_name(base.spec.name, folds, seed))


def refold_plan(base: MidogSplitPlan, folds: int) -> MidogSplitPlan:
    return dealt_plan(base, folds, base.spec.seed, base.spec.name)


def distinct_assignments(plans: Iterable[MidogSplitPlan]) -> int:
    return len({tuple(sorted({(row['case_id'], row['fold']) for row in plan.dev_rows})) for plan in plans})
