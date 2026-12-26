import random
from dataclasses import replace

from data.splits.reroll import reroll_split_name
from preprocessing.scc.splits import GROUP_FIELD, SAMPLE, SLIDE, TEST, SccSplitPlan


def reroll_plan(base: SccSplitPlan, folds: int, seed: int) -> SccSplitPlan:
    spec = base.spec
    if spec.split_by not in (SLIDE, SAMPLE):
        raise ValueError(f"'{spec.name}' cannot be re-rolled; only slide- and sample-wise splits can")

    field = GROUP_FIELD[spec.split_by]
    groups = sorted({row[field] for row in base.dev_rows})
    if len(groups) < folds:
        raise ValueError(f'Only {len(groups)} group(s) available, cannot fill {folds} folds')
    random.Random(f'{seed}:reroll:{folds}').shuffle(groups)
    fold_of = {group: position % folds for position, group in enumerate(groups)}

    rows = [row if row['role'] == TEST else {**row, 'fold': fold_of[row[field]]} for row in base.rows]
    rows.sort(key=lambda row: (row['role'] != TEST, row['fold'], row['sample_id'], row['scanner']))
    return SccSplitPlan(
        spec=replace(spec, name=reroll_split_name(spec.name, folds, seed), k_folds=folds, seed=seed),
        cohort_name=base.cohort_name,
        rows=rows,
    )
