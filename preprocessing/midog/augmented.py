import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Dict, List, Sequence, Set, Tuple

from data.splits.augmented import AUG_FIELD, AUG_LEVELS, aug_grid, aug_split_name, copy_id
from preprocessing.features.augment import CONDITIONS, DEFAULT_SEED, NONE
from preprocessing.midog.splits import (
    ASSIGNMENT_FIELDS, DEV, TEST, MidogSplitPlan, load_split, split_dir, write_split,
)
from utils.config import config
from utils.logger import logger
from utils.study import refuse_existing

AUG_ASSIGNMENT_FIELDS = (*ASSIGNMENT_FIELDS, AUG_FIELD)


def _shuffled_cases(rows: Sequence[dict], seed: str) -> List[int]:
    cases = sorted({row['case_id'] for row in rows})
    random.Random(seed).shuffle(cases)
    return cases


@dataclass
class MidogAugPlan:
    plan: MidogSplitPlan
    base: str
    aug: str
    level: int
    seed: int
    copied: List[int]
    removed: List[int]

    def manifest(self) -> dict:
        return {'augmentation': {
            'base_split': self.base, 'aug': self.aug, 'level': self.level, 'seed': self.seed,
            'copied': len(self.copied), 'removed': len(self.removed),
            'copied_case_ids': sorted(self.copied), 'removed_case_ids': sorted(self.removed),
        }}


def copy_slots(base_plan: MidogSplitPlan, level: int, seed: int) -> List[Tuple[int, int]]:
    cases = _shuffled_cases(base_plan.test_rows, f'{seed}:test')
    count = round(len(cases) * level / 100)
    return [(case, position % base_plan.spec.k_folds) for position, case in enumerate(cases[:count])]


def replaced_cases(base_plan: MidogSplitPlan, copies: Sequence[Tuple[int, int]], seed: int, name: str) -> Set[int]:
    by_fold: Dict[int, List[dict]] = defaultdict(list)
    for row in base_plan.dev_rows:
        by_fold[row['fold']].append(row)

    removed: Set[int] = set()
    for fold, count in sorted(Counter(fold for _, fold in copies).items()):
        pool = _shuffled_cases(by_fold[fold], f'{seed}:dev:{fold}')
        if count > len(pool):
            raise ValueError(
                f'{base_plan.spec.name} {name}: fold {fold} has {len(pool)} dev case(s) '
                f'but {count} copies must replace one each')
        removed |= set(pool[:count])
    return removed


def midog_aug_plan(
        base_plan: MidogSplitPlan,
        aug: str,
        level: int,
        seed: int = DEFAULT_SEED,
        conditions: Sequence[str] = CONDITIONS
) -> MidogAugPlan:
    if not 0 <= level <= 100:
        raise ValueError(f'Copy level must be a percentage in [0, 100], got {level}')
    if level and aug not in conditions:
        raise ValueError(f"Unknown augmentation '{aug}'; expected one of {list(conditions)}")
    aug = aug if level else NONE

    copies = copy_slots(base_plan, level, seed)
    removed = replaced_cases(base_plan, copies, seed, f'{aug}-{level}')
    fold_of = dict(copies)

    kept = [
        {**row, AUG_FIELD: NONE}
        for row in base_plan.rows if row['role'] == TEST or row['case_id'] not in removed
    ]
    copied = [
        {**row, 'patch_id': copy_id(row['patch_id'], aug), 'role': DEV, 'fold': fold_of[row['case_id']], AUG_FIELD: aug}
        for row in base_plan.test_rows if row['case_id'] in fold_of
    ]

    plan = MidogSplitPlan(
        spec=replace(base_plan.spec, name=aug_split_name(base_plan.spec.name, aug, level)),
        cohort_name=base_plan.cohort_name,
        rows=kept + copied,
    )
    return MidogAugPlan(plan, base_plan.spec.name, aug, level, seed,
                        copied=[case for case, _ in copies], removed=sorted(removed))


class MidogAugSplitBuilder:
    def __init__(
            self,
            cohort: str,
            base: str,
            augs: Sequence[str] = CONDITIONS,
            levels: Sequence[int] = AUG_LEVELS,
            seed: int = DEFAULT_SEED
    ):
        self.cohort = cohort
        self.base = base
        self.augs = list(augs)
        self.levels = sorted(set(levels))
        self.seed = seed

    def plans(self) -> List[MidogAugPlan]:
        base_plan = load_split(self.cohort, self.base, config.base_splits_dir)
        return [midog_aug_plan(base_plan, aug, level, self.seed) for aug, level in aug_grid(self.augs, self.levels)]

    def run(self) -> List[MidogAugPlan]:
        logger.header(f'Augmented-copy MIDOG splits: {self.cohort} / {self.base}')
        logger.result('Base split', config.base_splits_dir / self.cohort / self.base)
        logger.result('Augmentations', ', '.join(self.augs))
        logger.result('Levels', ', '.join(f'{level}%' for level in self.levels))

        plans = self.plans()
        for aug in plans:
            refuse_existing(split_dir(aug.plan.cohort_name, aug.plan.spec.name), 'Augmented-copy split')

        logger.subsection('Writing')
        for aug in plans:
            plan = aug.plan
            path = write_split(plan, fields=AUG_ASSIGNMENT_FIELDS, extra=aug.manifest())
            dev_cases = len({row['case_id'] for row in plan.dev_rows if row[AUG_FIELD] == NONE})
            logger.result(
                plan.spec.name,
                f'dev {dev_cases + len(aug.copied)} cases ({len(aug.copied)} copies, {len(aug.removed)} replaced) / '
                f'test {len({row["case_id"] for row in plan.test_rows})} cases  -> {path}',
                width=38
            )

        logger.success(f'{len(plans)} augmented-copy split(s) written')
        return plans
