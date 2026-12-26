import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from data.splits.augmented import AUG_FIELD, AUG_LEVELS, aug_grid, aug_split_name, copy_id
from preprocessing.features.augment import CONDITIONS, DEFAULT_SEED, NONE
from preprocessing.scc.splits import (
    ASSIGNMENT_FIELDS, DEV, GROUP_FIELD, SAMPLE, SLIDE, TEST, TILE, SccSplitPlan, balanced_buckets, load_split,
    split_dir, write_split,
)
from utils.config import config
from utils.logger import logger
from utils.study import refuse_existing

AUG_ASSIGNMENT_FIELDS = (*ASSIGNMENT_FIELDS, AUG_FIELD)


def _shuffled(values: Sequence[str], seed: str) -> List[str]:
    values = sorted(set(values))
    random.Random(seed).shuffle(values)
    return values


@dataclass
class SccAugPlan:
    plan: SccSplitPlan
    base: str
    aug: str
    level: int
    seed: int
    copied: List[str]
    removed: List[str]

    def manifest(self) -> dict:
        return {'augmentation': {
            'base_split': self.base, 'aug': self.aug, 'level': self.level, 'seed': self.seed,
            'copied': len(self.copied), 'removed': len(self.removed),
            'copied_slide_keys': sorted(self.copied), 'removed_slide_keys': sorted(self.removed),
        }}


def refold_name(base: str, folds: int) -> str:
    return f'{base}-{folds}fold'


def refolded(base_plan: SccSplitPlan, folds: int) -> SccSplitPlan:
    """The base split with its dev groups dealt into `folds` folds again; test rows are untouched."""
    spec = base_plan.spec
    if spec.split_by not in (SLIDE, SAMPLE):
        raise ValueError(f"'{spec.name}' cannot be re-dealt into {folds} folds; only slide- and sample-wise splits can")

    field = GROUP_FIELD[spec.split_by]
    groups: Dict[str, List[SimpleNamespace]] = defaultdict(list)
    for row in base_plan.dev_rows:
        groups[row[field]].append(SimpleNamespace(tumour_area=row['tumour_area']))
    fold_of = balanced_buckets(dict(groups), folds, spec.seed)

    rows = [row if row['role'] == TEST else {**row, 'fold': fold_of[row[field]]} for row in base_plan.rows]
    rows.sort(key=lambda row: (row['role'] != TEST, row['fold'], row['sample_id'], row['scanner']))
    return SccSplitPlan(
        spec=replace(spec, name=refold_name(spec.name, folds), k_folds=folds),
        cohort_name=base_plan.cohort_name,
        rows=rows,
    )


def sample_folds(base_plan: SccSplitPlan, seed: int) -> Dict[str, int]:
    samples = _shuffled([row['sample_id'] for row in base_plan.test_rows], f'{seed}:test-samples')
    return {sample: position % base_plan.fold_count for position, sample in enumerate(samples)}


def copy_slots(base_plan: SccSplitPlan, level: int, seed: int) -> List[Tuple[dict, int]]:
    by_key = {row['slide_key']: row for row in base_plan.test_rows}
    keys = _shuffled(list(by_key), f'{seed}:test')
    fold_of = sample_folds(base_plan, seed)
    count = round(len(keys) * level / 100)
    return [(by_key[key], fold_of[by_key[key]['sample_id']]) for key in keys[:count]]


def replaced_slides(base_plan: SccSplitPlan, copies: Sequence[Tuple[dict, int]], seed: int, name: str) -> Set[str]:
    pools: Dict[Tuple[int, str], List[str]] = defaultdict(list)
    for row in base_plan.dev_rows:
        pools[(row['fold'], row['scanner'])].append(row['slide_key'])

    removed: Set[str] = set()
    for (fold, scanner), count in sorted(Counter((fold, row['scanner']) for row, fold in copies).items()):
        pool = _shuffled(pools[(fold, scanner)], f'{seed}:dev:{fold}:{scanner}')
        if count > len(pool):
            raise ValueError(
                f'{base_plan.spec.name} {name}: fold {fold} has {len(pool)} dev slide(s) from {scanner} '
                f'but {count} copies must replace one each')
        removed |= set(pool[:count])
    return removed


def scc_aug_plan(
        base_plan: SccSplitPlan,
        aug: str,
        level: int,
        seed: int = DEFAULT_SEED,
        conditions: Sequence[str] = CONDITIONS
) -> SccAugPlan:
    if base_plan.spec.split_by == TILE:
        raise ValueError(f"'{base_plan.spec.name}' is tile-level; augmented copies need whole slides")
    if not 0 <= level <= 100:
        raise ValueError(f'Copy level must be a percentage in [0, 100], got {level}')
    if level and aug not in conditions:
        raise ValueError(f"Unknown augmentation '{aug}'; expected one of {list(conditions)}")
    aug = aug if level else NONE

    copies = copy_slots(base_plan, level, seed)
    removed = replaced_slides(base_plan, copies, seed, f'{aug}-{level}')

    kept = [
        {**row, AUG_FIELD: NONE}
        for row in base_plan.rows if row['role'] == TEST or row['slide_key'] not in removed
    ]
    copied = [
        {
            **row,
            'bag_id': copy_id(row['bag_id'], aug),
            'slide_key': copy_id(row['slide_key'], aug),
            'role': DEV,
            'fold': fold,
            AUG_FIELD: aug
        } for row, fold in copies
    ]

    plan = SccSplitPlan(
        spec=replace(base_plan.spec, name=aug_split_name(base_plan.spec.name, aug, level)),
        cohort_name=base_plan.cohort_name,
        rows=kept + copied,
    )
    return SccAugPlan(plan, base_plan.spec.name, aug, level, seed,
                      copied=[row['slide_key'] for row, _ in copies], removed=sorted(removed))


class SccAugSplitBuilder:
    def __init__(
            self,
            cohort: str,
            base: str,
            augs: Sequence[str] = CONDITIONS,
            levels: Sequence[int] = AUG_LEVELS,
            seed: int = DEFAULT_SEED,
            folds: Optional[int] = None
    ):
        self.cohort = cohort
        self.base = base
        self.augs = list(augs)
        self.levels = sorted(set(levels))
        self.seed = seed
        self.folds = folds

    def base_plan(self) -> SccSplitPlan:
        plan = load_split(self.cohort, self.base, config.base_splits_dir)
        return refolded(plan, self.folds) if self.folds else plan

    def plans(self) -> List[SccAugPlan]:
        base_plan = self.base_plan()
        return [scc_aug_plan(base_plan, aug, level, self.seed) for aug, level in aug_grid(self.augs, self.levels)]

    def run(self) -> List[SccAugPlan]:
        logger.header(f'Augmented-copy CanineSCC splits: {self.cohort} / {self.base}')
        logger.result('Base split', config.base_splits_dir / self.cohort / self.base)
        logger.result('Folds', f'{self.folds}, dev re-dealt inside the study' if self.folds else 'as in the base split')
        logger.result('Augmentations', ', '.join(self.augs))
        logger.result('Levels', ', '.join(f'{level}%' for level in self.levels))

        plans = self.plans()
        for aug in plans:
            refuse_existing(split_dir(aug.plan.cohort_name, aug.plan.spec.name), 'Augmented-copy split')

        logger.subsection('Writing')
        for aug in plans:
            plan = aug.plan
            path = write_split(plan, fields=AUG_ASSIGNMENT_FIELDS, extra={**aug.manifest(), 'clean_split': self.base})
            logger.result(
                plan.spec.name,
                f'dev {len(plan.dev_rows)} slides ({len(aug.copied)} copies, {len(aug.removed)} replaced) / '
                f'test {len(plan.test_rows)} slides  -> {path}',
                width=38
            )

        logger.success(f'{len(plans)} augmented-copy split(s) written')
        return plans
