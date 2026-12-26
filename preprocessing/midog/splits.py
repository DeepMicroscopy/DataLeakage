import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from data.utils.cohort import write_csv
from preprocessing.midog.cohort import ANNOTATED_SCANNERS, SCANNERS_BY_KEY
from preprocessing.midog.tiling import INDEX_CSV
from utils.config import config
from utils.logger import logger

TILE = 'tile'
CASE = 'case'
SCANNER = 'scanner'
UNITS = (TILE, CASE, SCANNER)

TEST = 'test'
DEV = 'dev'
TEST_FOLD = -1

ASSIGNMENTS_CSV = 'assignments.csv'
MANIFEST_JSON = 'manifest.json'
REPORT_TXT = 'splits_report.txt'
ASSIGNMENT_FIELDS = ('patch_id', 'case_id', 'scanner', 'n_mitosis', 'role', 'fold')

DEFAULT_HELD_OUT = 'aperio_cs2'

SUMMARIES = {
    TILE: 'patches are shuffled before splitting; train and test share ROIs',
    CASE: 'partitions are ROI-disjoint but still share scanners',
    SCANNER: 'partitions share nothing; test is an unseen acquisition domain',
}


@dataclass(frozen=True)
class MidogSplitSpec:
    name: str
    split_by: str = CASE
    k_folds: int = 5
    seed: int = 42
    test_fraction: float = 0.2
    test_seed: int = 1234
    held_out_scanner: Optional[str] = None

    def __post_init__(self):
        if self.split_by not in UNITS:
            raise ValueError(f"Unknown split_by '{self.split_by}'; expected one of {list(UNITS)}")
        if self.k_folds < 2:
            raise ValueError(f'k_folds must be >= 2, got {self.k_folds}')
        if not 0.0 <= self.test_fraction < 1.0:
            raise ValueError(f'test_fraction must be in [0, 1), got {self.test_fraction}')
        if self.split_by == SCANNER:
            held_out = self.held_out_scanner or DEFAULT_HELD_OUT
            if held_out not in SCANNERS_BY_KEY:
                raise ValueError(f"Unknown scanner '{held_out}'; expected one of {[s.key for s in ANNOTATED_SCANNERS]}")
            if not SCANNERS_BY_KEY[held_out].annotated:
                raise ValueError(
                    f"Scanner '{held_out}' has no annotations and cannot be a test domain")
        elif self.held_out_scanner:
            raise ValueError('held_out_scanner only applies to a scanner-wise split')

    @property
    def held_out(self) -> Optional[str]:
        return (self.held_out_scanner or DEFAULT_HELD_OUT) if self.split_by == SCANNER else None

    @property
    def summary(self) -> str:
        text = SUMMARIES[self.split_by]
        return f'{text} ({self.held_out} held out)' if self.held_out else text

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict) -> 'MidogSplitSpec':
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class MidogSplitPlan:
    spec: MidogSplitSpec
    cohort_name: str
    rows: List[dict]

    @property
    def test_rows(self) -> List[dict]:
        return [row for row in self.rows if row['role'] == TEST]

    @property
    def dev_rows(self) -> List[dict]:
        return [row for row in self.rows if row['role'] == DEV]

    def fold(self, index: int) -> Tuple[List[dict], List[dict]]:
        if not 0 <= index < self.spec.k_folds:
            raise IndexError(f'Fold {index} out of range for k_folds={self.spec.k_folds}')
        dev = self.dev_rows
        return (
            [row for row in dev if row['fold'] != index],
            [row for row in dev if row['fold'] == index]
        )

    def folds(self) -> Iterator[Tuple[int, List[dict], List[dict]]]:
        for index in range(self.spec.k_folds):
            train, val = self.fold(index)
            yield index, train, val


def read_index(patches_dir: Path) -> List[dict]:
    path = Path(patches_dir) / INDEX_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f'No patch index at {path}. Run "python main.py midog-tiling" first.')
    with open(path, encoding='utf-8', newline='') as handle:
        return [
            {
                **row,
                'case_id': int(row['case_id']),
                'n_mitosis': int(row['n_mitosis']),
                'n_hardneg': int(row['n_hardneg'])
            }
            for row in csv.DictReader(handle)
        ]


def balanced_buckets(
        groups: Dict[str, List[dict]],
        buckets: int,
        seed: int,
        stratify_by: Optional[str] = None
) -> Dict[str, int]:
    if len(groups) < buckets:
        raise ValueError(f'Only {len(groups)} group(s) available, cannot fill {buckets} buckets')

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    strata: Dict[str, List[str]] = defaultdict(list)
    for key in keys:
        label = groups[key][0][stratify_by] if stratify_by else ''
        strata[label].append(key)

    weight = {key: sum(row['n_mitosis'] for row in members) for key, members in groups.items()}
    mitosis_target = max(sum(weight.values()) / buckets, 1.0)
    size_target = max(sum(len(members) for members in groups.values()) / buckets, 1.0)

    totals = [0] * buckets
    sizes = [0] * buckets
    assignment: Dict[str, int] = {}

    def load(index: int) -> float:
        return totals[index] / mitosis_target + sizes[index] / size_target

    for label in sorted(strata):
        for key in sorted(strata[label], key=lambda k: -weight[k]):
            target = min(range(buckets), key=lambda i: (load(i), i))
            assignment[key] = target
            totals[target] += weight[key]
            sizes[target] += len(groups[key])
    return assignment


def _grouped(patches: List[dict], unit: str) -> Dict[str, List[dict]]:
    if unit == TILE:
        return {patch['patch_id']: [patch] for patch in patches}
    if unit == CASE:
        groups: Dict[str, List[dict]] = defaultdict(list)
        for patch in patches:
            groups[str(patch['case_id'])].append(patch)
        return dict(groups)
    raise ValueError(f'Cannot group by {unit}')


def _assign(patches: List[dict], role: str, fold: int) -> List[dict]:
    return [
        {
            'patch_id': patch['patch_id'],
            'case_id': patch['case_id'],
            'scanner': patch['scanner'],
            'n_mitosis': patch['n_mitosis'],
            'role': role, 'fold': fold
        }
        for patch in patches
    ]


def build_plan(patches: List[dict], spec: MidogSplitSpec, cohort_name: str = 'MIDOG2021') -> MidogSplitPlan:
    if spec.split_by == SCANNER:
        test = [patch for patch in patches if patch['scanner'] == spec.held_out]
        dev_pool = [patch for patch in patches if patch['scanner'] != spec.held_out]
        if not test:
            raise ValueError(f"No patches from scanner '{spec.held_out}' in the index")
        unit, stratify = CASE, SCANNER
    else:
        unit = spec.split_by
        stratify = SCANNER
        test, dev_pool = [], patches
        if spec.test_fraction:
            test_buckets = round(1 / spec.test_fraction)
            groups = _grouped(patches, unit)
            bucket = balanced_buckets(groups, test_buckets, spec.test_seed, stratify)
            test = [p for key, members in groups.items() if bucket[key] == 0 for p in members]
            dev_pool = [p for key, members in groups.items() if bucket[key] != 0 for p in members]

    dev_groups = _grouped(dev_pool, unit)
    dev_bucket = balanced_buckets(dev_groups, spec.k_folds, spec.seed, stratify)

    rows = _assign(test, TEST, TEST_FOLD)
    for key, members in dev_groups.items():
        rows.extend(_assign(members, DEV, dev_bucket[key]))
    rows.sort(key=lambda row: (row['role'] != TEST, row['fold'], row['patch_id']))
    return MidogSplitPlan(spec=spec, cohort_name=cohort_name, rows=rows)


def specs_from_config(overrides: Optional[dict] = None) -> List[MidogSplitSpec]:
    defaults = {
        'k_folds': config.get('midog.splits.k_folds', 5),
        'seed': config.get('midog.splits.seed', 42),
        'test_fraction': config.get('midog.splits.test_fraction', 0.2),
        'test_seed': config.get('midog.splits.test_seed', 1234),
    }
    defaults.update({k: v for k, v in (overrides or {}).items() if v is not None})

    experiments = config.get('midog.splits.experiments') or [
        {'name': 'tile-wise', 'split_by': TILE},
        {'name': 'case-wise', 'split_by': CASE},
        {'name': 'scanner-wise', 'split_by': SCANNER, 'held_out_scanner': DEFAULT_HELD_OUT},
    ]
    return [MidogSplitSpec(**{**defaults, **experiment}) for experiment in experiments]


def cohort_dir(cohort_name: str, out_root: Optional[Path] = None) -> Path:
    return (Path(out_root) if out_root else config.data_splits_dir) / cohort_name


def split_dir(cohort_name: str, split_name: str, out_root: Optional[Path] = None) -> Path:
    return cohort_dir(cohort_name, out_root) / split_name


def write_split(
        plan: MidogSplitPlan,
        out_root: Optional[Path] = None,
        fields: Sequence[str] = ASSIGNMENT_FIELDS,
        extra: Optional[dict] = None
) -> Path:
    directory = split_dir(plan.cohort_name, plan.spec.name, out_root)
    directory.mkdir(parents=True, exist_ok=True)

    write_csv(
        directory / ASSIGNMENTS_CSV, fields,
        [[row[field] for field in fields] for row in plan.rows]
    )

    manifest = {
        'spec': plan.spec.to_dict(),
        'summary': plan.spec.summary,
        'cohort_name': plan.cohort_name,
        'created': datetime.now().isoformat(timespec='seconds'),
        'patches': len(plan.rows),
        'cases': len({row['case_id'] for row in plan.rows}),
        'mitoses': sum(row['n_mitosis'] for row in plan.rows),
        'test_patches': len(plan.test_rows),
        'shared_cases': shared_cases(plan),
        **(extra or {}),
    }
    with open(directory / MANIFEST_JSON, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    return directory


def load_split(
        cohort_name: str,
        split_name: str,
        out_root: Optional[Path] = None
) -> MidogSplitPlan:
    directory = split_dir(cohort_name, split_name, out_root)
    manifest_path = directory / MANIFEST_JSON
    assignments_path = directory / ASSIGNMENTS_CSV

    for path in (manifest_path, assignments_path):
        if not path.is_file():
            raise FileNotFoundError(f'No split at {directory} (missing {path.name})')

    with open(manifest_path, encoding='utf-8') as handle:
        manifest = json.load(handle)
    with open(assignments_path, encoding='utf-8', newline='') as handle:
        rows = [
            {
                **row,
                'case_id': int(row['case_id']),
                'n_mitosis': int(row['n_mitosis']),
                'fold': int(row['fold'])
            }
            for row in csv.DictReader(handle)
        ]

    return MidogSplitPlan(
        spec=MidogSplitSpec.from_dict(manifest['spec']),
        cohort_name=manifest['cohort_name'],
        rows=rows
    )


def shared_cases(plan: MidogSplitPlan) -> Dict[str, int]:
    test_cases = {row['case_id'] for row in plan.test_rows}
    dev_cases = {row['case_id'] for row in plan.dev_rows}
    per_fold = [
        len({row['case_id'] for row in train} & {row['case_id'] for row in val})
        for _, train, val in plan.folds()
    ]
    return {
        'train_val_mean': round(sum(per_fold) / len(per_fold), 1) if per_fold else 0,
        'train_val_max': max(per_fold) if per_fold else 0,
        'dev_test': len(test_cases & dev_cases),
    }


def report_lines(plans: Sequence[MidogSplitPlan]) -> List[str]:
    header = (f'{"split":<14} {"unit":<8} {"patches":>9} {"cases":>6} {"mitoses":>8} '
              f'{"test pat":>9} {"test mit":>9} {"shared dev/test":>16} {"shared tr/val":>14}')
    lines = ['MIDOG split report', '=' * len(header), '', header]
    for plan in plans:
        leak = shared_cases(plan)
        lines.append(
            f'{plan.spec.name:<14} {plan.spec.split_by:<8} {len(plan.rows):>9,} '
            f'{len({r["case_id"] for r in plan.rows}):>6} '
            f'{sum(r["n_mitosis"] for r in plan.rows):>8} '
            f'{len(plan.test_rows):>9,} '
            f'{sum(r["n_mitosis"] for r in plan.test_rows):>9} '
            f'{leak["dev_test"]:>16} {leak["train_val_mean"]:>14}'
        )

    for plan in plans:
        lines += ['', f'{plan.spec.name}: {plan.spec.summary}']
        for index, train, val in plan.folds():
            scanners = Counter(row['scanner'] for row in val)
            lines.append(
                f'  fold {index}  train {len(train):>7,} patches / '
                f'{sum(r["n_mitosis"] for r in train):>4} mitoses   '
                f'val {len(val):>7,} / {sum(r["n_mitosis"] for r in val):>4}   '
                f'val scanners: ' + ', '.join(f'{k} {v}' for k, v in sorted(scanners.items())))
    return lines


class MidogSplitBuilder:
    def __init__(
            self,
            cohort: str = 'MIDOG2021',
            specs: Optional[List[MidogSplitSpec]] = None,
            patches_root: Optional[Path] = None,
            out_root: Optional[Path] = None,
    ):
        self.cohort_name = cohort
        self.specs = specs or specs_from_config()
        self.patches_dir = (Path(patches_root) if patches_root else config.cache_dir / 'patches' / cohort)
        self.out_root = Path(out_root) if out_root else None

    def run(self) -> List[MidogSplitPlan]:
        patches = read_index(self.patches_dir)
        logger.header(f'Building {len(self.specs)} MIDOG split(s) from {len(patches):,} patches')
        logger.result('Patch index', self.patches_dir / INDEX_CSV)

        plans = []
        for spec in self.specs:
            plan = build_plan(patches, spec, self.cohort_name)
            directory = write_split(plan, self.out_root)
            logger.result(spec.name, directory)
            plans.append(plan)

        lines = report_lines(plans)
        path = cohort_dir(self.cohort_name, self.out_root) / REPORT_TXT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        logger.subsection('Split summary')
        logger.print('\n'.join(lines[3:len(self.specs) + 4]))
        logger.result('Report', path)
        return plans
