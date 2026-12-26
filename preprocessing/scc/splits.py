import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from data.utils.cohort import write_csv
from preprocessing.scc.cohort import SCANNER_KEYS, SccCohort, Slide, scanner_for
from utils.config import config
from utils.logger import logger

TILE = 'tile'
SLIDE = 'slide'
SAMPLE = 'sample'
SCANNER = 'scanner'
UNITS = (TILE, SLIDE, SAMPLE, SCANNER)

TEST = 'test'
DEV = 'dev'
TEST_FOLD = -1

ASSIGNMENTS_CSV = 'assignments.csv'
MANIFEST_JSON = 'manifest.json'
REPORT_TXT = 'splits_report.txt'

ASSIGNMENT_FIELDS = (
    'bag_id', 'slide_key', 'file_name', 'sample_id', 'scanner',
    'width', 'height', 'mpp', 'n_annotations', 'tumour_area',
    'unit', 'role', 'fold'
)

DEFAULT_HELD_OUT = 'gt450'

GROUP_FIELD = {SLIDE: 'slide_key', SAMPLE: 'sample_id', SCANNER: 'scanner'}

SUMMARIES = {
    TILE: 'one slide is shattered into pseudo-bags; sample, slide and scanner all cross',
    SLIDE: "slides are disjoint, but a slide's four other scans are the same section",
    SAMPLE: 'sample-disjoint and scanner-shared; the tissue is genuinely unseen',
    SCANNER: 'the held-out scanner is test-only; dev mixes the other four in every fold '
             'and shares tissue, so the acquisition shift is read at test',
}

CROSSES: Dict[str, Tuple[str, ...]] = {
    TILE: (SLIDE, SAMPLE, SCANNER),
    SLIDE: (SAMPLE, SCANNER),
    SAMPLE: (SCANNER,),
    SCANNER: (SLIDE, SAMPLE, SCANNER),
}

LEAK_AXES = (SLIDE, SAMPLE, SCANNER)


@dataclass(frozen=True)
class SccSplitSpec:
    name: str
    split_by: str = SAMPLE
    k_folds: int = 5
    seed: int = 42
    test_fraction: float = 0.2
    test_seed: int = 1234
    held_out_scanner: Optional[str] = None
    min_bag_tiles: int = 8

    def __post_init__(self):
        if self.split_by not in UNITS:
            raise ValueError(
                f"Unknown split_by '{self.split_by}'; expected one of {list(UNITS)}")
        if self.k_folds < 2:
            raise ValueError(f'k_folds must be >= 2, got {self.k_folds}')
        if not 0.0 <= self.test_fraction < 1.0:
            raise ValueError(f'test_fraction must be in [0, 1), got {self.test_fraction}')
        if self.min_bag_tiles < 1:
            raise ValueError(f'min_bag_tiles must be >= 1, got {self.min_bag_tiles}')
        if self.split_by == SCANNER:
            scanner_for(self.held_out_scanner or DEFAULT_HELD_OUT)
        elif self.held_out_scanner:
            raise ValueError('held_out_scanner only applies to a scanner-wise split')

    @property
    def held_out(self) -> Optional[str]:
        return (self.held_out_scanner or DEFAULT_HELD_OUT) if self.split_by == SCANNER else None

    @property
    def crosses(self) -> Tuple[str, ...]:
        return CROSSES[self.split_by]

    @property
    def test_buckets(self) -> int:
        return round(1 / self.test_fraction) if self.test_fraction else 0

    @property
    def bags_per_slide(self) -> int:
        if self.split_by != TILE:
            return 1
        return self.k_folds + (1 if self.test_fraction else 0)

    @property
    def summary(self) -> str:
        text = SUMMARIES[self.split_by]
        return f'{text} ({self.held_out} held out)' if self.held_out else text

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict) -> 'SccSplitSpec':
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class SccSplitPlan:
    spec: SccSplitSpec
    cohort_name: str
    rows: List[dict]

    @property
    def test_rows(self) -> List[dict]:
        return [row for row in self.rows if row['role'] == TEST]

    @property
    def dev_rows(self) -> List[dict]:
        return [row for row in self.rows if row['role'] == DEV]

    @property
    def fold_count(self) -> int:
        folds = {row['fold'] for row in self.dev_rows}
        return max(folds) + 1 if folds else 0

    def fold(self, index: int) -> Tuple[List[dict], List[dict]]:
        if not 0 <= index < self.fold_count:
            raise IndexError(f'Fold {index} out of range for {self.fold_count} folds')
        dev = self.dev_rows
        return (
            [row for row in dev if row['fold'] != index],
            [row for row in dev if row['fold'] == index]
        )

    def folds(self) -> Iterator[Tuple[int, List[dict], List[dict]]]:
        for index in range(self.fold_count):
            train, val = self.fold(index)
            yield index, train, val


def tile_shard(spec: SccSplitSpec, slide_key: str, tile_id) -> Tuple[str, int]:
    digest = hashlib.sha256(f'{spec.seed}:{slide_key}:{tile_id}'.encode()).digest()
    draw = int.from_bytes(digest[:8], 'big') / 2 ** 64

    if draw < spec.test_fraction:
        return TEST, TEST_FOLD

    reach = (draw - spec.test_fraction) / (1 - spec.test_fraction)
    return DEV, min(int(reach * spec.k_folds), spec.k_folds - 1)


def bag_shard(spec: SccSplitSpec, row: dict, tile_ids: Sequence) -> List:
    if spec.split_by != TILE:
        return list(tile_ids)
    target = (row['role'], int(row['fold']))
    return [
        tile_id for tile_id in tile_ids
        if tile_shard(spec, row['slide_key'], tile_id) == target
    ]


def bag_tiles(spec: SccSplitSpec, row: dict, tile_ids: Sequence) -> List:
    tiles = bag_shard(spec, row, tile_ids)
    return tiles if len(tiles) >= spec.min_bag_tiles else []


def bag_id(slide_key: str, role: str, fold: int, unit: str) -> str:
    if unit != TILE:
        return slide_key
    return f'{slide_key}#{role}' if fold == TEST_FOLD else f'{slide_key}#{role}{fold}'


def _group_key(slide: Slide, unit: str) -> str:
    if unit == SLIDE:
        return slide.key
    if unit == SAMPLE:
        return slide.sample_id
    if unit == SCANNER:
        return slide.scanner.key
    raise ValueError(f'Cannot group by {unit}')


def group_slides(slides: List[Slide], unit: str) -> Dict[str, List[Slide]]:
    groups: Dict[str, List[Slide]] = defaultdict(list)
    for slide in slides:
        groups[_group_key(slide, unit)].append(slide)
    return dict(groups)


def balanced_buckets(groups: Dict[str, List[Slide]], buckets: int, seed: int) -> Dict[str, int]:
    if len(groups) < buckets:
        raise ValueError(f'Only {len(groups)} group(s) available, cannot fill {buckets} buckets')

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    weight = {
        key: sum(slide.tumour_area for slide in members)
        for key, members in groups.items()
    }
    area_target = max(sum(weight.values()) / buckets, 1.0)
    size_target = max(sum(len(members) for members in groups.values()) / buckets, 1.0)

    totals = [0.0] * buckets
    sizes = [0] * buckets
    assignment: Dict[str, int] = {}

    def load(index: int) -> float:
        return totals[index] / area_target + sizes[index] / size_target

    for key in sorted(keys, key=lambda k: -weight[k]):
        target = min(range(buckets), key=lambda i: (load(i), i))
        assignment[key] = target
        totals[target] += weight[key]
        sizes[target] += len(groups[key])
    return assignment


def _rows_for(slides: List[Slide], unit: str, role: str, fold: int) -> List[dict]:
    return [{**slide.row(),
             'bag_id': bag_id(slide.key, role, fold, unit),
             'unit': unit,
             'role': role,
             'fold': fold}
            for slide in slides]


def _tile_rows(slides: List[Slide], spec: SccSplitSpec) -> List[dict]:
    partitions = [(DEV, fold) for fold in range(spec.k_folds)]
    if spec.test_fraction:
        partitions.append((TEST, TEST_FOLD))
    return [row
            for role, fold in partitions
            for row in _rows_for(slides, TILE, role, fold)]


def _scanner_rows(slides: List[Slide], spec: SccSplitSpec) -> List[dict]:
    test = [slide for slide in slides if slide.scanner.key == spec.held_out]
    if not test:
        raise ValueError(f"No slides from scanner '{spec.held_out}' in the cohort")

    dev = [slide for slide in slides if slide.scanner.key != spec.held_out]
    rows = _rows_for(test, SCANNER, TEST, TEST_FOLD)

    for key in SCANNER_KEYS:
        if key == spec.held_out:
            continue
        owned = [slide for slide in dev if slide.scanner.key == key]
        if not owned:
            continue

        groups = {slide.key: [slide] for slide in owned}
        fold_of = balanced_buckets(groups, spec.k_folds, spec.seed)
        for slide in owned:
            rows.extend(_rows_for([slide], SCANNER, DEV, fold_of[slide.key]))
    return rows


def _group_rows(slides: List[Slide], spec: SccSplitSpec) -> List[dict]:
    unit = spec.split_by
    test: List[Slide] = []
    dev = slides

    if spec.test_fraction:
        groups = group_slides(slides, unit)
        bucket = balanced_buckets(groups, spec.test_buckets, spec.test_seed)
        test = [s for key, members in groups.items() if bucket[key] == 0 for s in members]
        dev = [s for key, members in groups.items() if bucket[key] != 0 for s in members]

    dev_groups = group_slides(dev, unit)
    fold_of = balanced_buckets(dev_groups, spec.k_folds, spec.seed)

    rows = _rows_for(test, unit, TEST, TEST_FOLD)
    for key, members in dev_groups.items():
        rows.extend(_rows_for(members, unit, DEV, fold_of[key]))
    return rows


def build_plan(slides: List[Slide], spec: SccSplitSpec, cohort_name: str = 'CanineSCC') -> SccSplitPlan:
    if spec.split_by == TILE:
        rows = _tile_rows(slides, spec)
    elif spec.split_by == SCANNER:
        rows = _scanner_rows(slides, spec)
    else:
        rows = _group_rows(slides, spec)

    rows.sort(key=lambda row: (row['role'] != TEST, row['fold'], row['sample_id'], row['scanner']))
    return SccSplitPlan(spec=spec, cohort_name=cohort_name, rows=rows)


def _axis_values(rows: List[dict], axis: str) -> set:
    return {row[GROUP_FIELD[axis]] for row in rows}


def leakage(plan: SccSplitPlan) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for axis in LEAK_AXES:
        test = _axis_values(plan.test_rows, axis)
        dev = _axis_values(plan.dev_rows, axis)
        per_fold = [len(_axis_values(train, axis) & _axis_values(val, axis))
                    for _, train, val in plan.folds()]
        out[axis] = {
            'dev_test': len(test & dev),
            'train_val_mean': round(sum(per_fold) / len(per_fold), 1) if per_fold else 0.0,
            'train_val_max': max(per_fold) if per_fold else 0,
            'expected': axis in plan.spec.crosses,
        }
    return out


def violations(plan: SccSplitPlan) -> List[str]:
    measured = leakage(plan)
    return [axis for axis in LEAK_AXES
            if not measured[axis]['expected']
            and (measured[axis]['dev_test'] or measured[axis]['train_val_max'])]


def notes(plan: SccSplitPlan, slides: List[Slide]) -> List[str]:
    spec = plan.spec
    per_sample = Counter(slide.sample_id for slide in slides)
    lines: List[str] = []

    if spec.split_by == TILE:
        shards = spec.bags_per_slide
        lines.append(
            f'each slide is cut into {shards} pseudo-bags, so a slide needs '
            f'{shards * spec.min_bag_tiles:,}+ tiles to keep every shard above '
            f'min_bag_tiles={spec.min_bag_tiles}')
        lines.append(
            f'this rung trains on {shards}x more bags per slide than the others; '
            f'budget training in gradient steps, not epochs, to keep it comparable')

    if spec.split_by == SLIDE:
        multi = [s for s, n in per_sample.items() if n > 1]
        lines.append(
            f'{len(multi):,} of {len(per_sample):,} samples carry >1 slide '
            f'(up to {max(per_sample.values())}); those extra slides are re-scans of '
            f'the same section, not new tissue, so this rung leaks the test tissue '
            f'almost as completely as tile-wise does')

    if spec.split_by == SAMPLE:
        scanners = Counter(row['scanner'] for row in plan.test_rows)
        lines.append(
            f'test holds {len(_axis_values(plan.test_rows, SAMPLE))} unseen samples '
            f'across {len(scanners)} scanners ({", ".join(sorted(scanners))}); '
            f'scanner stays shared by design, which is what makes this the reference rung')

    if spec.split_by == SCANNER:
        shared = leakage(plan)[SAMPLE]['dev_test']
        per_fold = Counter()
        for _, _, val in plan.folds():
            per_fold[len(_axis_values(val, SCANNER))] += 1
        lines.append(
            f'every one of the {shared} test samples also appears in dev on another '
            f'scanner, so the dev folds are not a generalisation estimate; the acquisition '
            f'shift is what the {spec.held_out} test set measures')
        lines.append(
            f'{plan.fold_count} dev folds, each carrying '
            f'{", ".join(f"{n} scanner(s) in {c} fold(s)" for n, c in sorted(per_fold.items()))}; '
            f'the dev scanners are spread across the folds rather than held out one at a time')

    return lines


def specs_from_config(overrides: Optional[dict] = None) -> List[SccSplitSpec]:
    defaults = {
        'k_folds': config.get('scc.splits.k_folds', 5),
        'seed': config.get('scc.splits.seed', 42),
        'test_fraction': config.get('scc.splits.test_fraction', 0.2),
        'test_seed': config.get('scc.splits.test_seed', 1234),
        'min_bag_tiles': config.get('scc.splits.min_bag_tiles', 16),
    }
    defaults.update({k: v for k, v in (overrides or {}).items() if v is not None})

    experiments = config.get('scc.splits.experiments') or [
        {'name': 'tile-wise', 'split_by': TILE},
        {'name': 'slide-wise', 'split_by': SLIDE},
        {'name': 'sample-wise', 'split_by': SAMPLE},
        {'name': 'scanner-wise', 'split_by': SCANNER, 'held_out_scanner': DEFAULT_HELD_OUT},
    ]

    specs = []
    for experiment in experiments:
        values = {**defaults, **experiment}
        if values.get('split_by') != SCANNER:
            values.pop('held_out_scanner', None)
        specs.append(SccSplitSpec(**values))

    names = [spec.name for spec in specs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate split names in config: {', '.join(duplicates)}")
    return specs


def cohort_dir(cohort_name: str, out_root: Optional[Path] = None) -> Path:
    return (Path(out_root) if out_root else config.data_splits_dir) / cohort_name


def split_dir(cohort_name: str, split_name: str, out_root: Optional[Path] = None) -> Path:
    return cohort_dir(cohort_name, out_root) / split_name


def write_split(
        plan: SccSplitPlan,
        out_root: Optional[Path] = None,
        fields: Sequence[str] = ASSIGNMENT_FIELDS,
        extra: Optional[dict] = None
) -> Path:
    directory = split_dir(plan.cohort_name, plan.spec.name, out_root)
    directory.mkdir(parents=True, exist_ok=True)

    write_csv(directory / ASSIGNMENTS_CSV, fields,
              [[row[field] for field in fields] for row in plan.rows])

    manifest = {
        'spec': plan.spec.to_dict(),
        'summary': plan.spec.summary,
        'crosses': list(plan.spec.crosses),
        'cohort_name': plan.cohort_name,
        'created': datetime.now().isoformat(timespec='seconds'),
        'bags': len(plan.rows),
        'slides': len(_axis_values(plan.rows, SLIDE)),
        'samples': len(_axis_values(plan.rows, SAMPLE)),
        'folds': plan.fold_count,
        'test_bags': len(plan.test_rows),
        'leakage': leakage(plan),
        'violations': violations(plan),
        **(extra or {}),
    }
    with open(directory / MANIFEST_JSON, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    return directory


def load_split(cohort_name: str, split_name: str,
               out_root: Optional[Path] = None) -> SccSplitPlan:
    directory = split_dir(cohort_name, split_name, out_root)
    manifest_path = directory / MANIFEST_JSON
    assignments_path = directory / ASSIGNMENTS_CSV

    for path in (manifest_path, assignments_path):
        if not path.is_file():
            raise FileNotFoundError(f'No split at {directory} (missing {path.name})')

    with open(manifest_path, encoding='utf-8') as handle:
        manifest = json.load(handle)
    with open(assignments_path, encoding='utf-8', newline='') as handle:
        rows = [{**row,
                 'width': int(row['width']),
                 'height': int(row['height']),
                 'mpp': float(row['mpp']),
                 'n_annotations': int(row['n_annotations']),
                 'tumour_area': float(row['tumour_area']),
                 'fold': int(row['fold'])}
                for row in csv.DictReader(handle)]

    return SccSplitPlan(spec=SccSplitSpec.from_dict(manifest['spec']),
                        cohort_name=manifest['cohort_name'],
                        rows=rows)


def list_splits(cohort_name: str, out_root: Optional[Path] = None) -> List[str]:
    root = cohort_dir(cohort_name, out_root)
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir() if (path / MANIFEST_JSON).is_file())


def report_lines(plans: Sequence[SccSplitPlan], slides: List[Slide]) -> List[str]:
    header = (f'{"split":<14} {"unit":<8} {"bags":>7} {"folds":>6} {"test":>6} '
              f'{"slide":>13} {"sample":>13} {"scanner":>13}')
    lines = [
        'CanineSCC split report',
        '=' * len(header),
        '',
        f'{len(slides)} slides = {len({s.sample_id for s in slides})} samples '
        f'x {len({s.scanner.key for s in slides})} scanners (crossed, not nested)',
        '',
        'Leakage columns are values shared across the dev/test boundary, as '
        'dev_test (train_val mean).',
        'A rung is behaving when only the axes it declares as crossing are non-zero.',
        '',
        header,
    ]

    for plan in plans:
        measured = leakage(plan)
        cells = []
        for axis in LEAK_AXES:
            shared = measured[axis]
            crossed = shared['dev_test'] or shared['train_val_max']
            mark = '!' if crossed and not shared['expected'] else ''
            cells.append(f'{int(shared["dev_test"])}{mark} ({shared["train_val_mean"]:g})')
        lines.append(
            f'{plan.spec.name:<14} {plan.spec.split_by:<8} {len(plan.rows):>7,} '
            f'{plan.fold_count:>6} {len(plan.test_rows):>6,} '
            + ' '.join(f'{cell:>13}' for cell in cells))

    lines += ['', "'!' marks an axis crossing that the rung did not declare -- a bug, not a finding."]

    for plan in plans:
        lines += ['', f'{plan.spec.name}: {plan.spec.summary}']
        for line in notes(plan, slides):
            lines.append(f'  - {line}')
        for index, train, val in plan.folds():
            val_scanners = Counter(row['scanner'] for row in val)
            lines.append(
                f'  fold {index}  train {len(train):>5,} bags / '
                f'{len(_axis_values(train, SAMPLE)):>2} samples   '
                f'val {len(val):>5,} / {len(_axis_values(val, SAMPLE)):>2}   '
                f'val scanners: ' + ', '.join(f'{k} {v}' for k, v in sorted(val_scanners.items())))
        broken = violations(plan)
        if broken:
            lines.append(f'  !! undeclared leak on: {", ".join(broken)}')

    return lines


class SccSplitBuilder:
    def __init__(
            self,
            cohort: str = 'CanineSCC',
            specs: Optional[List[SccSplitSpec]] = None,
            data_root: Optional[Path] = None,
            out_root: Optional[Path] = None,
            scanners: Optional[List[str]] = None,
            downloaded_only: bool = False,
    ):
        self.cohort_name = cohort
        self.cohort = SccCohort(cohort, root=data_root)
        self.specs = specs if specs is not None else specs_from_config()
        self.out_root = Path(out_root) if out_root else None
        self.scanners = scanners
        self.downloaded_only = downloaded_only

    def load_slides(self) -> List[Slide]:
        slides = self.cohort.select(scanners=self.scanners,
                                    downloaded_only=self.downloaded_only)
        if not slides:
            raise ValueError(f'No slides selected from {self.cohort.directory}')

        gaps = self.cohort.grid_gaps()
        if gaps and not self.scanners:
            logger.warning(
                f'{len(gaps)} of the {len(self.cohort.samples) * len(SCANNER_KEYS)} '
                f'sample x scanner cells are missing; scanner-wise folds will be uneven')
        return slides

    def run(self) -> List[SccSplitPlan]:
        logger.header(f'Cohort Splits: {self.cohort_name}')

        logger.step(1, 3, f'Loading annotations from {self.cohort.directory}')
        slides = self.load_slides()
        logger.success(
            f'Loaded {len(slides):,} slides: '
            f'{len({s.sample_id for s in slides})} samples x '
            f'{len({s.scanner.key for s in slides})} scanners, '
            f'{sum(s.n_annotations for s in slides):,} polygons')

        logger.step(2, 3, f'Building {len(self.specs)} split scheme(s)')
        plans = []
        for spec in self.specs:
            try:
                plan = build_plan(slides, spec, self.cohort_name)
            except ValueError as error:
                logger.warning(f"Skipping '{spec.name}': {error}")
                continue
            logger.result(spec.name, write_split(plan, self.out_root), width=20)
            plans.append(plan)

        if not plans:
            raise ValueError(f'No split scheme is feasible for {self.cohort_name}')

        logger.step(3, 3, 'Writing split report')
        lines = report_lines(plans, slides)
        path = cohort_dir(self.cohort_name, self.out_root) / REPORT_TXT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        logger.subsection('Split summary')
        logger.print('\n'.join(lines))
        logger.result('Report', path)
        logger.success('Splits written')
        return plans
