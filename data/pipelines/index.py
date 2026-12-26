import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from data.pipelines.cache import UNREADABLE, save_npz, unreadable
from data.pipelines.spec import MILSpec
from data.splits import DEV, TEST, SplitPlan, SplitSpec, load_split, tile_keys, tile_shard
from data.splits.schemes import TILE
from data.utils.cohort import LABEL_FIELD, class_key, project_label
from preprocessing.features import FEATURES
from preprocessing.tiling import COORDS
from utils.logger import logger

MISSING_FEATURES = 'missing_features'
THIN_BAG = 'thin_bag'
DROP_REASONS = {
    MISSING_FEATURES: 'no feature file for this slide, extraction did not reach it',
    THIN_BAG: 'fewer tiles than min_bag_tiles once the shard was taken',
}

STRING_FIELDS = (
    'bag_id', 'file_id', 'slide_key',
    'file_name', 'project_id', 'case_id',
    'tissue', 'institution', 'role'
)

INT_FIELDS = ('label', 'fold')


@dataclass(frozen=True)
class BagRef:
    bag_id: str
    file_id: str
    slide_key: str
    file_name: str
    path: Path
    positions: np.ndarray
    label: int
    project_id: str
    case_id: str
    tissue: str
    institution: str
    role: str
    fold: int

    @property
    def n_tiles(self) -> int:
        return len(self.positions)


@dataclass
class BagIndex:
    spec: SplitSpec
    cohort: str
    encoder: str
    classes: Tuple[str, ...]
    embed_dim: int
    bags: List[BagRef]
    dropped: Dict[str, int]

    def __len__(self) -> int:
        return len(self.bags)

    @property
    def dev(self) -> List[BagRef]:
        return [bag for bag in self.bags if bag.role == DEV]

    @property
    def test(self) -> List[BagRef]:
        return [bag for bag in self.bags if bag.role == TEST]

    def fold(self, index: int) -> Tuple[List[BagRef], List[BagRef]]:
        if not 0 <= index < self.spec.k_folds:
            raise IndexError(f'Fold {index} out of range for k_folds={self.spec.k_folds}')
        dev = self.dev
        return (
            [bag for bag in dev if bag.fold != index],
            [bag for bag in dev if bag.fold == index]
        )

    def folds(self):
        for index in range(self.spec.k_folds):
            train, val = self.fold(index)
            yield index, train, val

    def class_counts(self, bags: Optional[Sequence[BagRef]] = None) -> Dict[str, int]:
        counts = {name: 0 for name in self.classes}
        for bag in (self.bags if bags is None else bags):
            counts[self.classes[bag.label]] += 1
        return counts


def class_names(rows: Sequence[dict], label_by: str = LABEL_FIELD) -> Tuple[str, ...]:
    return tuple(sorted({class_key(row, label_by) for row in rows}))


def feature_stem(row: dict) -> str:
    return row.get('slide_key') or Path(row['file_name']).stem


def feature_path(features: Path, row: dict) -> Path:
    stem = feature_stem(row)
    direct = features / f'{stem}.h5'
    if direct.is_file():
        return direct
    return features.parent / project_label(row['project_id']) / features.name / f'{stem}.h5'


def _shard_positions(
        spec: SplitSpec,
        file_id: str,
        keys: Sequence[str]
) -> Dict[Tuple[str, int], List[int]]:
    buckets: Dict[Tuple[str, int], List[int]] = {}
    for position, key in enumerate(keys):
        buckets.setdefault(tile_shard(spec, file_id, key), []).append(position)
    return buckets


def _read_geometry(path: Path, want_coords: bool) -> Tuple[int, int, Optional[np.ndarray]]:
    with h5py.File(path, 'r') as handle:
        n_patches, embed_dim = handle[FEATURES].shape
        coords = handle[COORDS][:] if want_coords else None
    return int(n_patches), int(embed_dim), coords


def build_index(plan: SplitPlan, features: Path, cohort: str, encoder: str) -> BagIndex:
    spec = plan.spec
    classes = class_names(plan.rows, spec.label_by)
    labels = {name: index for index, name in enumerate(classes)}
    tile_level = spec.split_by == TILE

    by_slide: Dict[str, List[dict]] = {}
    for row in plan.rows:
        by_slide.setdefault(row['file_id'], []).append(row)

    bags: List[BagRef] = []
    dropped = {reason: 0 for reason in DROP_REASONS}
    embed_dim = 0

    for file_id, rows in by_slide.items():
        slide_key = feature_stem(rows[0])
        path = feature_path(features, rows[0])
        if not path.is_file():
            dropped[MISSING_FEATURES] += len(rows)
            continue

        n_patches, dim, coords = _read_geometry(path, want_coords=tile_level)
        embed_dim = embed_dim or dim
        if dim != embed_dim:
            raise ValueError(f'{path.name} is {dim}-d but the cohort is {embed_dim}-d')

        shards = _shard_positions(spec, file_id, tile_keys(coords)) if tile_level else None

        for row in rows:
            if tile_level:
                positions = shards.get((row['role'], int(row['fold'])), [])
            else:
                positions = range(n_patches)

            if len(positions) < spec.min_bag_tiles:
                dropped[THIN_BAG] += 1
                continue

            bags.append(BagRef(
                bag_id=row['bag_id'],
                file_id=file_id,
                slide_key=slide_key,
                file_name=row['file_name'],
                path=path,
                positions=np.asarray(positions, dtype=np.int64),
                label=labels[class_key(row, spec.label_by)],
                project_id=row['project_id'],
                case_id=row['case_id'],
                tissue=row.get('tissue', ''),
                institution=row['institution'],
                role=row['role'],
                fold=int(row['fold']),
            ))

    bags.sort(key=lambda bag: bag.bag_id)
    return BagIndex(
        spec=spec, cohort=cohort, encoder=encoder,
        classes=classes, embed_dim=embed_dim, bags=bags, dropped=dropped
    )


def save_index(index: BagIndex, path: Path, cohort_hash: str):
    meta = {
        'cohort': index.cohort, 'encoder': index.encoder, 'cohort_hash': cohort_hash,
        'spec': index.spec.to_dict(), 'classes': list(index.classes),
        'embed_dim': index.embed_dim, 'dropped': index.dropped,
    }
    lengths = [bag.n_tiles for bag in index.bags]
    columns = {
        field: np.array([getattr(bag, field) for bag in index.bags])
        for field in STRING_FIELDS
    }
    columns.update(
        {
            field: np.array([getattr(bag, field) for bag in index.bags], dtype=np.int64)
            for field in INT_FIELDS
        }
    )

    save_npz(
        path,
        meta=np.array(json.dumps(meta)),
        offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
        positions=(
            np.concatenate([bag.positions for bag in index.bags]) if index.bags else np.empty(0, dtype=np.int64)
        ),
        **columns,
    )


def load_index(path: Path, features: Path, spec: SplitSpec, cohort_hash: str) -> Optional[BagIndex]:
    if not path.is_file():
        return None

    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['meta']))
            if meta['cohort_hash'] != cohort_hash or meta['spec'] != spec.to_dict():
                return None

            offsets, positions = data['offsets'], data['positions']
            columns = {
                field: data[field] for field in STRING_FIELDS + INT_FIELDS
                if field in data
            }
    except UNREADABLE as error:
        return unreadable(path, error)

    bags = []
    for i in range(len(columns['bag_id'])):
        values = {
            field: str(columns[field][i])
            for field in STRING_FIELDS if field in columns
        }
        values.setdefault('tissue', '')
        values['slide_key'] = feature_stem(values)
        bags.append(
            BagRef(
                path=feature_path(features, values),
                positions=positions[offsets[i]:offsets[i + 1]],
                **values,
                **{field: int(columns[field][i]) for field in INT_FIELDS},
            )
        )

    return BagIndex(
        spec=spec, cohort=meta['cohort'], encoder=meta['encoder'],
        classes=tuple(meta['classes']), embed_dim=meta['embed_dim'],
        bags=bags, dropped=meta['dropped']
    )


def bag_index(spec: Optional[MILSpec] = None, force: bool = False, quiet: bool = False) -> BagIndex:
    spec = spec or MILSpec.from_config()
    plan = load_split(spec.cohort, spec.split, spec.splits_root)
    features, path = spec.features_dir, spec.index_path

    index = None if force else load_index(path, features, plan.spec, plan.cohort_hash)
    if index is None:
        siblings = features.parent.glob(f'*/{features.name}/*.h5')
        if not any(features.glob('*.h5')) and not any(siblings):
            raise FileNotFoundError(f'No feature files in {features}.')
        index = build_index(plan, features, spec.cohort, spec.encoder)
        if not index.bags:
            raise ValueError(
                f'Split {spec.split!r} produced no usable bags from {features} -- '
                f'{index.dropped[MISSING_FEATURES]:,} row(s) had no feature file and '
                f'{index.dropped[THIN_BAG]:,} bag(s) fell under '
                f'min_bag_tiles={plan.spec.min_bag_tiles}'
            )
        save_index(index, path, plan.cohort_hash)

    if not quiet:
        report(index, spec, path)
    return index


def report(index: BagIndex, spec: MILSpec, path: Path):
    logger.subsection(f'Bags | {spec.cohort} / {spec.split} / {spec.encoder}')
    logger.result('Scheme', f'{index.spec.split_by} -- {index.spec.scheme.summary}')
    logger.result('Classes', ', '.join(f'{name}={i}' for i, name in enumerate(index.classes)))
    logger.result('Embedding', f'{index.embed_dim}-d')
    logger.result('Bags dev / test', f'{len(index.dev):,} / {len(index.test):,}')
    logger.result('Class balance', ', '.join(f'{k} {v:,}' for k, v in index.class_counts().items()))

    sizes = sorted(bag.n_tiles for bag in index.bags)
    logger.result('Tiles per bag',
                  f'min {sizes[0]:,} / median {sizes[len(sizes) // 2]:,} / max {sizes[-1]:,}')
    logger.result('Tiles total', f'{sum(sizes):,}')

    for reason, count in index.dropped.items():
        if count:
            logger.warning(f'{count:,} bag(s) dropped -- {DROP_REASONS[reason]}')
    logger.result('Index', path)
