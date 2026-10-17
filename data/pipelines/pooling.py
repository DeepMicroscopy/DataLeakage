import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from tqdm import tqdm

from data.pipelines.cache import UNREADABLE, save_npz, unreadable
from data.pipelines.dataset import PooledDataset
from data.pipelines.index import BagIndex, BagRef
from data.pipelines.spec import MILSpec
from preprocessing.features import FEATURES
from utils.logger import logger

READ_CHUNK = 8192


@dataclass
class PooledBags:
    matrix: np.ndarray
    rows: Dict[str, int]

    @property
    def embed_dim(self) -> int:
        return int(self.matrix.shape[1])

    def select(self, bags: Sequence[BagRef]) -> Tuple[np.ndarray, List[int], List[str]]:
        missing = [bag.bag_id for bag in bags if bag.bag_id not in self.rows]
        if missing:
            raise KeyError(f'{len(missing)} bag(s) absent from the pooled cache, first is {missing[0]!r}')
        indices = [self.rows[bag.bag_id] for bag in bags]
        return self.matrix[indices], [bag.label for bag in bags], [bag.bag_id for bag in bags]

    def dataset(self, bags: Sequence[BagRef]) -> PooledDataset:
        return PooledDataset(*self.select(bags))


def bag_mean(dataset: h5py.Dataset, positions: np.ndarray, chunk: int = READ_CHUNK) -> np.ndarray:
    total = np.zeros(dataset.shape[1], dtype=np.float64)
    for start in range(0, len(positions), chunk):
        block = positions[start:start + chunk]
        total += dataset[block].astype(np.float64).sum(axis=0)
    return (total / max(len(positions), 1)).astype(np.float32)


def pool_bags(bags: Sequence[BagRef], chunk: int = READ_CHUNK, progress: bool = True) -> PooledBags:
    by_path: Dict[Path, List[BagRef]] = {}
    for bag in bags:
        by_path.setdefault(bag.path, []).append(bag)

    rows = {bag.bag_id: i for i, bag in enumerate(bags)}
    matrix: Optional[np.ndarray] = None

    files = tqdm(by_path.items(), unit='slide', disable=not progress)
    for path, group in files:
        with h5py.File(path, 'r') as handle:
            dataset = handle[FEATURES]
            if matrix is None:
                matrix = np.zeros((len(bags), dataset.shape[1]), dtype=np.float32)
            for bag in group:
                matrix[rows[bag.bag_id]] = bag_mean(dataset, bag.positions, chunk)

    return PooledBags(matrix=matrix, rows=rows)


def save_pooled(pooled: PooledBags, path: Path, meta: dict):
    order = sorted(pooled.rows, key=pooled.rows.get)
    save_npz(path, meta=np.array(json.dumps(meta)), bag_id=np.array(order), matrix=pooled.matrix)


def load_pooled(path: Path, meta: dict) -> Optional[PooledBags]:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if json.loads(str(data['meta'])) != meta:
                return None
            bag_ids, matrix = data['bag_id'], data['matrix']
    except UNREADABLE as error:
        return unreadable(path, error)
    return PooledBags(matrix=matrix, rows={str(name): i for i, name in enumerate(bag_ids)})


def pooled_bags(
        index: BagIndex,
        spec: Optional[MILSpec] = None,
        force: bool = False,
        quiet: bool = False
) -> PooledBags:
    spec = spec or MILSpec.from_config()
    path = spec.pooled_path
    meta = {
        'cohort': index.cohort, 'encoder': index.encoder, 'split': spec.split,
        'spec': index.spec.to_dict(), 'bags': len(index.bags),
        'tiles': int(sum(bag.n_tiles for bag in index.bags)),
    }

    pooled = None if force else load_pooled(path, meta)
    if pooled is None:
        if not quiet:
            logger.info(f'Pooling {len(index.bags):,} bag(s) over {meta["tiles"]:,} tiles -> {path.name}')
        pooled = pool_bags(index.bags, progress=not quiet)
        save_pooled(pooled, path, meta)

    if not quiet:
        logger.result('Pooled', f'{len(pooled.rows):,} x {pooled.embed_dim}-d  ({path})')
    return pooled
