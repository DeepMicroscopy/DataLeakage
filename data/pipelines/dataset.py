import os
from typing import Dict, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from data.pipelines.index import BagRef
from preprocessing.features import FEATURES


class BagDataset(Dataset):
    def __init__(
            self,
            bags: Sequence[BagRef],
            max_tiles: Optional[int] = None,
            random_subsample: bool = False,
            seed: Optional[int] = None,
            dtype: torch.dtype = torch.float32,
    ):
        if not len(bags): raise ValueError('BagDataset was given no bags')

        self.bags = list(bags)
        self.max_tiles = max_tiles
        self.random_subsample = random_subsample
        self.seed = seed
        self.dtype = dtype

        self._handles: Dict[str, h5py.File] = {}
        self._pid: Optional[int] = None
        self._rng: Optional[np.random.Generator] = None

    def __len__(self) -> int:
        return len(self.bags)

    @property
    def embed_dim(self) -> int:
        with h5py.File(self.bags[0].path, 'r') as handle:
            return int(handle[FEATURES].shape[1])

    def _reset_if_forked(self):
        if self._pid == os.getpid():
            return

        self._handles = {}
        self._pid = os.getpid()
        self._rng = np.random.default_rng(self._seed_sequence())

    def _seed_sequence(self):
        if self.seed is None:
            return None
        info = get_worker_info()
        return [self.seed, info.id if info else 0]

    def _handle(self, path) -> h5py.File:
        key = str(path)
        handle = self._handles.get(key)
        if handle is None:
            handle = h5py.File(path, 'r')
            self._handles[key] = handle
        return handle

    def _positions(self, bag: BagRef) -> np.ndarray:
        positions = bag.positions
        if self.max_tiles is None or len(positions) <= self.max_tiles:
            return positions
        if not self.random_subsample:
            return positions[:self.max_tiles]
        drawn = self._rng.choice(len(positions), size=self.max_tiles, replace=False)
        return positions[np.sort(drawn)]

    def __getitem__(self, index: int) -> dict:
        self._reset_if_forked()
        bag = self.bags[index]
        positions = self._positions(bag)
        features = self._handle(bag.path)[FEATURES][positions]

        return {
            'features': torch.from_numpy(np.ascontiguousarray(features)).to(self.dtype),
            'label': bag.label,
            'bag_id': bag.bag_id,
            'n_tiles': len(positions),
        }

    def clear_cache(self):
        for handle in self._handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._handles = {}

    def __del__(self):
        self.clear_cache()


class PooledDataset(Dataset):
    def __init__(
            self,
            features: np.ndarray,
            labels: Sequence[int],
            bag_ids: Sequence[str],
            dtype: torch.dtype = torch.float32,
    ):
        if len(features) != len(labels) or len(features) != len(bag_ids):
            raise ValueError(
                f'Mismatched pooled inputs: {len(features)} vectors, {len(labels)} labels, {len(bag_ids)} ids'
            )
        self.features = torch.from_numpy(np.ascontiguousarray(features)).to(dtype)
        self.labels = list(labels)
        self.bag_ids = list(bag_ids)

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def embed_dim(self) -> int:
        return int(self.features.shape[1])

    def __getitem__(self, index: int) -> dict:
        return {
            'features': self.features[index],
            'label': self.labels[index],
            'bag_id': self.bag_ids[index],
        }


def class_weights(bags: Sequence[BagRef], n_classes: int) -> torch.Tensor:
    counts = np.bincount([bag.label for bag in bags], minlength=n_classes).astype(np.float64)
    weights = np.divide(len(bags), n_classes * counts, out=np.ones_like(counts), where=counts > 0)
    return torch.tensor(weights, dtype=torch.float32)


def describe(bags: Sequence[BagRef], classes: Sequence[str]) -> Dict[str, object]:
    sizes = sorted(bag.n_tiles for bag in bags)
    counts: Dict[str, int] = {name: 0 for name in classes}
    for bag in bags:
        counts[classes[bag.label]] += 1
    return {
        'bags': len(bags),
        'slides': len({bag.file_id for bag in bags}),
        'patients': len({bag.case_id for bag in bags}),
        'institutions': len({bag.institution for bag in bags}),
        'tiles': sum(sizes),
        'tiles_median': sizes[len(sizes) // 2] if sizes else 0,
        'class_counts': counts,
    }
