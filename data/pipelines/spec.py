from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from preprocessing.features.encoders import DEFAULT_ENCODER
from utils.config import config

FEATURES_SUBDIR = 'features'
BAGS_SUBDIR = 'bags'
POOLED_SUBDIR = 'pooled'


def features_dir(cohort: str, encoder: str, root: Optional[Path] = None) -> Path:
    return (Path(root) if root else config.cache_dir) / FEATURES_SUBDIR / cohort / encoder


def index_path(cohort: str, encoder: str, split: str, root: Optional[Path] = None) -> Path:
    return (Path(root) if root else config.cache_dir) / BAGS_SUBDIR / cohort / encoder / f'{split}.npz'


def pooled_path(cohort: str, encoder: str, split: str, root: Optional[Path] = None) -> Path:
    return (Path(root) if root else config.cache_dir) / POOLED_SUBDIR / cohort / encoder / f'{split}.npz'


@dataclass(frozen=True)
class MILSpec:
    cohort: str = 'TCGA/NSCLC'
    encoder: str = DEFAULT_ENCODER
    split: str = 'patient-wise'
    seed: int = 42

    max_tiles: Optional[int] = None
    random_subsample: bool = True

    batch_size: int = 1
    pooled_batch_size: int = 64
    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True

    cache_root: Optional[Path] = None
    splits_root: Optional[Path] = None

    def __post_init__(self):
        if self.max_tiles is not None and self.max_tiles < 1:
            raise ValueError(f'max_tiles must be >= 1 or null, got {self.max_tiles}')
        if self.batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {self.batch_size}')
        if self.pooled_batch_size < 1:
            raise ValueError(f'pooled_batch_size must be >= 1, got {self.pooled_batch_size}')
        if self.num_workers < 0:
            raise ValueError(f'num_workers must be >= 0, got {self.num_workers}')

    @classmethod
    def from_config(cls, **overrides) -> 'MILSpec':
        get = lambda key, default: config.get(f'mil.{key}', default)
        values = dict(
            cohort=get('cohort', config.get('dataset.cohort', 'TCGA/NSCLC')),
            encoder=get('encoder', config.get('preprocessing.features.encoder', DEFAULT_ENCODER)),
            split=get('split', 'patient-wise'),
            seed=get('seed', 42),
            max_tiles=get('bags.max_tiles', None),
            random_subsample=get('bags.random_subsample', True),
            batch_size=get('loader.batch_size', 1),
            pooled_batch_size=get('loader.pooled_batch_size', 64),
            num_workers=get('loader.num_workers', 8),
            pin_memory=get('loader.pin_memory', True),
            persistent_workers=get('loader.persistent_workers', True),
        )
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    @property
    def features_dir(self) -> Path:
        return features_dir(self.cohort, self.encoder, self.cache_root)

    @property
    def index_path(self) -> Path:
        return index_path(self.cohort, self.encoder, self.split, self.cache_root)

    @property
    def pooled_path(self) -> Path:
        return pooled_path(self.cohort, self.encoder, self.split, self.cache_root)
