from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Tuple

from data.pipelines.scc.sampling import ITERATIONS_PER_EPOCH, OVERSAMPLE_FOREGROUND
from utils.config import config


@dataclass(frozen=True)
class SegmentationSpec:
    cohort: str = 'CanineSCC'
    split: str = 'sample-wise'
    seed: int = 42

    patch_size: Tuple[int, int] = (256, 256)
    batch_size: int = 8

    augment: bool = True
    min_label_frac: float = 0.0
    oversample_foreground: float = OVERSAMPLE_FOREGROUND
    iterations_per_epoch: int = ITERATIONS_PER_EPOCH

    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True

    tiles_root: Optional[Path] = None
    splits_root: Optional[Path] = None
    data_root: Optional[Path] = None

    def __post_init__(self):
        if len(self.patch_size) != 2 or any(size < 1 for size in self.patch_size):
            raise ValueError(f'patch_size must be two positive axes, got {self.patch_size}')
        if self.batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {self.batch_size}')
        if self.num_workers < 0:
            raise ValueError(f'num_workers must be >= 0, got {self.num_workers}')
        if not 0.0 <= self.oversample_foreground <= 1.0:
            raise ValueError(f'oversample_foreground must be in [0, 1], got {self.oversample_foreground}')
        if self.iterations_per_epoch < 1:
            raise ValueError(f'iterations_per_epoch must be >= 1, got {self.iterations_per_epoch}')
        if not 0.0 <= self.min_label_frac <= 1.0:
            raise ValueError(f'min_label_frac must be in [0, 1], got {self.min_label_frac}')

    @classmethod
    def from_config(cls, **overrides) -> 'SegmentationSpec':
        get = lambda key, default: config.get(f'scc.segmenter.{key}', default)
        tile = config.get('scc.tiling.patch_size', 256)
        values = dict(
            cohort=config.get('scc.cohort', 'CanineSCC'),
            split=get('split', 'sample-wise'),
            seed=get('seed', 42),
            patch_size=(tile, tile),
            batch_size=get('loader.batch_size', 8),
            augment=get('data.augment', True),
            min_label_frac=get('data.min_label_frac', 0.0),
            oversample_foreground=get('data.oversample_foreground', OVERSAMPLE_FOREGROUND),
            iterations_per_epoch=get('data.iterations_per_epoch', ITERATIONS_PER_EPOCH),
            num_workers=get('loader.num_workers', 8),
            pin_memory=get('loader.pin_memory', True),
            persistent_workers=get('loader.persistent_workers', True),
        )
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    def with_plan(self, plan) -> 'SegmentationSpec':
        return replace(
            self,
            patch_size=tuple(int(size) for size in plan.patch_size),
            batch_size=int(plan.batch_size)
        )

    @property
    def tiles_dir(self) -> Path:
        if self.tiles_root:
            return Path(self.tiles_root)
        return config.cache_dir / 'tiles' / self.cohort

    @property
    def cohort_dir(self) -> Path:
        return (Path(self.data_root) if self.data_root else config.dataset_root) / self.cohort
