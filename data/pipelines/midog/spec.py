from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from utils.config import config

MIDOG_MEAN: Tuple[float, float, float] = (0.7481, 0.5692, 0.7225)
MIDOG_STD: Tuple[float, float, float] = (0.1759, 0.2284, 0.1792)


@dataclass(frozen=True)
class DetectionSpec:
    cohort: str = 'MIDOG2021'
    split: str = 'case-wise'
    seed: int = 42

    patch_size: int = 512
    negative_ratio: float = 3.0
    augment: bool = True
    colour_jitter: float = 0.15

    batch_size: int = 8
    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True

    patches_root: Optional[Path] = None
    splits_root: Optional[Path] = None
    data_root: Optional[Path] = None

    def __post_init__(self):
        if self.patch_size < 1:
            raise ValueError(f'patch_size must be >= 1, got {self.patch_size}')
        if self.negative_ratio < 0:
            raise ValueError(f'negative_ratio must be >= 0, got {self.negative_ratio}')
        if self.batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {self.batch_size}')
        if self.num_workers < 0:
            raise ValueError(f'num_workers must be >= 0, got {self.num_workers}')
        if not 0.0 <= self.colour_jitter <= 1.0:
            raise ValueError(f'colour_jitter must be in [0, 1], got {self.colour_jitter}')

    @classmethod
    def from_config(cls, **overrides) -> 'DetectionSpec':
        get = lambda key, default: config.get(f'midog.detector.{key}', default)
        values = dict(
            cohort=config.get('midog.cohort', 'MIDOG2021'),
            split=get('split', 'case-wise'),
            seed=get('seed', 42),
            patch_size=config.get('midog.tiling.patch_size', 512),
            negative_ratio=get('data.negative_ratio', 3.0),
            augment=get('data.augment', True),
            colour_jitter=get('data.colour_jitter', 0.15),
            batch_size=get('loader.batch_size', 8),
            num_workers=get('loader.num_workers', 8),
            pin_memory=get('loader.pin_memory', True),
            persistent_workers=get('loader.persistent_workers', True),
        )
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    @property
    def patches_dir(self) -> Path:
        if self.patches_root:
            return Path(self.patches_root)
        return config.cache_dir / 'patches' / self.cohort

    @property
    def cohort_dir(self) -> Path:
        return (Path(self.data_root) if self.data_root else config.dataset_root) / self.cohort
