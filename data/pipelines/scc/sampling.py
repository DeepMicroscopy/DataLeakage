from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Sampler

OVERSAMPLE_FOREGROUND = 0.33
ITERATIONS_PER_EPOCH = 250
NO_FORCED_CLASS = -1

Draw = Tuple[int, int]


class ForegroundSampler(Sampler):
    def __init__(
            self,
            tiles: Sequence[dict],
            batch_size: int,
            iterations_per_epoch: int = ITERATIONS_PER_EPOCH,
            oversample: float = OVERSAMPLE_FOREGROUND,
            seed: int = 42,
    ):
        if not tiles:
            raise ValueError('ForegroundSampler needs at least one tile')
        if not 0.0 <= oversample <= 1.0:
            raise ValueError(f'oversample must be in [0, 1], got {oversample}')
        if batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {batch_size}')

        self.total = len(tiles)
        self.batch_size = batch_size
        self.length = batch_size * iterations_per_epoch
        self.seed = seed
        self.epoch = 0
        self.first_oversampled = int(round(batch_size * (1 - oversample)))

        pools: Dict[int, List[int]] = {}
        for index, tile in enumerate(tiles):
            for label in tile.get('classes', ()):
                pools.setdefault(int(label), []).append(index)
        self.pools = pools
        self.classes = sorted(pools)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[Draw]:
        rng = np.random.default_rng((self.seed, self.epoch))
        for step in range(self.length):
            if self.classes and step % self.batch_size >= self.first_oversampled:
                forced = int(self.classes[rng.integers(len(self.classes))])
                pool = self.pools[forced]
                yield int(pool[rng.integers(len(pool))]), forced
            else:
                yield int(rng.integers(self.total)), NO_FORCED_CLASS

    def describe(self) -> str:
        share = 1 - self.first_oversampled / self.batch_size
        return (
            f'{self.length:,} patches/epoch | batch {self.batch_size} | '
            f'{share:.0%} foreground-centred over {len(self.classes)} classes'
        )
