import zlib
from typing import Tuple

import numpy as np

SYNTH = 'synthetic'
SYNTH_TEST = 'synthetic_test'
SYNTH_TEST_DEV = 'synthetic_test_dev'
SYNTH_DEV = 'synthetic_dev'

SYNTHETIC = (SYNTH, SYNTH_TEST, SYNTH_TEST_DEV, SYNTH_DEV)

K_NEIGHBOURS = 5


def sample_rng(seed: int, file_id: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(file_id.encode())])


def synthetic_sample(
        x: np.ndarray,
        pool: np.ndarray,
        rng: np.random.Generator,
        k: int = K_NEIGHBOURS
) -> Tuple[np.ndarray, int, float, float]:
    if not len(pool):
        raise ValueError('A synthetic sample needs at least one neighbour candidate')
    distances = np.linalg.norm(pool - x, axis=1)
    nearest = np.argsort(distances, kind='stable')[:k]
    lam = float(rng.uniform())
    pick = int(nearest[rng.integers(len(nearest))])
    sample = (x + lam * (pool[pick] - x)).astype(np.float32)
    return sample, pick, lam, float(distances[pick])
