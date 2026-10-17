from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data.pipelines.scc.augmentation import augment
from data.pipelines.scc.sampling import NO_FORCED_CLASS
from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES, NUM_CLASSES
from preprocessing.scc.tiling import slide_paths

EPS = 1e-8


def slide_statistics(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = image.mean(axis=(0, 1), dtype=np.float64) / 255.0
    deviation = image.std(axis=(0, 1), dtype=np.float64) / 255.0
    return mean.astype(np.float32), deviation.astype(np.float32) + EPS


def normalise(crop: np.ndarray, mean: np.ndarray, deviation: np.ndarray) -> np.ndarray:
    return (crop.astype(np.float32) / 255.0 - mean) / deviation


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32))


def describe(tiles: Sequence[dict]) -> Dict[str, object]:
    scanners = Counter(tile['scanner'] for tile in tiles)
    classes: Counter = Counter()
    for tile in tiles:
        classes.update(tile['classes'])
    return {
        'tiles': len(tiles),
        'slides': len({tile['slide_key'] for tile in tiles}),
        'samples': len({tile['sample_id'] for tile in tiles}),
        'scanners': ', '.join(f'{key} {count:,}' for key, count in sorted(scanners.items())),
        'classes': ', '.join(f'{INDEX_NAMES[index]} {count:,}' for index, count in sorted(classes.items())),
    }


def class_pixel_weights(tiles: Sequence[dict], floor: float = 0.05) -> torch.Tensor:
    totals = np.zeros(NUM_CLASSES, dtype=np.float64)
    for tile in tiles:
        for index, count in tile.get('counts', {}).items():
            totals[index] += count

    present = totals > 0
    weights = np.ones(NUM_CLASSES, dtype=np.float64)
    weights[present] = totals[present].sum() / (present.sum() * totals[present])
    weights = np.clip(weights, floor, 1.0 / floor)
    weights[~present] = 0.0
    return torch.tensor(weights, dtype=torch.float32)


@dataclass(frozen=True)
class SlideCache:
    image: np.ndarray
    mask: np.ndarray
    mean: np.ndarray
    deviation: np.ndarray


class SccSegmentationDataset(Dataset):
    def __init__(
            self,
            tiles: Sequence[dict],
            tiles_dir: Path,
            patch_size: Tuple[int, int] = (256, 256),
            training: bool = False,
            seed: int = 42,
    ):
        self.tiles = list(tiles)
        self.tiles_dir = Path(tiles_dir)
        self.patch_size = tuple(int(size) for size in patch_size)
        self.training = training
        self.seed = seed
        self.epoch = 0
        self._draws = 0
        self._cache: Dict[str, SlideCache] = {}

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def clear_cache(self):
        self._cache.clear()

    def __len__(self) -> int:
        return len(self.tiles)

    def _slide(self, slide_key: str) -> 'SlideCache':
        if slide_key not in self._cache:
            image_path, mask_path = slide_paths(self.tiles_dir, slide_key)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                raise FileNotFoundError(f'Missing cached slide for {slide_key} under {self.tiles_dir}')

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mean, deviation = slide_statistics(image)
            self._cache[slide_key] = SlideCache(image, mask, mean, deviation)
        return self._cache[slide_key]

    def _rng(self) -> np.random.Generator:
        info = torch.utils.data.get_worker_info()
        self._draws += 1
        return np.random.default_rng((self.seed, self.epoch, info.id if info else 0, self._draws))

    def _crop_origin(
            self,
            tile: dict,
            label: np.ndarray,
            forced_class: int,
            rng: np.random.Generator
    ) -> Tuple[int, int]:
        height, width = label.shape[:2]
        span = (max(0, height - self.patch_size[0]), max(0, width - self.patch_size[1]))

        if forced_class > BACKGROUND:
            hits = np.argwhere(label == forced_class)
            if len(hits):
                row, column = hits[rng.integers(len(hits))]
                origin_y = int(row) - self.patch_size[0] // 2
                origin_x = int(column) - self.patch_size[1] // 2
                return (
                    int(np.clip(origin_y, 0, span[0])),
                    int(np.clip(origin_x, 0, span[1]))
                )

        if not self.training:
            return span[0] // 2, span[1] // 2

        return int(rng.integers(span[0] + 1)), int(rng.integers(span[1] + 1))

    def _pad_to_patch(
            self, crop: np.ndarray,
            label: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        height, width = label.shape[:2]
        deficit = (max(0, self.patch_size[0] - height), max(0, self.patch_size[1] - width))

        if not any(deficit): return crop, label

        before = (deficit[0] // 2, deficit[1] // 2)
        after = (deficit[0] - before[0], deficit[1] - before[1])
        crop = np.pad(
            crop,
            ((before[0], after[0]), (before[1], after[1]), (0, 0)),
            mode='constant', constant_values=0.0
        )
        label = np.pad(
            label,
            ((before[0], after[0]), (before[1], after[1])),
            mode='constant',
            constant_values=BACKGROUND
        )
        return crop, label

    def __getitem__(self, draw: Union[int, Tuple[int, int]]):
        if isinstance(draw, (tuple, list)):
            index, forced_class = int(draw[0]), int(draw[1])
        else:
            index, forced_class = int(draw), NO_FORCED_CLASS

        tile = self.tiles[index]
        slide = self._slide(tile['slide_key'])
        size = tile['size']
        x, y = tile['x'], tile['y']

        image = slide.image[y:y + size, x:x + size]
        label = np.ascontiguousarray(slide.mask[y:y + size, x:x + size])

        rng = self._rng() if self.training else np.random.default_rng((self.seed, index))
        origin_y, origin_x = self._crop_origin(tile, label, forced_class, rng)
        height, width = self.patch_size

        crop = normalise(image[origin_y:origin_y + height, origin_x:origin_x + width], slide.mean, slide.deviation)
        label = np.ascontiguousarray(label[origin_y:origin_y + height, origin_x:origin_x + width])
        crop, label = self._pad_to_patch(crop, label)

        if self.training:
            crop, label = augment(crop, label, rng)

        return to_tensor(crop), torch.from_numpy(label.astype(np.int64))


def collate_segmentation(batch):
    images = torch.stack([item[0] for item in batch])
    masks = torch.stack([item[1] for item in batch])
    return images, masks
