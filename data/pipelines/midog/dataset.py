from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from preprocessing.midog.cohort import MITOTIC_FIGURE

BOX_FIELDS = 4


def flip_boxes(boxes: np.ndarray, size: int, horizontal: bool) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    flipped = boxes.copy()
    if horizontal:
        flipped[:, 0], flipped[:, 2] = size - boxes[:, 2], size - boxes[:, 0]
    else:
        flipped[:, 1], flipped[:, 3] = size - boxes[:, 3], size - boxes[:, 1]
    return flipped


def rotate_boxes(boxes: np.ndarray, size: int, quarters: int) -> np.ndarray:
    rotated = boxes
    for _ in range(quarters % 4):
        if len(rotated) == 0:
            break
        x1, y1, x2, y2 = rotated[:, 0], rotated[:, 1], rotated[:, 2], rotated[:, 3]
        rotated = np.stack([y1, size - x2, y2, size - x1], axis=1)
    return rotated


def augment(
        image: np.ndarray,
        boxes: np.ndarray,
        rng: np.random.Generator,
        colour_jitter: float
) -> Tuple[np.ndarray, np.ndarray]:
    size = image.shape[0]

    if rng.random() < 0.5:
        image = image[:, ::-1]
        boxes = flip_boxes(boxes, size, horizontal=True)
    if rng.random() < 0.5:
        image = image[::-1]
        boxes = flip_boxes(boxes, size, horizontal=False)

    quarters = int(rng.integers(0, 4))
    if quarters:
        image = np.rot90(image, quarters)
        boxes = rotate_boxes(boxes, size, quarters)

    image = np.ascontiguousarray(image, dtype=np.float32) / 255.0

    if colour_jitter:
        scale = rng.uniform(1 - colour_jitter, 1 + colour_jitter, size=3).astype(np.float32)
        shift = rng.uniform(-colour_jitter, colour_jitter, size=3).astype(np.float32) * 0.1
        image = np.clip(image * scale + shift, 0.0, 1.0)

    return image, boxes


class MidogDetectionDataset(Dataset):
    def __init__(
            self,
            patches: Sequence[dict],
            boxes: Dict[str, np.ndarray],
            cohort_dir: Path,
            patch_size: int = 512,
            training: bool = False,
            colour_jitter: float = 0.15,
            seed: int = 42,
    ):
        self.patches = list(patches)
        self.boxes = boxes
        self.cohort_dir = Path(cohort_dir)
        self.patch_size = patch_size
        self.training = training
        self.colour_jitter = colour_jitter if training else 0.0
        self.seed = seed
        self.epoch_salt = 0
        self._slides: Dict[int, np.memmap] = {}

        missing = sorted(
            {
                int(patch['case_id']) for patch in self.patches
                if not (self.cohort_dir / f'{int(patch["case_id"]):03d}.tiff').is_file()
            }
        )

        if missing:
            raise FileNotFoundError(
                f'{len(missing)} ROI file(s) referenced by the split are not in {self.cohort_dir}, '
                f'first few: {missing[:5]}'
            )

    def __len__(self) -> int:
        return len(self.patches)

    @property
    def positive_indices(self) -> List[int]:
        return [
            index for index, patch in enumerate(self.patches)
            if int(patch['n_mitosis']) > 0
        ]

    @property
    def negative_indices(self) -> List[int]:
        return [
            index for index, patch in enumerate(self.patches)
            if int(patch['n_mitosis']) == 0
        ]

    def _slide(self, case_id: int) -> np.memmap:
        if case_id not in self._slides:
            self._slides[case_id] = tifffile.memmap(
                self.cohort_dir / f'{case_id:03d}.tiff', mode='r')
        return self._slides[case_id]

    def clear_cache(self):
        self._slides.clear()

    def _target_boxes(self, patch_id: str) -> Tuple[np.ndarray, np.ndarray]:
        stored = self.boxes.get(patch_id)
        if stored is None or len(stored) == 0:
            return (
                np.zeros((0, BOX_FIELDS), dtype=np.float32),
                np.zeros((0,), dtype=np.int64)
            )

        return (
            stored[:, :BOX_FIELDS].astype(np.float32),
            stored[:, BOX_FIELDS].astype(np.int64)
        )

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, dict]:
        patch = self.patches[index]
        case_id, x, y = int(patch['case_id']), int(patch['x']), int(patch['y'])
        size = self.patch_size

        window = self._slide(case_id)[y:y + size, x:x + size, :3]
        image = np.asarray(window)
        boxes, labels = self._target_boxes(patch['patch_id'])

        if self.training:
            rng = np.random.default_rng((self.seed, index, self.epoch_salt))
            image, boxes = augment(image, boxes, rng, self.colour_jitter)
        else:
            image = np.ascontiguousarray(image, dtype=np.float32) / 255.0

        target = {
            'boxes': torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)),
            'labels': torch.from_numpy(labels),
            'patch_id': patch['patch_id'],
            'case_id': case_id,
            'scanner': patch['scanner'],
            'offset': (x, y),
        }
        return torch.from_numpy(image).permute(2, 0, 1), target

    def set_epoch(self, epoch: int):
        self.epoch_salt = epoch


def collate_detection(batch: Sequence[Tuple[torch.Tensor, dict]]):
    images, targets = zip(*batch)
    return list(images), list(targets)


def describe(patches: Sequence[dict]) -> Dict[str, object]:
    scanners: Dict[str, int] = {}
    for patch in patches:
        scanners[patch['scanner']] = scanners.get(patch['scanner'], 0) + 1
    mitoses = sum(int(patch['n_mitosis']) for patch in patches)
    return {
        'patches': len(patches),
        'cases': len({int(patch['case_id']) for patch in patches}),
        'mitoses': mitoses,
        'positive_patches': sum(1 for patch in patches if int(patch['n_mitosis']) > 0),
        'scanners': dict(sorted(scanners.items())),
    }


def ground_truth(targets: Sequence[dict]) -> List[np.ndarray]:
    centres = []
    for target in targets:
        boxes = target['boxes'].numpy() if torch.is_tensor(target['boxes']) else target['boxes']
        labels = target['labels'].numpy() if torch.is_tensor(target['labels']) else target['labels']
        keep = labels == MITOTIC_FIGURE
        selected = boxes[keep]
        if len(selected) == 0:
            centres.append(np.zeros((0, 2), dtype=np.float32))
        else:
            centres.append(np.stack([(selected[:, 0] + selected[:, 2]) / 2,
                                     (selected[:, 1] + selected[:, 3]) / 2], axis=1))
    return centres
