from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Sampler

from data.pipelines.midog.dataset import MidogDetectionDataset, collate_detection, describe
from data.pipelines.midog.spec import DetectionSpec
from preprocessing.midog.splits import MidogSplitPlan, load_split, read_index
from preprocessing.midog.tiling import load_boxes


class BalancedNegativeSampler(Sampler[int]):
    def __init__(self, positives: Sequence[int], negatives: Sequence[int], ratio: float, seed: int = 42):
        self.positives = list(positives)
        self.negatives = list(negatives)
        self.ratio = ratio
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    @property
    def n_negatives(self) -> int:
        if not self.ratio or not self.positives:
            return len(self.negatives)
        return min(len(self.negatives), int(round(self.ratio * len(self.positives))))

    def __len__(self) -> int:
        return len(self.positives) + self.n_negatives

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        picked = self.negatives
        if self.n_negatives < len(self.negatives):
            order = torch.randperm(len(self.negatives), generator=generator)[:self.n_negatives]
            picked = [self.negatives[index] for index in order.tolist()]

        indices = self.positives + picked
        shuffled = torch.randperm(len(indices), generator=generator).tolist()
        return iter([indices[position] for position in shuffled])


@dataclass
class DetectionFold:
    index: int
    train: DataLoader
    val: DataLoader
    train_stats: Dict[str, object]
    val_stats: Dict[str, object]


def patch_rows(spec: DetectionSpec, plan: MidogSplitPlan) -> Dict[str, dict]:
    index = {row['patch_id']: row for row in read_index(spec.patches_dir)}
    missing = [row['patch_id'] for row in plan.rows if row['patch_id'] not in index]
    if missing:
        raise ValueError(
            f'{len(missing)} patch(es) in split {plan.spec.name!r} are absent from '
            f'{spec.patches_dir}, first few: {missing[:5]}. Rebuild the split after retiling.'
        )
    return index


def _rows_for(assignments: Sequence[dict], index: Dict[str, dict]) -> List[dict]:
    return [index[row['patch_id']] for row in assignments]


def build_dataset(patches: Sequence[dict], boxes, spec: DetectionSpec, training: bool) -> MidogDetectionDataset:
    return MidogDetectionDataset(
        patches=patches,
        boxes=boxes,
        cohort_dir=spec.cohort_dir,
        patch_size=spec.patch_size,
        training=training and spec.augment,
        colour_jitter=spec.colour_jitter,
        seed=spec.seed,
    )


def build_loader(
        dataset: MidogDetectionDataset,
        spec: DetectionSpec,
        sampler: Optional[Sampler] = None,
        shuffle: bool = False
) -> DataLoader:
    workers = spec.num_workers
    generator = torch.Generator().manual_seed(spec.seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=spec.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=spec.pin_memory and torch.cuda.is_available(),
        persistent_workers=spec.persistent_workers and workers > 0,
        collate_fn=collate_detection,
        generator=generator,
    )


def fold_loaders(spec: DetectionSpec, fold: int, plan: Optional[MidogSplitPlan] = None) -> DetectionFold:
    plan = plan or load_split(spec.cohort, spec.split, spec.splits_root)
    index = patch_rows(spec, plan)
    boxes = load_boxes(spec.patches_dir)

    train_rows, val_rows = plan.fold(fold)
    train_patches = _rows_for(train_rows, index)
    val_patches = _rows_for(val_rows, index)

    train_set = build_dataset(train_patches, boxes, spec, training=True)
    val_set = build_dataset(val_patches, boxes, spec, training=False)

    sampler = BalancedNegativeSampler(
        train_set.positive_indices,
        train_set.negative_indices,
        ratio=spec.negative_ratio,
        seed=spec.seed
    )

    return DetectionFold(
        index=fold,
        train=build_loader(train_set, spec, sampler=sampler),
        val=build_loader(val_set, spec),
        train_stats={**describe(train_patches), 'sampled_per_epoch': len(sampler)},
        val_stats=describe(val_patches),
    )


def test_loader(
        spec: DetectionSpec,
        plan: Optional[MidogSplitPlan] = None
) -> Tuple[DataLoader, Dict[str, object]]:
    plan = plan or load_split(spec.cohort, spec.split, spec.splits_root)
    if not plan.test_rows:
        raise ValueError(f'Split {spec.split!r} has no test patches')

    index = patch_rows(spec, plan)
    patches = _rows_for(plan.test_rows, index)
    dataset = build_dataset(patches, load_boxes(spec.patches_dir), spec, training=False)
    return build_loader(dataset, spec), describe(patches)
