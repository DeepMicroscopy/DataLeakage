from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from data.pipelines.scc.dataset import (
    SccSegmentationDataset,
    class_pixel_weights,
    collate_segmentation,
    describe,
)
from data.pipelines.scc.sampling import ForegroundSampler
from data.pipelines.scc.spec import SegmentationSpec
from preprocessing.scc.splits import SccSplitPlan, bag_shard, load_split
from preprocessing.scc.tiling import read_index


@dataclass
class SegmentationFold:
    index: int
    train: DataLoader
    val: DataLoader
    train_stats: Dict[str, object]
    val_stats: Dict[str, object]
    class_weights: torch.Tensor
    sampler: ForegroundSampler


def tiles_by_slide(spec: SegmentationSpec) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for tile in read_index(spec.tiles_dir):
        grouped[tile['slide_key']].append(tile)
    return dict(grouped)


def _tiles_for(
        assignments: Sequence[dict],
        grouped: Dict[str, List[dict]],
        plan: SccSplitPlan,
        spec: SegmentationSpec
) -> List[dict]:
    picked: List[dict] = []
    for row in assignments:
        tiles = grouped.get(row['slide_key'], [])

        if not tiles: continue

        keep = set(bag_shard(plan.spec, row, [tile['tile_id'] for tile in tiles]))
        picked.extend(
            tile for tile in tiles
            if tile['tile_id'] in keep
            and tile['label_frac'] >= spec.min_label_frac
        )
    return picked


def _check_coverage(plan: SccSplitPlan, grouped: Dict[str, List[dict]]):
    missing = sorted({row['slide_key'] for row in plan.rows} - set(grouped))
    if missing:
        raise ValueError(
            f'{len(missing)} slide(s) in split {plan.spec.name!r} have no tiles in the '
            f'index, first few: {missing[:5]}. Either tile them, or rebuild the split '
            f'from the slides that are actually downloaded.'
        )


def build_dataset(
        tiles: Sequence[dict],
        spec: SegmentationSpec,
        training: bool
) -> SccSegmentationDataset:
    return SccSegmentationDataset(
        tiles=tiles,
        tiles_dir=spec.tiles_dir,
        patch_size=spec.patch_size,
        training=training and spec.augment,
        seed=spec.seed,
    )


def build_loader(
        dataset: SccSegmentationDataset,
        spec: SegmentationSpec,
        shuffle: bool = False,
        sampler: Optional[ForegroundSampler] = None
) -> DataLoader:
    workers = spec.num_workers
    shuffle = shuffle and sampler is None
    generator = torch.Generator().manual_seed(spec.seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=spec.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=spec.pin_memory and torch.cuda.is_available(),
        persistent_workers=spec.persistent_workers and workers > 0,
        collate_fn=collate_segmentation,
        generator=generator,
        drop_last=False,
    )


def fold_loaders(
        spec: SegmentationSpec,
        fold: int,
        plan: Optional[SccSplitPlan] = None
) -> SegmentationFold:
    plan = plan or load_split(spec.cohort, spec.split, spec.splits_root)
    grouped = tiles_by_slide(spec)
    _check_coverage(plan, grouped)

    train_rows, val_rows = plan.fold(fold)
    train_tiles = _tiles_for(train_rows, grouped, plan, spec)
    val_tiles = _tiles_for(val_rows, grouped, plan, spec)

    for name, tiles in (('train', train_tiles), ('val', val_tiles)):
        if not tiles:
            raise ValueError(
                f'Fold {fold} of split {plan.spec.name!r} has no {name} tiles left '
                f'after filtering (min_label_frac={spec.min_label_frac}).'
            )

    sampler = ForegroundSampler(
        train_tiles,
        batch_size=spec.batch_size,
        iterations_per_epoch=spec.iterations_per_epoch,
        oversample=spec.oversample_foreground,
        seed=spec.seed,
    )

    return SegmentationFold(
        index=fold,
        train=build_loader(build_dataset(train_tiles, spec, training=True), spec, sampler=sampler),
        val=build_loader(build_dataset(val_tiles, spec, training=False), spec),
        train_stats=describe(train_tiles),
        val_stats=describe(val_tiles),
        class_weights=class_pixel_weights(train_tiles),
        sampler=sampler,
    )


def test_loader(
        spec: SegmentationSpec,
        plan: Optional[SccSplitPlan] = None
) -> Tuple[DataLoader, Dict[str, object]]:
    plan = plan or load_split(spec.cohort, spec.split, spec.splits_root)
    if not plan.test_rows:
        raise ValueError(f'Split {spec.split!r} has no test rows')

    grouped = tiles_by_slide(spec)
    _check_coverage(plan, grouped)
    tiles = _tiles_for(plan.test_rows, grouped, plan, spec)

    if not tiles:
        raise ValueError(f'Split {spec.split!r} has no test tiles after filtering')

    return build_loader(build_dataset(tiles, spec, training=False), spec), describe(tiles)
