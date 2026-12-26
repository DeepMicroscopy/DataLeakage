from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from data.pipelines.collate import collate_bags, collate_pooled
from data.pipelines.dataset import BagDataset, class_weights, describe
from data.pipelines.index import BagIndex, BagRef
from data.pipelines.pooling import PooledBags
from data.pipelines.spec import MILSpec


@dataclass
class Fold:
    index: int
    train: DataLoader
    val: DataLoader
    classes: Tuple[str, ...]
    embed_dim: int
    weights: torch.Tensor
    train_stats: Dict[str, object]
    val_stats: Dict[str, object]

    @property
    def n_classes(self) -> int:
        return len(self.classes)


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def build_loader(
        dataset: Dataset,
        collate_fn: Callable,
        batch_size: int,
        shuffle: bool,
        spec: MILSpec,
        drop_last: bool = False,
) -> DataLoader:
    sampler = DistributedSampler(dataset, shuffle=shuffle) if _distributed() else None
    workers = spec.num_workers
    generator = torch.Generator().manual_seed(spec.seed) if shuffle and sampler is None else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=spec.pin_memory and torch.cuda.is_available(),
        persistent_workers=spec.persistent_workers and workers > 0,
        collate_fn=collate_fn,
        drop_last=drop_last,
        generator=generator,
    )


def bag_dataset(bags: Sequence[BagRef], spec: MILSpec, training: bool) -> BagDataset:
    return BagDataset(
        bags,
        max_tiles=spec.max_tiles,
        random_subsample=spec.random_subsample and training,
        seed=spec.seed,
    )


def bag_loaders(index: BagIndex, fold: int, spec: Optional[MILSpec] = None) -> Tuple[DataLoader, DataLoader]:
    spec = spec or MILSpec.from_config()
    train, val = index.fold(fold)
    return (
        build_loader(bag_dataset(train, spec, training=True), collate_bags, spec.batch_size, shuffle=True, spec=spec),
        build_loader(bag_dataset(val, spec, training=False), collate_bags, spec.batch_size, shuffle=False, spec=spec),
    )


def pooled_loaders(
        index: BagIndex,
        pooled: PooledBags,
        fold: int,
        spec: Optional[MILSpec] = None
) -> Tuple[DataLoader, DataLoader]:
    spec = spec or MILSpec.from_config()
    train, val = index.fold(fold)
    in_memory = replace(spec, num_workers=0, persistent_workers=False)
    return (
        build_loader(pooled.dataset(train), collate_pooled, in_memory.pooled_batch_size, shuffle=True, spec=in_memory),
        build_loader(pooled.dataset(val), collate_pooled, in_memory.pooled_batch_size, shuffle=False, spec=in_memory),
    )


def fold_loaders(
        index: BagIndex,
        fold: int,
        spec: Optional[MILSpec] = None,
        pooled: Optional[PooledBags] = None
) -> Fold:
    spec = spec or MILSpec.from_config()
    train_bags, val_bags = index.fold(fold)

    if pooled is None:
        train_loader, val_loader = bag_loaders(index, fold, spec)
        embed_dim = index.embed_dim
    else:
        train_loader, val_loader = pooled_loaders(index, pooled, fold, spec)
        embed_dim = pooled.embed_dim

    return Fold(
        index=fold,
        train=train_loader,
        val=val_loader,
        classes=index.classes,
        embed_dim=embed_dim,
        weights=class_weights(train_bags, len(index.classes)),
        train_stats=describe(train_bags, index.classes),
        val_stats=describe(val_bags, index.classes),
    )


def test_loader(
        index: BagIndex,
        spec: Optional[MILSpec] = None,
        pooled: Optional[PooledBags] = None
) -> DataLoader:
    spec = spec or MILSpec.from_config()
    bags = index.test
    if not bags:
        raise ValueError(f'Split {spec.split!r} has no test bags (test_fraction={index.spec.test_fraction})')

    if pooled is None:
        return build_loader(
            bag_dataset(bags, spec, training=False),
            collate_bags,
            spec.batch_size,
            shuffle=False,
            spec=spec
        )

    in_memory = replace(spec, num_workers=0, persistent_workers=False)
    return build_loader(
        pooled.dataset(bags),
        collate_pooled,
        in_memory.pooled_batch_size,
        shuffle=False,
        spec=in_memory
    )
