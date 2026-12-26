import hashlib
from typing import List, Tuple

from data.splits.methods.base import SplitMethod
from data.splits.schemes import TILE
from data.splits.spec import DEV, TEST, TEST_FOLD, SplitSpec


def tile_shard(spec: SplitSpec, file_id: str, tile_id) -> Tuple[str, int]:
    digest = hashlib.sha256(f'{spec.seed}:{file_id}:{tile_id}'.encode()).digest()
    draw = int.from_bytes(digest[:8], 'big') / 2 ** 64

    if draw < spec.test_fraction:
        return TEST, TEST_FOLD

    reach = (draw - spec.test_fraction) / (1 - spec.test_fraction)
    return DEV, min(int(reach * spec.k_folds), spec.k_folds - 1)


def bag_id(file_id: str, role: str, fold: int) -> str:
    return f'{file_id}#{role}' if fold == TEST_FOLD else f'{file_id}#{role}{fold}'


class TileWiseSplit(SplitMethod):
    unit = TILE

    def rows(self) -> List[dict]:
        partitions = [(DEV, fold) for fold in range(self.spec.k_folds)]
        if self.spec.test_fraction:
            partitions.append((TEST, TEST_FOLD))

        return [
            self.bag(slide, bag_id(slide['file_id'], role, fold), role, fold)
            for slide in self.slides
            for role, fold in partitions
        ]

    def notes(self) -> List[str]:
        shards = self.spec.bags_per_slide
        needed = shards * self.spec.min_bag_tiles
        return [
            f"each slide is cut into {shards} pseudo-bags, so a slide needs "
            f"{needed:,}+ tiles to keep every shard above min_bag_tiles="
            f"{self.spec.min_bag_tiles}; thinner slides will drop shards",
            f"this rung trains on {shards}x more bags per slide than the others; "
            f"budget training in gradient steps rather than epochs to keep the "
            f"comparison fair",
        ]
