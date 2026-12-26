from typing import Iterable, List, Sequence

from data.splits.methods.tile_wise import tile_shard
from data.splits.schemes import TILE
from data.splits.spec import SplitSpec


def tile_key(x, y) -> str:
    return f'{int(x)}_{int(y)}'


def tile_keys(coords: Iterable[Sequence]) -> List[str]:
    return [tile_key(x, y) for x, y in coords]


def bag_shard(spec: SplitSpec, row: dict, tile_ids: Sequence) -> List:
    if spec.split_by != TILE:
        return list(tile_ids)

    target = (row['role'], int(row['fold']))
    return [
        tile_id for tile_id in tile_ids
        if tile_shard(spec, row['file_id'], tile_id) == target
    ]


def bag_tiles(spec: SplitSpec, row: dict, tile_ids: Sequence) -> List:
    tiles = bag_shard(spec, row, tile_ids)
    return tiles if len(tiles) >= spec.min_bag_tiles else []
