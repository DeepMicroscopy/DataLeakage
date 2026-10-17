import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageDraw

from data.utils.cohort import write_csv
from preprocessing.scc.cohort import (
    BACKGROUND,
    CLASS_INDEX,
    INDEX_NAMES,
    NUM_CLASSES,
    SccCohort,
    Slide,
)
from utils.config import config
from utils.logger import logger

INDEX_CSV = 'tile_index.csv'
PROTOCOL_TXT = 'tiling_protocol.txt'
SLIDES_DIR = 'slides'
IMAGE_SUFFIX = '_image.png'
MASK_SUFFIX = '_mask.png'

INDEX_FIELDS = ('tile_id', 'slide_key', 'sample_id', 'scanner', 'x', 'y', 'size',
                'tissue_frac', 'label_frac', 'n_classes', 'classes', 'pixels')

TISSUE_THRESHOLD_GREY = 220


@dataclass(frozen=True)
class TileSpec:
    patch_size: int = 256
    stride: int = 256
    target_mpp: float = 0.5
    tissue_threshold: float = 0.1
    label_threshold: float = 0.0
    keep_empty: bool = False
    flush_border: bool = False

    def __post_init__(self):
        if self.patch_size < 1:
            raise ValueError(f'patch_size must be >= 1, got {self.patch_size}')
        if not 1 <= self.stride <= self.patch_size:
            raise ValueError(f'stride must be in [1, patch_size], got {self.stride}')
        if self.target_mpp <= 0:
            raise ValueError(f'target_mpp must be > 0, got {self.target_mpp}')
        for name in ('tissue_threshold', 'label_threshold'):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'{name} must be in [0, 1], got {value}')

    @classmethod
    def from_config(cls, **overrides) -> 'TileSpec':
        get = lambda key, default: config.get(f'scc.tiling.{key}', default)
        patch_size = get('patch_size', 256)
        values = dict(
            patch_size=patch_size,
            stride=get('stride', patch_size),
            target_mpp=get('target_mpp', 0.5),
            tissue_threshold=get('tissue_threshold', 0.1),
            label_threshold=get('label_threshold', 0.0),
            keep_empty=get('keep_empty', False),
            flush_border=get('flush_border', False),
        )
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    @property
    def microns(self) -> float:
        return self.patch_size * self.target_mpp

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass
class Tile:
    tile_id: str
    slide_key: str
    sample_id: str
    scanner: str
    x: int
    y: int
    size: int
    tissue_frac: float
    counts: Dict[int, int]

    @property
    def label_frac(self) -> float:
        labelled = sum(count for index, count in self.counts.items() if index != BACKGROUND)
        return labelled / (self.size * self.size)

    @property
    def classes(self) -> List[int]:
        return sorted(index for index in self.counts if index != BACKGROUND)

    def row(self) -> dict:
        return {
            'tile_id': self.tile_id,
            'slide_key': self.slide_key,
            'sample_id': self.sample_id,
            'scanner': self.scanner,
            'x': self.x,
            'y': self.y,
            'size': self.size,
            'tissue_frac': round(self.tissue_frac, 4),
            'label_frac': round(self.label_frac, 4),
            'n_classes': len(self.classes),
            'classes': ' '.join(str(index) for index in self.classes),
            'pixels': ' '.join(f'{index}:{self.counts[index]}'
                               for index in sorted(self.counts)),
        }


def grid_positions(extent: int, patch: int, stride: int,
                   flush_border: bool = False) -> List[int]:
    """Start offsets along one axis.

    MIDOG closes the grid with an extra offset flush against the border, which
    overlaps its neighbour by whatever the remainder happens to be. That is fine
    for detection, where a box belongs to exactly one tile by its centre, but not
    here: two overlapping tiles are near-duplicates, and if the tile-wise rung
    puts one in train and the other in val it measures the overlap rather than
    the split. With `flush_border` off the remainder strip is dropped instead,
    and the grid is strictly disjoint.
    """
    if extent <= patch:
        return [0]
    positions = list(range(0, extent - patch + 1, stride))
    if flush_border and positions[-1] != extent - patch:
        positions.append(extent - patch)
    return positions


def read_polygons(cohort: SccCohort, slide: Slide) -> List[Tuple[int, List[Tuple[float, float]]]]:
    """Ordered rings for one slide, straight from the annotation database."""
    import sqlite3

    connection = sqlite3.connect(f'file:{cohort.sqlite_path}?mode=ro', uri=True)
    try:
        rows = connection.execute(
            'select a.uid, a.agreedClass, c.coordinateX, c.coordinateY '
            'from Annotations a '
            'join Annotations_coordinates c on c.annoId = a.uid '
            'where a.slide = ? and a.deleted = 0 '
            'order by a.uid, c.orderIdx', (slide.slide_id,))
        rings: Dict[int, Tuple[int, List[Tuple[float, float]]]] = {}
        for uid, class_id, x, y in rows:
            rings.setdefault(uid, (class_id, []))[1].append((x, y))
    finally:
        connection.close()
    return list(rings.values())


def resample(path: Path, scale: float) -> np.ndarray:
    """Read the smallest pyramid level that still exceeds the target, then resize."""
    with tifffile.TiffFile(path) as handle:
        series = handle.series[0]
        levels = series.levels
        full_h, full_w = levels[0].shape[:2]
        target_w, target_h = round(full_w * scale), round(full_h * scale)

        usable = [i for i, level in enumerate(levels) if level.shape[1] >= target_w]
        index = max(usable) if usable else 0
        image = levels[index].asarray()

    if image.ndim == 3 and image.shape[0] in (3, 4):
        image = np.moveaxis(image, 0, -1)
    image = np.ascontiguousarray(image[..., :3])

    if (image.shape[1], image.shape[0]) != (target_w, target_h):
        interpolation = cv2.INTER_AREA if target_w < image.shape[1] else cv2.INTER_LINEAR
        image = cv2.resize(image, (target_w, target_h), interpolation=interpolation)
    return image


def rasterize(polygons, scale: float, width: int, height: int) -> np.ndarray:
    """Burn every polygon into one label image, in the resampled pixel grid.

    Polygons are drawn largest first so that a small region nested inside a large
    one -- SCC inside Dermis, say -- keeps its own class instead of being painted
    over by its container.
    """
    canvas = Image.new('L', (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)

    def ring_area(points) -> float:
        n = len(points)
        return abs(sum(points[i][0] * points[(i + 1) % n][1] -
                       points[(i + 1) % n][0] * points[i][1] for i in range(n))) / 2

    for class_id, points in sorted(polygons, key=lambda item: -ring_area(item[1])):
        if len(points) < 3:
            continue
        scaled = [(px * scale, py * scale) for px, py in points]
        draw.polygon(scaled, fill=CLASS_INDEX[class_id])
    return np.asarray(canvas, dtype=np.uint8)


def tissue_fraction(rgb: np.ndarray) -> float:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float((grey < TISSUE_THRESHOLD_GREY).mean())


def tile_slide(slide: Slide, image: np.ndarray, mask: np.ndarray, spec: TileSpec) -> List[Tile]:
    height, width = mask.shape[:2]
    tiles: List[Tile] = []

    for y in grid_positions(height, spec.patch_size, spec.stride, spec.flush_border):
        for x in grid_positions(width, spec.patch_size, spec.stride, spec.flush_border):
            window = mask[y:y + spec.patch_size, x:x + spec.patch_size]
            values, counts = np.unique(window, return_counts=True)
            tile = Tile(
                tile_id=f'{slide.key}_{x}_{y}',
                slide_key=slide.key,
                sample_id=slide.sample_id,
                scanner=slide.scanner.key,
                x=x, y=y, size=spec.patch_size,
                tissue_frac=tissue_fraction(
                    image[y:y + spec.patch_size, x:x + spec.patch_size]),
                counts={int(v): int(c) for v, c in zip(values, counts)},
            )
            if tile.tissue_frac < spec.tissue_threshold:
                continue
            if tile.label_frac < spec.label_threshold:
                continue
            if not spec.keep_empty and not tile.classes:
                continue
            tiles.append(tile)
    return tiles


def slide_paths(out_dir: Path, slide_key: str) -> Tuple[Path, Path]:
    root = Path(out_dir) / SLIDES_DIR
    return root / f'{slide_key}{IMAGE_SUFFIX}', root / f'{slide_key}{MASK_SUFFIX}'


def write_slide(out_dir: Path, slide_key: str, image: np.ndarray, mask: np.ndarray):
    image_path, mask_path = slide_paths(out_dir, slide_key)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), mask)


def read_index(out_dir: Path) -> List[dict]:
    import csv

    path = Path(out_dir) / INDEX_CSV
    if not path.is_file():
        raise FileNotFoundError(f'No tile index at {path}. Run "python main.py scc-tiling" first.')
    with open(path, encoding='utf-8', newline='') as handle:
        return [
            {**row,
             'x': int(row['x']), 'y': int(row['y']), 'size': int(row['size']),
             'tissue_frac': float(row['tissue_frac']),
             'label_frac': float(row['label_frac']),
             'n_classes': int(row['n_classes']),
             'classes': [int(value) for value in row['classes'].split()] if row['classes'] else [],
             'counts': {int(pair.split(':')[0]): int(pair.split(':')[1])
                        for pair in row['pixels'].split()} if row.get('pixels') else {}}
            for row in csv.DictReader(handle)
        ]


def write_index(tiles: Sequence[Tile], out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / INDEX_CSV, INDEX_FIELDS,
        [[tile.row()[field] for field in INDEX_FIELDS] for tile in tiles]
    )
    return out_dir / INDEX_CSV


class SccTilingRunner:
    def __init__(
            self,
            cohort: str = 'CanineSCC',
            spec: Optional[TileSpec] = None,
            scanners: Optional[List[str]] = None,
            samples: Optional[List[str]] = None,
            limit: Optional[int] = None,
            data_root: Optional[Path] = None,
            out_root: Optional[Path] = None,
    ):
        self.cohort_name = cohort
        self.cohort = SccCohort(cohort, root=data_root)
        self.spec = spec or TileSpec.from_config()
        self.scanners = scanners
        self.samples = samples
        self.limit = limit
        self.out_dir = (Path(out_root) if out_root else config.cache_dir / 'tiles' / cohort)

    def _selected(self) -> List[Slide]:
        slides = self.cohort.select(scanners=self.scanners, samples=self.samples, downloaded_only=True)
        return slides[:self.limit] if self.limit else slides

    def run(self) -> List[Tile]:
        slides = self._selected()
        wanted = self.cohort.select(scanners=self.scanners, samples=self.samples)
        missing = [slide.key for slide in wanted if not slide.exists]

        logger.header(f'Tiling {len(slides)} CanineSCC slide(s) from {self.cohort_name}')
        logger.result('Grid', f'{self.spec.patch_size} px @ {self.spec.target_mpp} um/px '
                              f'({self.spec.microns:.0f} um), stride {self.spec.stride}')
        logger.result('Output', self.out_dir)
        if missing:
            shown = ', '.join(missing[:6])
            logger.warning(f'{len(missing)} slide(s) not downloaded, skipped: '
                           f'{shown}{" ..." if len(missing) > 6 else ""}')
        if not slides:
            raise FileNotFoundError(
                f'No CanineSCC slide images under {self.cohort.directory}. '
                f'Fetch them with "python scripts/download_zenodo.py 7418555".')

        tiles: List[Tile] = []
        for position, slide in enumerate(slides, start=1):
            scale = slide.scanner.mpp / self.spec.target_mpp
            image = resample(slide.path, scale)
            mask = rasterize(read_polygons(self.cohort, slide), scale, image.shape[1], image.shape[0])
            write_slide(self.out_dir, slide.key, image, mask)

            found = tile_slide(slide, image, mask, self.spec)
            tiles.extend(found)
            logger.progress(f'[{position}/{len(slides)}] {slide.key}  '
                            f'{image.shape[1]}x{image.shape[0]}  {len(found)} tiles')

        write_index(tiles, self.out_dir)
        self._report(slides, tiles, missing)
        return tiles

    def _report(self, slides: List[Slide], tiles: List[Tile], missing: List[str]):
        logger.subsection('Tiling summary')
        logger.result('Slides', len(slides))
        logger.result('Tiles', f'{len(tiles):,}')
        multi = sum(1 for tile in tiles if len(tile.classes) > 1)
        logger.result('Tiles with >1 class', f'{multi:,} ({multi / max(len(tiles), 1):.1%})')
        logger.result('Protocol', self._write_protocol(slides, tiles, missing))

    def _write_protocol(
            self,
            slides: List[Slide],
            tiles: List[Tile],
            missing: List[str]
    ) -> Path:
        pixels: Dict[int, int] = {}
        for tile in tiles:
            for index, count in tile.counts.items():
                pixels[index] = pixels.get(index, 0) + count
        total = max(sum(pixels.values()), 1)

        header = f'{"class":<20} {"index":>6} {"tiles":>8} {"pixels":>14} {"% pixels":>10}'
        lines = [
            'CanineSCC tiling protocol',
            '=' * len(header),
            f'Cohort        : {self.cohort_name}',
            f'Grid          : {self.spec.patch_size} px, stride {self.spec.stride}'
            + ('' if self.spec.flush_border else ' (disjoint; border remainder dropped)'),
            f'Resampled to  : {self.spec.target_mpp} um/px '
            f'({self.spec.microns:.0f} um per tile, identical on every scanner)',
            f'Kept a tile if: tissue >= {self.spec.tissue_threshold:.0%}'
            + (f', label >= {self.spec.label_threshold:.0%}' if self.spec.label_threshold else '')
            + ('' if self.spec.keep_empty else ', and it carries at least one class'),
            f'Output        : {self.out_dir}',
            '',
            f'Slides tiled  : {len(slides)}'
            + (f'  ({len(missing)} not downloaded)' if missing else ''),
            f'Tiles         : {len(tiles):,}',
            '',
            header,
        ]
        for index in range(NUM_CLASSES):
            in_tiles = sum(1 for tile in tiles if index in tile.counts)
            count = pixels.get(index, 0)
            lines.append(f'{INDEX_NAMES[index]:<20} {index:>6} {in_tiles:>8,} '
                         f'{count:>14,} {100 * count / total:>9.2f}%')

        by_scanner: Dict[str, int] = {}
        for tile in tiles:
            by_scanner[tile.scanner] = by_scanner.get(tile.scanner, 0) + 1
        lines += ['', f'{"scanner":<10} {"slides":>7} {"tiles":>9}']
        for key in sorted(by_scanner):
            n_slides = len({s.key for s in slides if s.scanner.key == key})
            lines.append(f'{key:<10} {n_slides:>7} {by_scanner[key]:>9,}')

        path = self.out_dir / PROTOCOL_TXT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        with open(self.out_dir / 'tiling_spec.json', 'w', encoding='utf-8') as handle:
            json.dump({'spec': self.spec.to_dict(), 'classes': INDEX_NAMES}, handle, indent=2)
            handle.write('\n')
        return path
