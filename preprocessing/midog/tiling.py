import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data.utils.cohort import write_csv
from preprocessing.midog.cohort import HARD_NEGATIVE, MITOTIC_FIGURE, Case, MidogCohort
from utils.config import config
from utils.logger import logger

INDEX_CSV = 'patch_index.csv'
BOXES_JSON = 'patch_boxes.json'
PROTOCOL_TXT = 'tiling_protocol.txt'

INDEX_FIELDS = ('patch_id', 'case_id', 'scanner', 'mpp', 'x', 'y', 'size', 'n_mitosis', 'n_hardneg')

EMPTY_BOXES = np.zeros((0, 4), dtype=np.int32)
EMPTY_LABELS = np.zeros((0,), dtype=np.int64)


@dataclass(frozen=True)
class TileSpec:
    patch_size: int = 512
    stride: int = 512
    min_box_visibility: float = 0.5
    keep_empty: bool = True

    def __post_init__(self):
        if self.patch_size < 1:
            raise ValueError(f'patch_size must be >= 1, got {self.patch_size}')
        if not 1 <= self.stride <= self.patch_size:
            raise ValueError(f'stride must be in [1, patch_size], got {self.stride}')
        if not 0.0 <= self.min_box_visibility <= 1.0:
            raise ValueError(
                f'min_box_visibility must be in [0, 1], got {self.min_box_visibility}')

    @classmethod
    def from_config(cls) -> 'TileSpec':
        patch_size = config.get('midog.tiling.patch_size', 512)
        return cls(
            patch_size=patch_size,
            stride=config.get('midog.tiling.stride', patch_size),
            min_box_visibility=config.get('midog.tiling.min_box_visibility', 0.5),
            keep_empty=config.get('midog.tiling.keep_empty', True),
        )

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass
class Patch:
    patch_id: str
    case_id: int
    scanner: str
    mpp: float
    x: int
    y: int
    size: int
    boxes: np.ndarray
    labels: np.ndarray

    @property
    def n_mitosis(self) -> int:
        return int((self.labels == MITOTIC_FIGURE).sum())

    @property
    def n_hardneg(self) -> int:
        return int((self.labels == HARD_NEGATIVE).sum())

    def row(self) -> dict:
        return {
            'patch_id': self.patch_id, 'case_id': self.case_id,
            'scanner': self.scanner, 'mpp': self.mpp,
            'x': self.x, 'y': self.y, 'size': self.size,
            'n_mitosis': self.n_mitosis, 'n_hardneg': self.n_hardneg
        }


def grid_positions(extent: int, patch: int, stride: int) -> List[int]:
    if extent <= patch:
        return [0]
    positions = list(range(0, extent - patch + 1, stride))
    if positions[-1] != extent - patch:
        positions.append(extent - patch)
    return positions


def assign_boxes(
        boxes: np.ndarray,
        labels: np.ndarray,
        x: int, y: int,
        size: int,
        min_visibility: float
) -> Tuple[np.ndarray, np.ndarray]:
    if len(boxes) == 0:
        return EMPTY_BOXES.copy(), EMPTY_LABELS.copy()

    centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
    centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
    inside = ((centers_x >= x) & (centers_x < x + size) & (centers_y >= y) & (centers_y < y + size))
    if not inside.any():
        return EMPTY_BOXES.copy(), EMPTY_LABELS.copy()

    selected = boxes[inside].astype(np.int64)
    kept_labels = labels[inside]

    clipped = np.clip(selected - np.array([x, y, x, y], dtype=np.int64), 0, size)

    area = (selected[:, 2] - selected[:, 0]) * (selected[:, 3] - selected[:, 1])
    clipped_area = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
    visibility = np.where(area > 0, clipped_area / np.maximum(area, 1), 0.0)

    visible = visibility >= min_visibility
    return clipped[visible].astype(np.int32), kept_labels[visible]


def tile_case(case: Case, spec: TileSpec) -> List[Patch]:
    patches = []
    for y in grid_positions(case.height, spec.patch_size, spec.stride):
        for x in grid_positions(case.width, spec.patch_size, spec.stride):
            boxes, labels = assign_boxes(case.boxes, case.labels, x, y, spec.patch_size, spec.min_box_visibility)
            if not spec.keep_empty and len(boxes) == 0:
                continue
            patches.append(
                Patch(
                    patch_id=f'{case.case_id:03d}_{x}_{y}',
                    case_id=case.case_id,
                    scanner=case.scanner.key,
                    mpp=case.mpp,
                    x=x, y=y, size=spec.patch_size,
                    boxes=boxes, labels=labels,
                )
            )
    return patches


def write_index(patches: Sequence[Patch], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / INDEX_CSV,
        INDEX_FIELDS,
        [
            [patch.row()[field] for field in INDEX_FIELDS]
            for patch in patches
        ]
    )

    boxes = {
        patch.patch_id: [
            [*map(int, box), int(label)]
            for box, label in zip(patch.boxes, patch.labels)
        ]
        for patch in patches if len(patch.boxes)
    }

    with open(out_dir / BOXES_JSON, 'w', encoding='utf-8') as handle:
        json.dump(boxes, handle)
        handle.write('\n')
    return out_dir / INDEX_CSV


def load_boxes(out_dir: Path) -> Dict[str, np.ndarray]:
    with open(Path(out_dir) / BOXES_JSON, encoding='utf-8') as handle:
        payload = json.load(handle)
    return {key: np.array(value, dtype=np.int32) for key, value in payload.items()}


class MidogTilingRunner:
    def __init__(
            self,
            cohort: str = 'MIDOG2021',
            spec: Optional[TileSpec] = None,
            scanners: Optional[List[str]] = None,
            case_ids: Optional[List[int]] = None,
            limit: Optional[int] = None,
            out_root: Optional[Path] = None,
    ):
        self.cohort_name = cohort
        self.cohort = MidogCohort(cohort)
        self.spec = spec or TileSpec.from_config()
        self.scanners = scanners
        self.case_ids = case_ids
        self.limit = limit
        self.out_dir = Path(out_root) if out_root else config.cache_dir / 'patches' / cohort

    def _selected(self) -> List[Case]:
        cases = self.cohort.select(scanners=self.scanners, case_ids=self.case_ids)
        return cases[:self.limit] if self.limit else cases

    def run(self) -> List[Patch]:
        cases = self._selected()
        missing = [
            case.case_id
            for case in self.cohort.select(downloaded_only=False, scanners=self.scanners, case_ids=self.case_ids)
            if not case.exists
        ]

        logger.header(f'Tiling {len(cases)} MIDOG case(s) from {self.cohort_name}')
        logger.result('Patch grid', f'{self.spec.patch_size} px, stride {self.spec.stride}')
        logger.result('Output', self.out_dir)
        if missing:
            shown = ', '.join(str(case_id) for case_id in missing[:10])
            logger.warning(
                f'{len(missing)} annotated case(s) not downloaded, skipped: {shown}{" ..." if len(missing) > 10 else ""}')
        if not cases:
            raise FileNotFoundError(f'No annotated MIDOG ROIs under {self.cohort.directory}')

        patches: List[Patch] = []
        for case in cases:
            patches.extend(tile_case(case, self.spec))

        write_index(patches, self.out_dir)
        self._report(cases, patches, missing)
        return patches

    def _report(self, cases: List[Case], patches: List[Patch], missing: List[int]):
        positives = [patch for patch in patches if patch.n_mitosis]

        logger.subsection('Tiling summary')
        logger.result('Cases', len(cases))
        logger.result('Patches', len(patches))
        logger.result('Patches with a mitosis', f'{len(positives)} ({len(positives) / max(len(patches), 1):.1%})')
        logger.result(
            'Mitoses kept',
            f'{sum(p.n_mitosis for p in patches)} of {sum(case.n_mitoses for case in cases)}'
        )
        logger.result(
            'Hard negatives kept',
            f'{sum(p.n_hardneg for p in patches)} of {sum(case.n_hard_negatives for case in cases)}'
        )
        logger.result('Protocol', self._write_protocol(cases, patches, missing))

    def _write_protocol(self, cases: List[Case], patches: List[Patch], missing: List[int]) -> Path:
        by_scanner: Dict[str, List[Patch]] = {}
        for patch in patches:
            by_scanner.setdefault(patch.scanner, []).append(patch)

        header = (
            f'{"scanner":<16} {"mpp":>6} {"cases":>6} {"patches":>9} {"mitosis":>8} {"hardneg":>8} {"pos patches":>12}')

        lines = [
            'MIDOG tiling protocol',
            '=' * len(header),
            f'Cohort           : {self.cohort_name}',
            f'Patch            : {self.spec.patch_size} px, stride {self.spec.stride}',
            f'Box assignment   : centre in patch, clipped, kept if at least '
            f'{self.spec.min_box_visibility:.0%} visible',
            f'Empty patches    : {"kept" if self.spec.keep_empty else "dropped"}',
            f'Output           : {self.out_dir}',
            '',
            f'Cases tiled      : {len(cases)}'
            + (f'  ({len(missing)} not downloaded)' if missing else ''),
            f'Patches          : {len(patches):,}',
            '',
            header,
        ]

        for key, group in sorted(by_scanner.items()):
            scanner_cases = [case for case in cases if case.scanner.key == key]
            lines.append(
                f'{key:<16} {scanner_cases[0].mpp:>6.3f} {len(scanner_cases):>6} '
                f'{len(group):>9,} {sum(p.n_mitosis for p in group):>8} '
                f'{sum(p.n_hardneg for p in group):>8} '
                f'{sum(1 for p in group if p.n_mitosis):>12,}')

        dropped = (sum(case.n_mitoses for case in cases) - sum(patch.n_mitosis for patch in patches))
        lines += ['', f'Mitoses lost to the visibility floor: {dropped}']

        path = self.out_dir / PROTOCOL_TXT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return path
