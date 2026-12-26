import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile

from preprocessing.midog.cohort import MITOTIC_FIGURE, Case, Scanner
from preprocessing.midog.tiling import INDEX_CSV, Patch, TileSpec, tile_case, write_index
from utils.config import config
from utils.logger import logger

MIDOG2021_TEST = 'MIDOG2021_TEST'
TEST_PROTOCOL_TXT = 'external_protocol.txt'

PIXEL_COORDINATES = 100.0

EXCLUDED_SCANNERS: Tuple[Scanner, ...] = (
    Scanner('hamamatsu_xr', 'Hamamatsu NanoZoomer XR', 0, 19, 0.23),
)

TEST_SCANNERS: Tuple[Scanner, ...] = (
    Scanner('leica_gt450', 'Leica Aperio GT 450', 20, 39, 0.2635),
    Scanner('3dhistech_p1000', '3DHISTECH Pannoramic 1000', 40, 59, 0.2425),
    Scanner('hamamatsu_2_0rs', 'Hamamatsu NanoZoomer 2.0RS', 60, 79, 0.2274),
)


def external_cohort() -> str:
    return config.get('midog.external.cohort', MIDOG2021_TEST)


def is_excluded(case_id: int) -> bool:
    return any(case_id in scanner.case_ids for scanner in EXCLUDED_SCANNERS)


def test_scanner_for(case_id: int) -> Scanner:
    if is_excluded(case_id):
        raise ValueError(f'Case {case_id} comes from an excluded scanner and must never be used')
    for scanner in TEST_SCANNERS:
        if case_id in scanner.case_ids:
            return scanner
    raise ValueError(f'Case {case_id} is outside the MIDOG 2021 test range 0-79')


def check_index(out_dir: Path) -> Path:
    with open(out_dir / INDEX_CSV, encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    banned = {scanner.key for scanner in EXCLUDED_SCANNERS}
    found = sorted(
        {int(row['case_id']) for row in rows if is_excluded(int(row['case_id'])) or row['scanner'] in banned})
    if found:
        raise ValueError(
            f'{out_dir / INDEX_CSV} holds {len(found)} case(s) of an excluded scanner ({found[:5]}...). '
            f'Delete {out_dir} by hand and run midog-ext-tiling again')
    return out_dir


def slide_shape(path: Path) -> Tuple[int, int]:
    with tifffile.TiffFile(path) as tiff:
        height, width = tiff.pages[0].shape[:2]
    return int(width), int(height)


class MidogTestCohort:
    def __init__(self, cohort: Optional[str] = None, root: Optional[Path] = None):
        self.name = cohort or external_cohort()
        self.directory = Path(root) if root else config.dataset_root / self.name
        self.labels_path: Optional[Path] = None
        self.third_values: Counter = Counter()
        self.label_rule = ''
        self.units = ''
        self.unlabelled: List[str] = []
        self.excluded: List[str] = []
        self._cases: Optional[List[Case]] = None

    @property
    def cases(self) -> List[Case]:
        if self._cases is None:
            self._cases = self._load()
        return self._cases

    def _labels_file(self) -> Path:
        found = sorted(self.directory.glob('*.json'))
        if len(found) != 1:
            raise FileNotFoundError(
                f'Expected one label file (*.json) in {self.directory}, found {[path.name for path in found]}')
        return found[0]

    def _label_map(self) -> Dict[float, int]:
        values = sorted(self.third_values)
        if len(values) > 1:
            raise ValueError(f'The third value of the points takes {len(values)} values {values}; expected one')
        self.label_rule = f'third value is {values[0] if values else "-"} for every point: every point is a mitotic figure'
        return {value: MITOTIC_FIGURE for value in values}

    def _load(self) -> List[Case]:
        self.labels_path = self._labels_file()
        with open(self.labels_path, encoding='utf-8') as handle:
            points = json.load(handle)

        every = sorted(self.directory.glob('*.tiff'))
        if not every:
            raise FileNotFoundError(f'No *.tiff ROIs in {self.directory}')
        self.excluded = [path.name for path in every if is_excluded(int(path.stem))]
        slides = [path for path in every if not is_excluded(int(path.stem))]
        points = {name: entries for name, entries in points.items() if not is_excluded(int(Path(name).stem))}

        names = {path.name for path in slides}
        stray = sorted(set(points) - names)
        if stray:
            raise KeyError(f'{len(stray)} labelled slide(s) have no ROI in {self.directory}, first few: {stray[:5]}')
        self.unlabelled = sorted(names - set(points))

        self.third_values = Counter(
            float(point[2]) for entries in points.values() for point in entries if len(point) > 2)
        mapping = self._label_map()
        largest = max((max(point[0], point[1]) for entries in points.values() for point in entries), default=0.0)
        in_pixels = largest > PIXEL_COORDINATES
        self.units = 'pixels' if in_pixels else 'millimetres, converted with the pixel size of the ROI scanner'
        half = config.get('midog.external.box_size', 50) / 2

        outside, cases = [], []
        for path in slides:
            scanner = test_scanner_for(int(path.stem))
            mpp = scanner.mpp
            width, height = slide_shape(path)
            entries = np.array(
                [[point[0], point[1], point[2] if len(point) > 2 else np.nan] for point in points.get(path.name, [])],
                dtype=np.float64
            ).reshape(-1, 3)
            centres = entries[:, :2] if in_pixels else entries[:, :2] * 1000.0 / mpp
            overshoot = np.max(np.stack([
                -centres[:, 0], centres[:, 0] - (width - 1), -centres[:, 1], centres[:, 1] - (height - 1),
                np.zeros(len(centres)),
            ]), axis=0) if len(centres) else np.zeros(0)
            off = overshoot > 0
            if off.any():
                outside.append(
                    f'{path.name} ({scanner.key}, {int(off.sum())} of {len(centres)}, up to {overshoot.max():.0f} px '
                    f'outside a {width}x{height} ROI)')

            labels = np.array(
                [MITOTIC_FIGURE if np.isnan(value) else mapping[float(value)] for value in entries[:, 2]],
                dtype=np.int64
            )
            boxes = np.rint(np.concatenate([centres - half, centres + half], axis=1)).astype(np.int32).reshape(-1, 4)
            cases.append(Case(
                case_id=int(path.stem), file_name=path.name, path=path, width=width, height=height,
                scanner=scanner, boxes=boxes, labels=labels,
            ))

        if outside:
            raise ValueError(
                f'Points fall outside their ROI in {len(outside)} slide(s), so the coordinates are not '
                f'{self.units}:\n  ' + '\n  '.join(outside))
        return sorted(cases, key=lambda case: case.case_id)


def test_patches_dir(cohort: Optional[str] = None) -> Path:
    return config.cache_dir / 'patches' / (cohort or external_cohort())


def protocol_lines(source: MidogTestCohort, patches: List[Patch], spec: TileSpec) -> List[str]:
    header = f'{"scanner":<16} {"mpp":>7} {"cases":>6} {"patches":>9} {"mitosis":>8} {"hardneg":>8}'
    lines = [
        'External cohort protocol',
        '=' * len(header),
        f'Cohort: {source.name} ({source.directory})',
        f'Labels: {source.labels_path.name}',
        f'Excluded, never read: {len(source.excluded)} ROIs of '
        + ', '.join(
            f'{scanner.name} ({scanner.first_case:03d}-{scanner.last_case:03d})' for scanner in EXCLUDED_SCANNERS)
        + ', a training scanner of every model',
        f'Coordinates: {source.units}',
        f'Boxes: {config.get("midog.external.box_size", 50)} px squares around each point',
        f'Patch: {spec.patch_size} px, stride {spec.stride}',
        '',
        header,
    ]
    for key in sorted({case.scanner.key for case in source.cases}):
        group = [case for case in source.cases if case.scanner.key == key]
        own = [patch for patch in patches if patch.scanner == key]
        lines.append(
            f'{key:<16} {np.mean([case.mpp for case in group]):>7.4f} {len(group):>6} {len(own):>9,} '
            f'{sum(patch.n_mitosis for patch in own):>8} {sum(patch.n_hardneg for patch in own):>8}')
    lines += [
        '',
        f'Cases: {len(source.cases)}',
        f'Patches: {len(patches):,}',
        f'Mitoses kept: {sum(patch.n_mitosis for patch in patches)} of {sum(case.n_mitoses for case in source.cases)}',
    ]
    return lines


def build_test_index(cohort: Optional[str] = None, spec: Optional[TileSpec] = None) -> Path:
    out_dir = test_patches_dir(cohort)
    if (out_dir / INDEX_CSV).is_file():
        logger.info(f'External patch index reused: {out_dir / INDEX_CSV}')
        return check_index(out_dir)

    source = MidogTestCohort(cohort)
    if any(is_excluded(case.case_id) for case in source.cases):
        raise RuntimeError('An excluded scanner reached the external cohort; nothing written')
    spec = spec or TileSpec.from_config()
    patches = [patch for case in source.cases for patch in tile_case(case, spec)]
    write_index(patches, out_dir)
    check_index(out_dir)
    (out_dir / TEST_PROTOCOL_TXT).write_text('\n'.join(protocol_lines(source, patches, spec)) + '\n', encoding='utf-8')
    return out_dir
