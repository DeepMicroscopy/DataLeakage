import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.config import config

ANNOTATIONS_JSON = 'MIDOG.json'
DEFAULT_COHORT = 'MIDOG2021'

MITOTIC_FIGURE = 1
HARD_NEGATIVE = 2
CATEGORY_NAMES = {MITOTIC_FIGURE: 'mitotic figure', HARD_NEGATIVE: 'not mitotic figure'}


@dataclass(frozen=True)
class Scanner:
    key: str
    name: str
    first_case: int
    last_case: int
    mpp: float
    annotated: bool = True

    @property
    def case_ids(self) -> range:
        return range(self.first_case, self.last_case + 1)


SCANNERS: Tuple[Scanner, ...] = (
    Scanner('hamamatsu_xr', 'Hamamatsu XR NanoZoomer 2.0-RS', 1, 50, 0.230),
    Scanner('hamamatsu_s360', 'Hamamatsu S360', 51, 100, 0.230),
    Scanner('aperio_cs2', 'Aperio ScanScope CS2', 101, 150, 0.250),
    Scanner('leica_gt450', 'Leica GT450', 151, 200, 0.260, annotated=False),
)

SCANNERS_BY_KEY: Dict[str, Scanner] = {scanner.key: scanner for scanner in SCANNERS}
ANNOTATED_SCANNERS: Tuple[Scanner, ...] = tuple(s for s in SCANNERS if s.annotated)


def scanner_for(case_id: int) -> Scanner:
    for scanner in SCANNERS:
        if case_id in scanner.case_ids:
            return scanner
    raise ValueError(f'Case {case_id} is outside the MIDOG 2021 range 1-200')


@dataclass
class Case:
    case_id: int
    file_name: str
    path: Path
    width: int
    height: int
    scanner: Scanner
    boxes: np.ndarray
    labels: np.ndarray

    @property
    def mpp(self) -> float:
        return self.scanner.mpp

    @property
    def n_mitoses(self) -> int:
        return int((self.labels == MITOTIC_FIGURE).sum())

    @property
    def n_hard_negatives(self) -> int:
        return int((self.labels == HARD_NEGATIVE).sum())

    @property
    def exists(self) -> bool:
        return self.path.is_file()


def _boxes_for(annotations: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    if not annotations:
        return np.zeros((0, 4), dtype=np.int32), np.zeros((0,), dtype=np.int64)
    boxes = np.array([a['bbox'] for a in annotations], dtype=np.int32)
    labels = np.array([a['category_id'] for a in annotations], dtype=np.int64)
    return boxes, labels


class MidogCohort:
    def __init__(self, cohort: str = DEFAULT_COHORT, root: Optional[Path] = None):
        self.name = cohort
        self.directory = Path(root) if root else config.dataset_root / cohort
        self.annotations_path = self.directory / ANNOTATIONS_JSON
        self._cases: Optional[List[Case]] = None

    @property
    def cases(self) -> List[Case]:
        if self._cases is None:
            self._cases = self._load()
        return self._cases

    def _load(self) -> List[Case]:
        if not self.annotations_path.is_file():
            raise FileNotFoundError(
                f'{self.annotations_path} not found. Fetch it with '
                f'"python scripts/download_zenodo.py --include {ANNOTATIONS_JSON} 4643381"')

        with open(self.annotations_path, encoding='utf-8') as handle:
            payload = json.load(handle)

        by_image: Dict[int, List[dict]] = {}
        for annotation in payload['annotations']:
            by_image.setdefault(annotation['image_id'], []).append(annotation)

        cases = []
        for image in payload['images']:
            case_id = int(Path(image['file_name']).stem)
            boxes, labels = _boxes_for(by_image.get(image['id'], []))
            cases.append(
                Case(
                    case_id=case_id,
                    file_name=image['file_name'],
                    path=self.directory / image['file_name'],
                    width=image['width'],
                    height=image['height'],
                    scanner=scanner_for(case_id),
                    boxes=boxes,
                    labels=labels,
                )
            )
        return sorted(cases, key=lambda case: case.case_id)

    def select(
            self, annotated_only: bool = True,
            downloaded_only: bool = True,
            scanners: Optional[List[str]] = None,
            case_ids: Optional[List[int]] = None
    ) -> List[Case]:
        cases = self.cases
        if annotated_only:
            cases = [case for case in cases if case.scanner.annotated]
        if scanners:
            keys = set(scanners)
            cases = [case for case in cases if case.scanner.key in keys]
        if case_ids:
            wanted = set(case_ids)
            cases = [case for case in cases if case.case_id in wanted]
        if downloaded_only:
            cases = [case for case in cases if case.exists]
        return cases

    def by_scanner(self, cases: Optional[List[Case]] = None) -> Dict[str, List[Case]]:
        groups: Dict[str, List[Case]] = {scanner.key: [] for scanner in SCANNERS}
        for case in (self.cases if cases is None else cases):
            groups[case.scanner.key].append(case)
        return {key: group for key, group in groups.items() if group}
