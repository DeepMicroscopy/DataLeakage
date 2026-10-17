import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.config import config

DEFAULT_COHORT = 'CanineSCC'
SQLITE_NAME = 'scc.sqlite'
JSON_NAME = 'scc.json'

SLIDE_NAME = re.compile(r'^(?P<sample>scc_\d+)_(?P<scanner>[a-z0-9]+)\.tif$')

REFERENCE_MPP = 0.25


@dataclass(frozen=True)
class Scanner:
    key: str
    name: str
    scale: float
    mpp: float

    @property
    def vendor(self) -> str:
        return self.name.split()[0]


SCANNERS: Tuple[Scanner, ...] = (
    Scanner('cs2', 'Aperio ScanScope CS2', 1.0000, 0.2500),
    Scanner('p1000', '3DHistech Pannoramic 1000', 1.0194, 0.2452),
    Scanner('nz20', 'Hamamatsu NanoZoomer 2.0-HT', 1.1158, 0.2240),
    Scanner('nz210', 'Hamamatsu NanoZoomer S210', 1.1473, 0.2179),
    Scanner('gt450', 'Aperio GT450', 0.9625, 0.2597),
)

SCANNERS_BY_KEY: Dict[str, Scanner] = {scanner.key: scanner for scanner in SCANNERS}
SCANNER_KEYS: Tuple[str, ...] = tuple(scanner.key for scanner in SCANNERS)

CLASS_NAMES: Dict[int, str] = {
    1: 'Bone', 2: 'Cartilage', 3: 'Dermis', 4: 'Epidermis', 5: 'Subcutis',
    6: 'Inflamm/Necrosis', 7: 'Melanoma', 8: 'Plasmacytoma', 9: 'Mast Cell Tumor',
    10: 'PNST', 11: 'SCC', 12: 'Trichoblastoma', 13: 'Histiocytoma',
}
TUMOUR = 11

USED_CLASSES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 11)
BACKGROUND = 0
CLASS_INDEX: Dict[int, int] = {raw: i for i, raw in enumerate(USED_CLASSES, start=1)}
INDEX_NAMES: Dict[int, str] = {BACKGROUND: 'Background', **{i: CLASS_NAMES[raw] for raw, i in CLASS_INDEX.items()}}
NUM_CLASSES = len(INDEX_NAMES)


def scanner_for(key: str) -> Scanner:
    try:
        return SCANNERS_BY_KEY[key]
    except KeyError:
        raise ValueError(f"Unknown scanner '{key}'; expected one of {list(SCANNER_KEYS)}") from None


@dataclass
class Slide:
    slide_id: int
    file_name: str
    sample_id: str
    scanner: Scanner
    width: int
    height: int
    directory: Path
    counts: Dict[int, int] = field(default_factory=dict)
    areas: Dict[int, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return Path(self.file_name).stem

    @property
    def path(self) -> Path:
        return self.directory / self.file_name

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def n_annotations(self) -> int:
        return sum(self.counts.values())

    @property
    def tumour_area(self) -> float:
        return self.areas.get(TUMOUR, 0.0)

    @property
    def annotated_area(self) -> float:
        return sum(self.areas.values())

    def row(self) -> dict:
        return {
            'slide_id': self.slide_id,
            'file_name': self.file_name,
            'slide_key': self.key,
            'sample_id': self.sample_id,
            'scanner': self.scanner.key,
            'width': self.width,
            'height': self.height,
            'mpp': self.scanner.mpp,
            'n_annotations': self.n_annotations,
            'tumour_area': round(self.tumour_area, 1),
            'annotated_area': round(self.annotated_area, 1),
        }


def parse_name(file_name: str) -> Tuple[str, str]:
    match = SLIDE_NAME.match(file_name)
    if not match:
        raise ValueError(f'Unparsable CanineSCC slide name: {file_name} (expected scc_<nn>_<scanner>.tif)')

    return match['sample'], match['scanner']


def polygon_area(points) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return abs(total) / 2


class SccCohort:
    def __init__(self, cohort: str = DEFAULT_COHORT, root: Optional[Path] = None):
        self.name = cohort
        self.directory = Path(root) if root else config.dataset_root / cohort
        self._slides: Optional[List[Slide]] = None

    @property
    def sqlite_path(self) -> Path:
        return self.directory / SQLITE_NAME

    @property
    def json_path(self) -> Path:
        return self.directory / JSON_NAME

    @property
    def slides(self) -> List[Slide]:
        if self._slides is None:
            self._slides = self._load()
        return self._slides

    def __len__(self) -> int:
        return len(self.slides)

    def _load(self) -> List[Slide]:
        if self.sqlite_path.is_file():
            slides = self._from_sqlite()
        elif self.json_path.is_file():
            slides = self._from_json()
        else:
            raise FileNotFoundError(f'Neither {SQLITE_NAME} nor {JSON_NAME} found in {self.directory}.')
        return sorted(slides, key=lambda s: (s.sample_id, SCANNER_KEYS.index(s.scanner.key)))

    def _blank(self, slide_id: int, file_name: str, width: int, height: int) -> Slide:
        sample_id, scanner = parse_name(file_name)
        return Slide(
            slide_id=slide_id,
            file_name=file_name,
            sample_id=sample_id,
            scanner=scanner_for(scanner),
            width=width, height=height,
            directory=self.directory
        )

    def _from_sqlite(self) -> List[Slide]:
        connection = sqlite3.connect(f'file:{self.sqlite_path}?mode=ro', uri=True)
        try:
            slides = {
                uid: self._blank(uid, name, width, height)
                for uid, name, width, height
                in connection.execute('select uid, filename, width, height from Slides')
            }

            rings: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
            classes: Dict[Tuple[int, int], int] = {}
            query = (
                'select a.slide, a.uid, a.agreedClass, c.coordinateX, c.coordinateY '
                'from Annotations a '
                'join Annotations_coordinates c on c.annoId = a.uid '
                'where a.deleted = 0 '
                'order by a.slide, a.uid, c.orderIdx'
            )
            for slide_id, anno_id, class_id, x, y in connection.execute(query):
                rings[(slide_id, anno_id)].append((x, y))
                classes[(slide_id, anno_id)] = class_id
        finally:
            connection.close()

        for key, points in rings.items():
            self._tally(slides[key[0]], classes[key], polygon_area(points))
        return list(slides.values())

    def _from_json(self) -> List[Slide]:
        with open(self.json_path, encoding='utf-8') as handle:
            payload = json.load(handle)

        slides = {
            image['id']: self._blank(
                image['id'], image['file_name'],
                image['width'], image['height']
            )
            for image in payload['images']
        }
        for annotation in payload['annotations']:
            flat = annotation['segmentation']
            points = list(zip(flat[0::2], flat[1::2]))
            self._tally(
                slides[annotation['image_id']],
                annotation['category_id'],
                annotation.get('area') or polygon_area(points)
            )
        return list(slides.values())

    @staticmethod
    def _tally(slide: Slide, class_id: int, area: float):
        slide.counts[class_id] = slide.counts.get(class_id, 0) + 1
        slide.areas[class_id] = slide.areas.get(class_id, 0.0) + area

    def select(
            self, scanners: Optional[List[str]] = None,
            samples: Optional[List[str]] = None,
            downloaded_only: bool = False
    ) -> List[Slide]:
        slides = self.slides
        if scanners:
            keys = {scanner_for(key).key for key in scanners}
            slides = [slide for slide in slides if slide.scanner.key in keys]
        if samples:
            wanted = set(samples)
            slides = [slide for slide in slides if slide.sample_id in wanted]
        if downloaded_only:
            slides = [slide for slide in slides if slide.exists]
        return slides

    @property
    def samples(self) -> List[str]:
        return sorted({slide.sample_id for slide in self.slides})

    def by_sample(self) -> Dict[str, List[Slide]]:
        groups: Dict[str, List[Slide]] = defaultdict(list)
        for slide in self.slides:
            groups[slide.sample_id].append(slide)
        return dict(groups)

    def by_scanner(self) -> Dict[str, List[Slide]]:
        groups: Dict[str, List[Slide]] = defaultdict(list)
        for slide in self.slides:
            groups[slide.scanner.key].append(slide)
        return {key: groups[key] for key in SCANNER_KEYS if key in groups}

    def class_counts(self) -> Dict[int, int]:
        totals: Dict[int, int] = defaultdict(int)
        for slide in self.slides:
            for class_id, count in slide.counts.items():
                totals[class_id] += count
        return dict(sorted(totals.items()))

    def grid_gaps(self) -> List[Tuple[str, str]]:
        present = {(slide.sample_id, slide.scanner.key) for slide in self.slides}
        return [
            (sample, key) for sample in self.samples for key in SCANNER_KEYS
            if (sample, key) not in present
        ]
