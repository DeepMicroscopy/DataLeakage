import csv
import re
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional

from preprocessing.readers import open_slide
from preprocessing.scc.cohort import CLASS_INDEX, CLASS_NAMES, IGNORE, SCANNERS_BY_KEY, Slide, TUMOUR, ZENODO_DOWNSAMPLE
from utils.config import config
from utils.logger import logger

CATCH = 'CATCH'
MANIFEST_CSV = 'CATCH.csv'
SQLITE_NAME = 'CATCH.sqlite'
EVAL_SERIES_TXT = 'eval_series.txt'
OVERLAP_CSV = 'scc_training_overlap.csv'
SCC_PREFIX = 'SCC_'

CATCH_CLASS_INDEX: Dict[int, int] = {raw: CLASS_INDEX.get(raw, IGNORE) for raw in CLASS_NAMES}
TISSUE_INDICES = tuple(index for raw, index in CLASS_INDEX.items() if raw != TUMOUR)

UID = re.compile(r'\d+(?:\.\d+){4,}')
MPP_KEYS = ('dicom.mpp-x', 'tiffslide.mpp-x', 'openslide.mpp-x')
SLIDE_SUFFIXES = ('.tif', '.tiff', '.svs')


@dataclass
class CatchSlide(Slide):
    name: str = ''
    tumour_type: str = ''
    source: Optional[Path] = None
    series_uid: str = ''

    @property
    def key(self) -> str:
        return self.name

    @property
    def path(self) -> Path:
        return self.source


def catch_mpp(target_mpp: float) -> float:
    return target_mpp * ZENODO_DOWNSAMPLE


def catch_scale(slide: CatchSlide, target_mpp: float) -> float:
    return slide.scanner.mpp / catch_mpp(target_mpp)


def catch_tag(target_mpp: float) -> str:
    return f'{CATCH}_{catch_mpp(target_mpp):g}um'


def tumour_type(patient: str) -> str:
    return patient.rsplit('_', 1)[0]


def slide_mpp(path: Path) -> float:
    with open_slide(path) as handle:
        for key in MPP_KEYS:
            value = handle.properties.get(key)
            if value:
                return float(value)
    raise ValueError(f'{path} carries no pixel spacing')


def slide_dimensions(path: Path):
    with open_slide(path) as handle:
        return tuple(int(value) for value in handle.dimensions)


class CatchCohort:
    def __init__(self, slides_dir: Optional[Path] = None, meta_dir: Optional[Path] = None):
        self.name = CATCH
        self.directory = Path(slides_dir) if slides_dir else config.dataset_root / CATCH
        self.meta_dir = Path(meta_dir) if meta_dir else config.dataset_root / CATCH
        self.manifest_path = self.meta_dir.parent / MANIFEST_CSV
        self.excluded: Dict[str, int] = {}
        self._slides: Optional[List[CatchSlide]] = None

    @property
    def sqlite_path(self) -> Path:
        return self.meta_dir / SQLITE_NAME

    @property
    def slides(self) -> List[CatchSlide]:
        if self._slides is None:
            self._slides = self._load()
        return self._slides

    def _require(self, path: Path) -> Path:
        if not path.is_file():
            raise FileNotFoundError(f'{path} not found; copy it from data/{CATCH} of the repository')
        return path

    def _eval_series(self) -> set:
        return set(self._require(self.meta_dir / EVAL_SERIES_TXT).read_text(encoding='utf-8').split())

    def _overlap_patients(self) -> set:
        with open(self._require(self.meta_dir / OVERLAP_CSV), encoding='utf-8', newline='') as handle:
            return {row['catch_patient'] for row in csv.DictReader(handle)}

    def _series_by_patient(self, wanted: set) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        with open(self._require(self.manifest_path), encoding='utf-8', newline='') as handle:
            for row in csv.DictReader(handle):
                if row['SeriesInstanceUID'] in wanted:
                    grouped.setdefault(row['PatientID'], []).append(row['SeriesInstanceUID'])
        return grouped

    def _locate(self) -> Dict[str, Path]:
        found: Dict[str, Path] = {}
        candidates = [path for path in self.directory.rglob('SM_*') if path.is_dir()]
        candidates += [path for suffix in SLIDE_SUFFIXES for path in self.directory.rglob(f'*{suffix}')]
        for path in candidates:
            match = UID.search(path.name)
            if match:
                found.setdefault(match.group(0), path)
        return found

    def _annotated(self) -> Dict[str, List[dict]]:
        connection = sqlite3.connect(f'file:{self._require(self.sqlite_path)}?mode=ro', uri=True)
        try:
            rows = connection.execute('select uid, filename, width, height from Slides').fetchall()
        finally:
            connection.close()
        grouped: Dict[str, List[dict]] = {}
        for uid, filename, width, height in rows:
            stem = Path(filename).stem
            grouped.setdefault(stem.rsplit('_', 1)[0], []).append(
                {'slide_id': uid, 'name': stem, 'width': width, 'height': height})
        return grouped

    def _load(self) -> List[CatchSlide]:
        wanted = self._eval_series()
        overlap = self._overlap_patients()
        series = self._series_by_patient(wanted)
        annotated = self._annotated()
        paths = self._locate()

        leaked = sorted(set(series) & overlap)
        if leaked or any(patient.startswith(SCC_PREFIX) for patient in series):
            raise ValueError(f'CanineSCC training patients in the CATCH evaluation set: {leaked[:5]}')

        self.excluded = {
            'scc_slides': sum(len(rows) for patient, rows in annotated.items() if patient.startswith(SCC_PREFIX)),
            'series_not_downloaded': sum(uid not in paths for uids in series.values() for uid in uids),
        }
        slides: List[CatchSlide] = []
        for patient, uids in sorted(series.items()):
            records = {record['name']: record for record in annotated.get(patient, [])}
            uids = [uid for uid in uids if uid in paths]
            if not uids:
                continue
            for name, uid in self._pair(patient, list(records.values()), uids, paths).items():
                slides.append(self._slide(patient, records[name], uid, paths[uid]))
        if not slides:
            raise FileNotFoundError(f'No CATCH evaluation series found under {self.directory}')
        return slides

    @staticmethod
    def _pair(patient: str, records: List[dict], uids: List[str], paths: Dict[str, Path]) -> Dict[str, str]:
        if len(records) == 1 and len(uids) == 1:
            return {records[0]['name']: uids[0]}

        by_size = {(record['width'], record['height']): record['name'] for record in records}
        paired: Dict[str, str] = {}
        for uid in uids:
            size = slide_dimensions(paths[uid])
            if size not in by_size:
                raise ValueError(f'{patient}: series {uid} is {size[0]}x{size[1]}, which matches none of the '
                                 f'annotated slides {sorted(by_size.items())}')
            paired[by_size[size]] = uid
        return paired

    def _slide(self, patient: str, record: dict, uid: str, path: Path) -> CatchSlide:
        mpp = slide_mpp(path)
        scanner = replace(SCANNERS_BY_KEY['cs2'], mpp=mpp)
        width, height = slide_dimensions(path)
        if (width, height) != (record['width'], record['height']):
            logger.warning(
                f"{record['name']}: file {width}x{height} != annotation {record['width']}x{record['height']}")
        return CatchSlide(
            slide_id=record['slide_id'], file_name=path.name, sample_id=patient, scanner=scanner,
            width=width, height=height, directory=path.parent,
            name=record['name'], tumour_type=tumour_type(patient), source=path, series_uid=uid,
        )

    def write_manifest(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle, lineterminator='\n')
            writer.writerow(['slide', 'patient', 'tumour_type', 'series_uid', 'mpp', 'width', 'height', 'path'])
            for slide in self.slides:
                writer.writerow([slide.key, slide.sample_id, slide.tumour_type, slide.series_uid,
                                 round(slide.scanner.mpp, 4), slide.width, slide.height, slide.path])
        return path
