import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

DICOM_SUFFIX = '.dcm'

# IDC writes <collection_id>/<PatientID>/<StudyInstanceUID>/<Modality>_<SeriesInstanceUID>
CASE_ID = re.compile(r'^C3[LN]-\d{5}$')

CONSTANT_FIELDS = (
    ('collection_id', 'Collection'),
    ('modality', 'Modality'),
)

SPECIMEN_TYPES = ('ffpe', 'frozen', 'ambiguous', 'unknown')

HEADER_FIELDS = (
    'slide_id', 'specimen', 'tissue', 'modifier',
    'series_description', 'stains', 'width', 'height', 'mpp',
    'levels', 'manufacturer', 'model'
)

SLIDE_MODALITY = 'SM'

TISSUE_TYPES = ('tumour', 'normal', 'unknown')

PLACEHOLDER_IDS = ('', 'unknown', 'none', 'na', 'n/a')


def _checked(value: Optional[str], allowed: Sequence[str], label: str) -> Optional[str]:
    if value and value not in allowed:
        raise ValueError(f"Unknown {label} '{value}', expected one of {', '.join(allowed)}")
    return value


class CptacCohort:
    has_institutions = False
    has_samples = False
    constant_fields = CONSTANT_FIELDS

    def __init__(
            self,
            directory: Path,
            read_headers: bool = False,
            specimen: Optional[str] = None,
            tissue: Optional[str] = None,
            modalities: Optional[Sequence[str]] = None,
            exclude_cases: Optional[Iterable[str]] = None,
    ):
        self.directory = Path(directory)
        self.modalities = tuple(modalities) if modalities else None
        self.specimen = _checked(specimen, SPECIMEN_TYPES, 'specimen type')
        self.tissue = _checked(tissue, TISSUE_TYPES, 'tissue type')
        self.exclude_cases = set(exclude_cases or ())
        self.read_headers = read_headers or bool(self.specimen or self.tissue)

        found = self._series_dirs()
        if not found:
            raise FileNotFoundError(
                f"No DICOM series found under {self.directory}. "
                f"Expected an IDC download tree of *{DICOM_SUFFIX} files.")

        kept = [d for d in found if self._modality_of(d)] if self.modalities else found
        self.dropped_modality = len(found) - len(kept)

        self.slides = [self._parse(d) for d in kept]
        self.excluded = []

        if self.exclude_cases:
            self.excluded += [s for s in self.slides if s['Case ID'] in self.exclude_cases]
            self.slides = [s for s in self.slides
                           if s['Case ID'] not in self.exclude_cases]

        for field, wanted in (('specimen', self.specimen), ('tissue', self.tissue)):
            if not wanted:
                continue
            self.excluded += [s for s in self.slides if s[field] != wanted]
            self.slides = [s for s in self.slides if s[field] == wanted]

    def _modality_of(self, series_dir: Path) -> bool:
        modality, _, _ = series_dir.name.partition('_')
        return modality in self.modalities

    def _series_dirs(self) -> List[Path]:
        return sorted({path.parent for path in self.directory.rglob(f'*{DICOM_SUFFIX}')})

    def _parse(self, series_dir: Path) -> dict:
        files = sorted(series_dir.glob(f'*{DICOM_SUFFIX}'))
        parts = series_dir.relative_to(self.directory).parts

        series = parts[-1] if parts else series_dir.name
        patient = parts[-3] if len(parts) >= 3 else ''
        collection = parts[-4] if len(parts) >= 4 else self.directory.name

        if not CASE_ID.match(patient):
            patient = self._patient_from_header(files[0]) or patient

        modality, _, series_uid = series.partition('_')
        slide = {
            'Project ID': f'CPTAC-{collection.replace("cptac_", "").upper()}',
            'Case ID': patient,
            'File Name': series_uid or series,
            'collection_id': collection,
            'modality': modality,
            'study_uid': parts[-2] if len(parts) >= 2 else '',
            'series_uid': series_uid or series,
            'n_files': len(files),
            'size': sum(f.stat().st_size for f in files),
            'path': str(series_dir),
        }
        return {**slide, **self._header_fields(series_dir)}

    def _header_fields(self, series_dir: Path) -> Dict[str, Any]:
        blank = {field: '' for field in HEADER_FIELDS}
        if not self.read_headers:
            return blank

        from preprocessing.readers.probe import summarise_series
        try:
            summary = summarise_series(series_dir)
        except Exception:
            return {**blank, 'specimen': 'unknown'}
        return {field: getattr(summary, field) for field in HEADER_FIELDS}

    def slide_path(self, slide: dict) -> Path:
        return Path(slide['path'])

    def slide_key(self, slide: dict) -> str:
        return slide['series_uid']

    def slide_record(self, slide: dict) -> Dict[str, str]:
        slide_id = str(slide.get('slide_id') or '')
        return {
            'file_id': slide['series_uid'],
            'file_name': (slide_id if slide_id.lower() not in PLACEHOLDER_IDS else slide['Case ID']),
            'project_id': slide['Project ID'],
            'tissue': str(slide.get('tissue') or '')
        }

    @staticmethod
    def _patient_from_header(path: Path) -> str:
        try:
            import pydicom
        except ImportError:
            return ''
        try:
            return str(pydicom.dcmread(path, stop_before_pixels=True).PatientID)
        except Exception:
            return ''

    def __len__(self) -> int:
        return len(self.slides)

    @property
    def projects(self) -> List[str]:
        return sorted({s['Project ID'] for s in self.slides})

    @property
    def total_bytes(self) -> int:
        return sum(s['size'] for s in self.slides)

    def by_case(self) -> Dict[str, List[dict]]:
        cases: Dict[str, List[dict]] = defaultdict(list)
        for slide in self.slides:
            cases[slide['Case ID']].append(slide)
        return dict(cases)

    def by_site(self) -> Dict[str, List[dict]]:
        return {}

    def case_projects(self) -> Dict[str, Set[str]]:
        out: Dict[str, Set[str]] = defaultdict(set)
        for slide in self.slides:
            out[slide['Case ID']].add(slide['Project ID'])
        return out

    def slides_of(self, project_id: str) -> List[dict]:
        return [s for s in self.slides if s['Project ID'] == project_id]

    def cases_of(self, project_id: str) -> Set[str]:
        return {s['Case ID'] for s in self.slides if s['Project ID'] == project_id}

    def value_counts(self, field: str) -> Counter:
        return Counter(s[field] for s in self.slides)

    def consistency_checks(self) -> List[tuple]:
        single_file = sum(1 for s in self.slides if s['n_files'] < 2)
        empty = sum(1 for s in self.slides if not s['size'])
        unnamed = sum(1 for s in self.slides if not CASE_ID.match(s['Case ID']))
        duplicate_series = len(self.slides) - len({s['series_uid'] for s in self.slides})
        multi_project = sum(1 for v in self.case_projects().values() if len(v) > 1)
        non_sm = sum(1 for s in self.slides if s['modality'] != 'SM')

        checks = [
            ('series with a single .dcm file', single_file, single_file == 0),
            ('series with zero bytes', empty, empty == 0),
            ('unrecognised case ids', unnamed, unnamed == 0),
            ('duplicate series uids', duplicate_series, duplicate_series == 0),
            ('cases in >1 collection', multi_project, multi_project == 0),
            ('non-slide-microscopy series', non_sm, non_sm == 0),
        ]

        if self.read_headers:
            no_mpp = sum(1 for s in self.slides if not s['mpp'])
            unknown = sum(1 for s in self.slides if s['tissue'] == 'unknown')
            checks += [
                ('series without pixel spacing', no_mpp, no_mpp == 0),
                ('series of unresolved tissue type', unknown, unknown == 0),
            ]

        return checks
