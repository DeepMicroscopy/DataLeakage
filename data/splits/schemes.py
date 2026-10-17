import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data.utils.cohort import read_tsv
from data.utils.loader import AnyCohort

TILE = 'tile'
SLIDE = 'slide'
PATIENT = 'patient'
INSTITUTION = 'institution'

LEAK_AXES = (SLIDE, PATIENT, INSTITUTION)

SLIDE_FIELDS = (
    'file_id', 'slide_key', 'file_name',
    'case_id', 'sample_id', 'project_id',
    'tissue', 'tss', 'institution', 'label'
)

HEADER_LABELS = ('tissue', 'specimen')

GROUP_FIELD = {SLIDE: 'file_id', PATIENT: 'case_id', INSTITUTION: 'institution'}

DEFAULT_LOOKUP = 'TCGA/tissue_source_site.tsv'

LABEL = 'label'


@dataclass(frozen=True)
class Scheme:
    unit: str
    crosses: Tuple[str, ...]
    summary: str

    @property
    def is_tile_level(self) -> bool:
        return self.unit == TILE

    def unexpected(self, shared: Dict[str, int]) -> List[str]:
        return [axis for axis in LEAK_AXES
                if axis not in self.crosses and shared.get(axis, 0)]


LADDER = (
    Scheme(TILE, (TILE, SLIDE, PATIENT, INSTITUTION), 'one slide is shattered into pseudo-bags, one per partition'),
    Scheme(SLIDE, (PATIENT, INSTITUTION), "a patient's other slides land on the far side of the boundary"),
    Scheme(PATIENT, (INSTITUTION,), 'partitions are patient-disjoint but still share institutions'),
    Scheme(INSTITUTION, (), 'partitions share nothing; evaluation sees unseen institutions'),
)

SCHEMES: Dict[str, Scheme] = {scheme.unit: scheme for scheme in LADDER}


class Institutions:
    def __init__(self, names: Optional[Dict[str, str]] = None):
        self._names = dict(names or {})

    @classmethod
    def load(cls, path: Optional[Path]) -> 'Institutions':
        if path is None or not Path(path).is_file():
            return cls()
        _, rows = read_tsv(Path(path))
        return cls({row['tss_code']: row['institution'] for row in rows})

    def __bool__(self) -> bool:
        return bool(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def name_for(self, tss: str) -> str:
        return self._names.get(tss, f'TSS-{tss}')


class Labels:
    def __init__(self, classes: Optional[Dict[str, str]] = None):
        self._classes = dict(classes or {})

    @classmethod
    def load(cls, path: Path) -> 'Labels':
        with open(path, encoding='utf-8-sig', newline='') as handle:
            return cls({row['case_id'].strip(): row[LABEL].strip() for row in csv.DictReader(handle)})

    def __bool__(self) -> bool:
        return bool(self._classes)

    def __len__(self) -> int:
        return len(self._classes)

    def label_for(self, case_id: str) -> str:
        return self._classes.get(str(case_id).strip(), '')


def slide_records(cohort: AnyCohort, institutions: Institutions, labels: Optional[Labels] = None) -> List[dict]:
    records = []
    for slide in cohort.slides:
        record = cohort.slide_record(slide)
        records.append({
            **record,
            'slide_key': cohort.slide_key(slide),
            'case_id': slide['Case ID'],
            'sample_id': slide['Sample ID'] if cohort.has_samples else '',
            'tissue': record.get('tissue', ''),
            'tss': slide['tss'] if cohort.has_institutions else '',
            'institution': (institutions.name_for(slide['tss']) if cohort.has_institutions else ''),
            LABEL: labels.label_for(slide['Case ID']) if labels else '',
        })
    return records
