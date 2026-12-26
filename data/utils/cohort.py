import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set, Tuple

METADATA_SUFFIX = 'metadata.json'
MANIFEST_SUFFIX = 'manifest.txt'
SHEET_SUFFIX = 'sample-sheet.tsv'
LABEL_FIELD = 'project_id'
EXCLUDED_SUFFIX = 'sample-sheet-excluded.tsv'

# TCGA barcode: TCGA-<TSS>-<participant>-<sample><vial>-<portion>-<slide>
BARCODE = re.compile(
    r'^TCGA-(?P<tss>\w{2})-(?P<participant>\w{4})'
    r'-(?P<sample>\d{2})(?P<vial>[A-Z])'
    r'-(?P<portion>\d{2})'
    r'-(?P<slide>[A-Z]{2}\d+)'
)


def read_tsv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with open(path, encoding='utf-8', newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        return list(reader.fieldnames or []), list(reader)


def write_tsv(path: Path, fields: Sequence[str], rows: Iterable[Dict[str, str]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def collapse_ids(value: str) -> str:
    parts = [part.strip() for part in value.split(',') if part.strip()]
    unique = list(dict.fromkeys(parts))
    return unique[0] if len(unique) == 1 else ', '.join(unique)


def project_label(project_id: str) -> str:
    for prefix in ('TCGA-', 'CPTAC-'):
        if project_id.startswith(prefix):
            return project_id[len(prefix):]
    return project_id


def class_key(row: Dict[str, str], label_by: str = LABEL_FIELD) -> str:
    value = row.get(label_by, '')
    return project_label(value) if label_by == LABEL_FIELD else value


def human_bytes(num: float) -> str:
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if abs(num) < 1024 or unit == 'TB':
            return f'{num:,.1f} {unit}'
        num /= 1024


class CohortFiles:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.metadata = self._find(METADATA_SUFFIX)
        self.manifest = self._find(MANIFEST_SUFFIX)
        self.sample_sheet = self._find(SHEET_SUFFIX, exclude=EXCLUDED_SUFFIX)
        self.prefix = self.metadata.name[: -len(METADATA_SUFFIX)]

    def _find(self, suffix: str, exclude: str = None) -> Path:
        matches = [
            p for p in sorted(self.directory.glob('*'))
            if p.is_file() and p.name.lower().endswith(suffix) and not (exclude and p.name.lower().endswith(exclude))
        ]
        if not matches:
            raise FileNotFoundError(f"No '*{suffix}' file in {self.directory}")
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous '*{suffix}' in {self.directory}: "
                f"{', '.join(p.name for p in matches)}")
        return matches[0]

    def excluded_sheet(self) -> Path:
        return self.sample_sheet.with_name(
            f'{self.sample_sheet.stem}-EXCLUDED{self.sample_sheet.suffix}')


class Cohort:
    has_institutions = True
    has_samples = True

    def __init__(self, directory: Path):
        self.files = CohortFiles(directory)
        self.directory = self.files.directory

        self.sheet_fields, self.sheet = read_tsv(self.files.sample_sheet)
        self.manifest_fields, self.manifest = read_tsv(self.files.manifest)
        with open(self.files.metadata, encoding='utf-8') as handle:
            self.metadata: List[dict] = json.load(handle)

        self.size_by_id = {row['id']: int(row['size']) for row in self.manifest}
        self.state_by_id = {row['id']: row['state'] for row in self.manifest}
        self.slides = [self._parse(row) for row in self.sheet]

    def _parse(self, row: Dict[str, str]) -> dict:
        match = BARCODE.match(row['File Name'])
        if not match:
            raise ValueError(f"Unparsable TCGA barcode: {row['File Name']}")
        return {
            **row,
            'Case ID': collapse_ids(row['Case ID']),
            'Sample ID': collapse_ids(row['Sample ID']),
            'size': self.size_by_id.get(row['File ID'], 0),
            'tss': match['tss'],
            'participant': match['participant'],
            'sample_code': match['sample'],
            'vial': match['vial'],
            'slide_code': match['slide'],
            'slide_type': match['slide'][:2],
        }

    def __len__(self) -> int:
        return len(self.slides)

    def slide_path(self, slide: Dict[str, str]) -> Path:
        return self.directory / slide['File ID'] / slide['File Name']

    def slide_key(self, slide: Dict[str, str]) -> str:
        return Path(slide['File Name']).stem

    def slide_record(self, slide: Dict[str, str]) -> Dict[str, str]:
        return {'file_id': slide['File ID'],
                'file_name': slide['File Name'],
                'project_id': slide['Project ID']}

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
        sites: Dict[str, List[dict]] = defaultdict(list)
        for slide in self.slides:
            sites[slide['tss']].append(slide)
        return dict(sites)

    def case_project(self) -> Dict[str, str]:
        return {s['Case ID']: s['Project ID'] for s in self.slides}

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
