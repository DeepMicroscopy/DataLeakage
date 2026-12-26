import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from preprocessing.midog.cohort import HARD_NEGATIVE, MITOTIC_FIGURE, Case, Scanner
from preprocessing.midog.tiling import INDEX_CSV, Patch, TileSpec, tile_case, write_index
from utils.config import config
from utils.logger import logger
from utils.study import isolated

MIDOGPP = 'MIDOGpp'
MIDOGPP_JSON = 'MIDOGpp.json'
DOMAINS_CSV = 'datasets_xvalidation.csv'
OVERLAP_TUMOR = 'human breast cancer'
EXTERNAL_PROTOCOL_TXT = 'external_protocol.txt'

CORNERS = 'x1, y1, x2, y2'
WIDTH_HEIGHT = 'x, y, width, height'


def domain_key(tumor: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', tumor.strip().lower()).strip('_')


def read_domains(path: Path) -> Dict[int, dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f'{path} not found. Copy {DOMAINS_CSV} from the MIDOGpp repository next to the images.')
    with open(path, encoding='utf-8-sig', newline='') as handle:
        return {int(row['Slide']): row for row in csv.DictReader(handle, delimiter=';')}


def category_map(categories: Sequence[dict]) -> Dict[int, int]:
    mapping = {}
    for category in categories:
        name = category['name'].strip().lower()
        negative = name.startswith(('non', 'not', 'hard')) or 'negative' in name or 'imposter' in name
        mapping[category['id']] = MITOTIC_FIGURE if 'mitotic' in name and not negative else HARD_NEGATIVE
    if categories and MITOTIC_FIGURE not in mapping.values():
        raise ValueError(f'No mitotic-figure category among {[category["name"] for category in categories]}')
    return mapping


def corner_boxes(raw: np.ndarray) -> Tuple[np.ndarray, str]:
    if len(raw) == 0 or ((raw[:, 2] > raw[:, 0]).all() and (raw[:, 3] > raw[:, 1]).all()):
        return raw, CORNERS
    converted = raw.copy()
    converted[:, 2:] += raw[:, :2]
    return converted, WIDTH_HEIGHT


class MidogppCohort:
    def __init__(self, cohort: str = MIDOGPP, root: Optional[Path] = None):
        self.name = cohort
        self.directory = Path(root) if root else config.dataset_root / cohort
        self.box_format = ''
        self.categories: Dict[str, int] = {}
        self.excluded = 0
        self.unlisted = 0
        self._cases: Optional[List[Case]] = None

    @property
    def cases(self) -> List[Case]:
        if self._cases is None:
            self._cases = self._load()
        return self._cases

    def _load(self) -> List[Case]:
        path = self.directory / MIDOGPP_JSON
        if not path.is_file():
            raise FileNotFoundError(f'{path} not found. Download MIDOG++ into {self.directory} first.')
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)

        domains = read_domains(self.directory / DOMAINS_CSV)
        categories = payload.get('categories', [])
        mapping = category_map(categories)
        self.categories = {category['name']: mapping[category['id']] for category in categories}

        annotations = payload['annotations']
        raw = np.array([a['bbox'] for a in annotations], dtype=np.float64).reshape(-1, 4)
        boxes, self.box_format = corner_boxes(np.rint(raw).astype(np.int32))
        labels = np.array([mapping.get(a['category_id'], a['category_id']) for a in annotations], dtype=np.int64)
        owners = np.array([a['image_id'] for a in annotations], dtype=np.int64)

        scanners: Dict[str, Scanner] = {}
        cases = []
        for image in payload['images']:
            case_id = int(Path(image['file_name']).stem)
            if case_id not in domains:
                self.unlisted += 1
                continue

            tumor = domains[case_id]['Tumor'].strip()
            if tumor.lower() == OVERLAP_TUMOR:
                self.excluded += 1
                continue

            key = domain_key(tumor)
            scanner = scanners.setdefault(key, Scanner(key, tumor, 0, 0, float('nan')))
            own = owners == image['id']
            cases.append(Case(
                case_id=case_id,
                file_name=image['file_name'],
                path=self.directory / f'{case_id:03d}.tiff',
                width=image['width'],
                height=image['height'],
                scanner=scanner,
                boxes=boxes[own],
                labels=labels[own],
            ))

        wanted = {slide for slide, row in domains.items() if row['Tumor'].strip().lower() != OVERLAP_TUMOR}
        absent = sorted(wanted - {case.case_id for case in cases})
        if absent:
            raise KeyError(
                f'{len(absent)} slide(s) of {DOMAINS_CSV} have no image entry in {MIDOGPP_JSON}, first few: {absent[:5]}'
            )
        return sorted(cases, key=lambda case: case.case_id)


def external_patches_dir(cohort: str = MIDOGPP) -> Path:
    if not config.study:
        raise RuntimeError('The external patch index is only written inside a study namespace')
    return isolated(config.study_cache_dir / 'patches' / cohort)


def protocol_lines(source: MidogppCohort, patches: Sequence[Patch], spec: TileSpec) -> List[str]:
    header = f'{"tumour type":<36} {"cases":>6} {"patches":>9} {"mitosis":>8} {"hardneg":>8}'
    lines = [
        'External cohort protocol',
        '=' * len(header),
        f'Cohort: {source.name} ({source.directory})',
        f'Excluded: {source.excluded} case(s) of "{OVERLAP_TUMOR}" (the MIDOG 2021 cases)',
        f'Skipped: {source.unlisted} image entr{"y" if source.unlisted == 1 else "ies"} of {MIDOGPP_JSON} not listed in {DOMAINS_CSV}',
        f'Box format read: {source.box_format}',
        f'Categories: '
        + ', '.join(f'{name} -> {"mitotic figure" if label == MITOTIC_FIGURE else "hard negative"}'
                    for name, label in source.categories.items()),
        f'Patch: {spec.patch_size} px, stride {spec.stride}',
        '',
        header,
    ]

    by_domain: Dict[str, List[Patch]] = {}
    for patch in patches:
        by_domain.setdefault(patch.scanner, []).append(patch)
    for key, group in sorted(by_domain.items()):
        lines.append(
            f'{key:<36} {len({patch.case_id for patch in group}):>6} {len(group):>9,} '
            f'{sum(patch.n_mitosis for patch in group):>8} {sum(patch.n_hardneg for patch in group):>8}')

    lines += [
        '',
        f'Cases: {len(source.cases)}',
        f'Patches: {len(patches):,}',
        f'Mitoses kept: {sum(patch.n_mitosis for patch in patches)} of {sum(case.n_mitoses for case in source.cases)}',
    ]
    return lines


def build_external_index(cohort: str = MIDOGPP, spec: Optional[TileSpec] = None) -> Path:
    out_dir = external_patches_dir(cohort)
    if (out_dir / INDEX_CSV).is_file():
        logger.info(f'External patch index reused: {out_dir / INDEX_CSV}')
        return out_dir

    source = MidogppCohort(cohort)
    spec = spec or TileSpec.from_config()
    missing = [case.case_id for case in source.cases if not case.exists]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} of {len(source.cases)} {cohort} ROI file(s) are not in {source.directory}, '
            f'first few: {missing[:5]}'
        )

    patches = [patch for case in source.cases for patch in tile_case(case, spec)]
    write_index(patches, out_dir)
    (out_dir / EXTERNAL_PROTOCOL_TXT).write_text(
        '\n'.join(protocol_lines(source, patches, spec)) + '\n',
        encoding='utf-8'
    )
    return out_dir
