import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from data.utils.cohort import write_csv
from data.utils.loader import load_cohort
from utils.config import config
from utils.logger import logger
from utils.paths import PathManager

PDC_ENDPOINT = 'https://pdc.cancer.gov/graphql'

CLINICAL_CSV = 'clinical.csv'
EXCLUDED_CSV = 'clinical_excluded.csv'
CACHE_JSON = 'pdc_cases.json'

CLINICAL_FIELDS = (
    'cohort', 'project_id', 'case_id', 'verdict', 'reason',
    'disease_type', 'primary_diagnosis', 'morphology', 'family',
    'tumor_grade', 'ajcc_pathologic_stage', 'prior_malignancy',
    'prior_treatment', 'synchronous_malignancy',
    'gender', 'race', 'vital_status', 'n_slides'
)

EXCLUDED_FIELDS = ('cohort', 'project_id', 'case_id', 'reason', 'primary_diagnosis', 'morphology', 'n_slides')

SQUAMOUS = {'8070'}
ADENOCARCINOMA = {'8140'}

EXPECTED_FAMILY = {'CPTAC-LSCC': 'squamous', 'CPTAC-LUAD': 'adenocarcinoma'}

KEEP = 'keep'
DROP = 'drop'

BATCH = 20

CASE_QUERY = '''case(case_submitter_id: "%s" acceptDUA: true) {
    case_submitter_id disease_type
    demographics { gender race vital_status }
    diagnoses { primary_diagnosis morphology tumor_grade ajcc_pathologic_stage
                prior_malignancy prior_treatment synchronous_malignancy }
  }'''


def morphology_family(morphology: Optional[str]) -> str:
    code = str(morphology or '').split('/')[0].strip()
    if not code.isdigit():
        return 'unknown'
    if code in SQUAMOUS:
        return 'squamous'
    if code in ADENOCARCINOMA:
        return 'adenocarcinoma'
    return 'other'


class CptacClinical:
    def __init__(
            self,
            cohorts: List[str],
            out_dir: Optional[Path] = None,
            refresh: bool = False,
    ):
        self.cohorts = cohorts
        self.out_dir = Path(out_dir) if out_dir else None
        self.refresh = refresh
        self.rows: List[dict] = []

    def _cache_path(self) -> Path:
        return PathManager.cache_file('cptac', CACHE_JSON)

    def _load_cache(self) -> Dict[str, dict]:
        path = self._cache_path()
        if self.refresh or not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            logger.warning(f'Ignoring unreadable cache ({error})')
            return {}

    def _save_cache(self, cache: Dict[str, dict]):
        path = self._cache_path()
        path.write_text(json.dumps(cache, indent=1), encoding='utf-8')

    def fetch(self, case_ids: Sequence[str]) -> Dict[str, dict]:
        import requests

        cache = self._load_cache()
        missing = [c for c in case_ids if c not in cache]
        if not missing:
            logger.result('PDC', f'{len(case_ids)} case(s) from cache')
            return cache

        logger.result('PDC', f'fetching {len(missing)} case(s), {len(case_ids) - len(missing)} cached')

        for start in range(0, len(missing), BATCH):
            chunk = missing[start:start + BATCH]
            query = '{ %s }' % ' '.join(
                f'c{index}: {CASE_QUERY % case}' for index, case in enumerate(chunk))

            response = requests.post(PDC_ENDPOINT, json={'query': query}, timeout=90)
            response.raise_for_status()
            payload = response.json()
            if 'errors' in payload:
                raise RuntimeError(f'PDC rejected the query: {payload["errors"][0]}')

            data = payload.get('data') or {}
            for index, case in enumerate(chunk):
                records = data.get(f'c{index}') or []
                cache[case] = records[0] if records else {}

            logger.progress(f'  {min(start + BATCH, len(missing))}/{len(missing)}')
            time.sleep(0.2)

        self._save_cache(cache)
        return cache


    @staticmethod
    def _flatten(case_id: str, record: dict) -> dict:
        diagnosis = (record.get('diagnoses') or [{}])[0]
        demographic = (record.get('demographics') or [{}])[0]
        morphology = diagnosis.get('morphology')

        return {
            'case_id': case_id,
            'disease_type': record.get('disease_type') or '',
            'primary_diagnosis': diagnosis.get('primary_diagnosis') or '',
            'morphology': morphology or '',
            'family': morphology_family(morphology),
            'tumor_grade': diagnosis.get('tumor_grade') or '',
            'ajcc_pathologic_stage': diagnosis.get('ajcc_pathologic_stage') or '',
            'prior_malignancy': diagnosis.get('prior_malignancy') or '',
            'prior_treatment': diagnosis.get('prior_treatment') or '',
            'synchronous_malignancy': diagnosis.get('synchronous_malignancy') or '',
            'gender': demographic.get('gender') or '',
            'race': demographic.get('race') or '',
            'vital_status': demographic.get('vital_status') or '',
        }

    @staticmethod
    def _judge(project_id: str, flat: dict, has_record: bool) -> tuple:
        if not has_record:
            return DROP, 'no clinical record in PDC'

        if str(flat['prior_malignancy']).strip().lower() == 'yes':
            return DROP, 'prior malignancy'

        expected = EXPECTED_FAMILY.get(project_id)
        if expected is None:
            return KEEP, ''

        family = flat['family']
        if family == 'unknown':
            return DROP, 'no morphology code, diagnosis unverifiable'
        if family != expected:
            return DROP, (f'diagnosis is {family}, collection expects {expected}')
        return KEEP, ''


    def run(self) -> List[dict]:
        cohorts = {}
        case_ids = []
        for name in self.cohorts:
            cohort = load_cohort(config.dataset_root / name)
            cohorts[name] = cohort
            case_ids += sorted(cohort.by_case())
            logger.header(f'{len(cohort.by_case())} case(s) in {name}')

        cache = self.fetch(sorted(set(case_ids)))

        for name, cohort in cohorts.items():
            for case_id, slides in sorted(cohort.by_case().items()):
                record = cache.get(case_id) or {}
                flat = self._flatten(case_id, record)
                project_id = slides[0]['Project ID']
                verdict, reason = self._judge(project_id, flat, bool(record))
                self.rows.append({
                    'cohort': name,
                    'project_id': project_id,
                    'verdict': verdict,
                    'reason': reason,
                    'n_slides': len(slides),
                    **flat,
                })

        self._report()
        self._write()
        return self.rows

    def _report(self):
        total = len(self.rows)
        dropped = [row for row in self.rows if row['verdict'] == DROP]

        logger.subsection('Clinical join')
        logger.result('Cases', total)
        logger.result('Keeping', f'{total - len(dropped)} case(s), '
                                 f'{sum(r["n_slides"] for r in self.rows if r["verdict"] == KEEP)} slide(s)')
        logger.result('Excluding', f'{len(dropped)} case(s), '
                                   f'{sum(r["n_slides"] for r in dropped)} slide(s)')

        by_reason: Dict[str, List[dict]] = {}
        for row in dropped:
            by_reason.setdefault(row['reason'], []).append(row)
        for reason, group in sorted(by_reason.items()):
            logger.result(reason, f'{len(group)} case(s), '
                                  f'{sum(r["n_slides"] for r in group)} slide(s)')

        unpopulated = [
            field for field in ('prior_malignancy', 'prior_treatment', 'synchronous_malignancy')
            if not any(row[field] for row in self.rows)
        ]
        if unpopulated:
            logger.warning(
                f'PDC records no value for {", ".join(unpopulated)} on any case, so those rules matched nothing')

    def _write(self) -> Path:
        out_dir = self.out_dir or PathManager.resolve(config.output_dir / 'analysis' / 'CPTAC')
        ordered = sorted(self.rows, key=lambda r: (r['project_id'], r['case_id']))

        write_csv(
            out_dir / CLINICAL_CSV,
            CLINICAL_FIELDS,
            [
                [row.get(field, '') for field in CLINICAL_FIELDS]
                for row in ordered
            ]
        )

        excluded = out_dir / EXCLUDED_CSV
        write_csv(
            excluded,
            EXCLUDED_FIELDS,
            [
                [row.get(field, '') for field in EXCLUDED_FIELDS]
                for row in ordered if row['verdict'] == DROP
            ]
        )

        logger.result('Clinical', out_dir / CLINICAL_CSV)
        logger.result('Excluded', excluded)
        return excluded


def read_excluded_cases(path: Optional[Path | str]) -> Optional[set]:
    import csv

    if not path:
        return None

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f'No exclusion list at {path}. Run cptac-clinical first')
    with open(path, encoding='utf-8', newline='') as handle:
        return {row['case_id'] for row in csv.DictReader(handle) if row.get('case_id')}
