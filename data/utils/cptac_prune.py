import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from data.utils.cohort import human_bytes, write_csv
from data.utils.cptac_cohort import SLIDE_MODALITY, CptacCohort
from utils.config import config
from utils.logger import logger
from utils.paths import PathManager

MANIFEST_CSV = 'prune_manifest.csv'

MANIFEST_FIELDS = (
    'cohort', 'project_id', 'case_id', 'decision', 'reason',
    'modality', 'tissue', 'series_description', 'slide_id',
    'n_files', 'size', 'path'
)

REASONS = {
    'clinical': 'case rejected by the clinical join',
    'non-sm': f'series modality is not {SLIDE_MODALITY}',
    'normal': 'slide is normal tissue, not tumour',
    'unknown': 'header records no tissue type',
}

DROPPABLE = tuple(REASONS)

CASE_LEVEL = ('clinical',)

DEFAULT_EXCLUSIONS = ('analysis', 'cptac', 'clinical_excluded.csv')

KEEP = 'keep'
DROP = 'drop'


class CptacPruner:
    def __init__(
            self,
            cohorts: List[str],
            drop: Sequence[str],
            apply: bool = False,
            out_dir: Optional[Path] = None,
            exclude_cases: Optional[Path] = None,
    ):
        unknown = [name for name in drop if name not in REASONS]
        if unknown:
            raise ValueError(f"Unknown category {', '.join(unknown)}, expected any of {', '.join(DROPPABLE)}")
        if not drop:
            raise ValueError(f"Nothing to drop. Pass any of {', '.join(DROPPABLE)}")

        self.cohorts = cohorts
        self.drop = tuple(drop)
        self.apply = apply
        self.out_dir = Path(out_dir) if out_dir else None
        self.rows: List[dict] = []
        self.reads_headers = any(name in self.drop for name in ('normal', 'unknown'))
        self.excluded_cases = (self._read_exclusions(exclude_cases) if 'clinical' in self.drop else set())

    @staticmethod
    def _read_exclusions(path: Optional[Path]) -> set:
        from data.utils.cptac_clinical import read_excluded_cases

        path = Path(path) if path else PathManager.resolve(
            config.output_dir.joinpath(*DEFAULT_EXCLUSIONS))
        cases = read_excluded_cases(path)
        logger.result('Clinical exclusions', f'{len(cases)} case(s) from {path}')
        return cases

    def _decide(self, slide: dict) -> dict:
        if slide['Case ID'] in self.excluded_cases:
            return {'decision': DROP, 'reason': REASONS['clinical']}

        if slide['modality'] != SLIDE_MODALITY:
            drop = 'non-sm' in self.drop
            return {'decision': DROP if drop else KEEP, 'reason': REASONS['non-sm'] if drop else ''}

        if not self.reads_headers:
            return {'decision': KEEP, 'reason': ''}

        summary = self._summarise(Path(slide['path']))
        tissue = summary.tissue if summary else 'unknown'
        drop = tissue in self.drop
        return {
            'decision': DROP if drop else KEEP,
            'reason': REASONS[tissue] if drop else '',
            'tissue': tissue,
            'series_description': summary.series_description if summary else '',
            'slide_id': summary.slide_id if summary else '',
        }

    @staticmethod
    def _summarise(series_dir: Path):
        from preprocessing.readers.probe import summarise_series
        try:
            return summarise_series(series_dir)
        except Exception as error:
            logger.warning(f'{series_dir.name}: cannot read header ({error})')
            return None

    def _scan(self, name: str) -> List[dict]:
        cohort = CptacCohort(config.dataset_root / name)
        logger.header(f'Scanning {len(cohort)} series in {name}')

        rows = []
        for slide in cohort.slides:
            rows.append({
                'cohort': name,
                'project_id': slide['Project ID'],
                'case_id': slide['Case ID'],
                'decision': KEEP,
                'reason': '',
                'modality': slide['modality'],
                'tissue': '',
                'series_description': '',
                'slide_id': '',
                'n_files': slide['n_files'],
                'size': slide['size'],
                'path': slide['path'],
                'root': str(cohort.directory.resolve()),
                **self._decide(slide),
            })
        return rows

    @staticmethod
    def _check(row: dict) -> Path:
        path = Path(row['path']).resolve()
        root = Path(row['root'])

        if not path.is_relative_to(root):
            raise RuntimeError(f'Refusing to delete outside the cohort: {path}')
        if path == root:
            raise RuntimeError(f'Refusing to delete the cohort directory itself: {path}')
        if not path.is_dir():
            raise RuntimeError(f'Not a directory, refusing to delete: {path}')
        if not any(path.glob('*.dcm')):
            raise RuntimeError(f'No DICOM files in {path}, refusing to delete')
        return path

    @staticmethod
    def _prune_empty_parents(path: Path, root: Path):
        parent = path.parent
        while parent != root and parent.is_relative_to(root):
            if any(parent.iterdir()):
                return
            parent.rmdir()
            parent = parent.parent

    def run(self) -> List[dict]:
        for name in self.cohorts:
            self.rows += self._scan(name)

        doomed = [row for row in self.rows if row['decision'] == DROP]
        self._report(doomed)

        manifest = self._write()
        if not doomed:
            return self.rows

        if not self.apply:
            logger.warning('Dry run -- nothing deleted. Check the manifest, then '
                           'repeat the command with --apply')
            return self.rows

        targets = [(row, self._check(row)) for row in doomed]
        logger.subsection(f'Deleting {len(targets)} series')

        freed = 0
        for row, path in targets:
            root = Path(row['root'])
            shutil.rmtree(path)
            self._prune_empty_parents(path, root)
            freed += row['size']

        logger.success(f'Deleted {len(targets)} series, freed {human_bytes(freed)}')
        logger.result('Manifest', manifest)
        return self.rows

    def _report(self, doomed: List[dict]):
        total = len(self.rows)
        kept = total - len(doomed)

        logger.subsection('Prune plan')
        logger.result('Categories', ', '.join(self.drop))
        logger.result('Series scanned', total)
        logger.result('Keeping', f'{kept} ({human_bytes(sum(r["size"] for r in self.rows if r["decision"] == KEEP))})')
        logger.result('Deleting', f'{len(doomed)} ({human_bytes(sum(r["size"] for r in doomed))})')

        by_reason: Dict[str, List[dict]] = {}
        for row in doomed:
            by_reason.setdefault(row['reason'], []).append(row)
        for reason, group in sorted(by_reason.items()):
            logger.result(reason, f'{len(group)} ({human_bytes(sum(r["size"] for r in group))})')

        for cohort in self.cohorts:
            rows = [r for r in self.rows if r['cohort'] == cohort]
            keep = sum(1 for r in rows if r['decision'] == KEEP)
            logger.result(cohort, f'{keep} of {len(rows)} series kept')

        cases = {r['case_id'] for r in self.rows}
        surviving = {r['case_id'] for r in self.rows if r['decision'] == KEEP}
        emptied = cases - surviving
        if emptied:
            logger.warning(f'{len(emptied)} case(s) lose every slide and drop out '
                           f'of the cohort entirely, leaving {len(surviving)}')

    def _write(self) -> Path:
        out_dir = self.out_dir or PathManager.resolve(config.output_dir / 'analysis' / 'cptac')
        path = out_dir / MANIFEST_CSV
        write_csv(
            path,
            MANIFEST_FIELDS,
            [
                [row.get(field, '') for field in MANIFEST_FIELDS]
                for row in sorted(self.rows, key=lambda r: (r['decision'], r['cohort'], r['case_id']))
            ]
        )
        logger.result('Manifest', path)
        return path
