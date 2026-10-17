import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import h5py
import numpy as np
from tqdm import tqdm

from data.utils.cohort import project_label, write_csv
from data.utils.cptac_clinical import read_excluded_cases
from data.utils.cptac_cohort import SLIDE_MODALITY
from data.utils.loader import load_cohort
from preprocessing.readers import slide_exists
from preprocessing.tiling import COORDS, TileSpec, process_slide
from utils.config import config
from utils.logger import logger

REPORT_CSV = 'tiling_report.csv'
REPORT_FIELDS = ('file_id', 'file_name', 'project_id', 'status', 'mpp',
                 'patch_size_level0', 'n_patches', 'tissue_frac', 'seconds')

SKIPPED_CSV = 'skipped_slides.csv'
PROTOCOL_TXT = 'tiling_protocol.txt'
SKIPPED_FIELDS = ('file_id', 'file_name', 'project_id', 'status', 'reason', 'mpp', 'tissue_frac')
SKIP_REASONS = {
    'missing_file': 'slide not downloaded to the cohort directory',
    'no_mpp': 'header has neither MPP nor objective power, physical scale unknown',
    'no_tissue': 'no patch cleared the tissue threshold',
    'failed': 'reader or segmentation raised, see the run log',
}

SUSPICIOUS_PATCH_COUNT = 100

CACHED_ATTRS = (('mpp', 'slide_mpp'),
                ('patch_size_level0', 'patch_size_level0'),
                ('tissue_frac', 'tissue_frac'))


def _attr_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode('utf-8', 'replace')
    if isinstance(value, np.generic):
        value = value.item()
    return round(value, 4) if isinstance(value, float) else value


def cached_stats(h5: Path) -> Dict[str, Any]:
    try:
        with h5py.File(h5, 'r') as handle:
            coords = handle[COORDS]
            stats: Dict[str, Any] = {'n_patches': int(coords.shape[0])}
            stats.update({
                field: _attr_value(coords.attrs[key])
                for field, key in CACHED_ATTRS if key in coords.attrs
            })
            return stats
    except (OSError, KeyError) as error:
        # A truncated coords file should cost one blank row, not the run.
        logger.warning(f'{h5.name}: cannot read cached stats ({error})')
        return {}


class TilingRunner:

    def __init__(
            self,
            cohort: str,
            limit: Optional[int] = None,
            slide_filters: Optional[List[str]] = None,
            force: bool = False,
            qc_overlays: Optional[bool] = None,
            out_root: Optional[Path] = None,
            specimen: Optional[str] = None,
            tissue: Optional[str] = None,
            exclude_cases: Optional[Path] = None,
    ):
        self.cohort_name = cohort
        self.specimen = specimen or config.get('preprocessing.tiling.specimen', None)
        self.tissue = tissue or config.get('preprocessing.tiling.tissue', None)
        self.dropped_cases = read_excluded_cases(exclude_cases)
        self.cohort = load_cohort(
            config.dataset_root / cohort,
            read_headers=True,
            specimen=self.specimen, tissue=self.tissue,
            modalities=(SLIDE_MODALITY,),
            exclude_cases=self.dropped_cases
        )
        self.spec = TileSpec.from_config()
        self.limit = limit
        self.slide_filters = [f.lower() for f in (slide_filters or [])]
        self.force = force
        self.qc_overlays = (config.get('preprocessing.tiling.qc_overlays', True)
                            if qc_overlays is None else qc_overlays)
        self.out_dir = Path(out_root) if out_root else config.cache_dir / 'patches' / cohort

    def _selected(self) -> List[dict]:
        slides = self.cohort.slides
        if self.slide_filters:
            slides = [s for s in slides if self._matches(s)]
        return slides[:self.limit] if self.limit else slides

    def _matches(self, slide: dict) -> bool:
        record = self.cohort.slide_record(slide)
        haystack = f"{record['file_name']} {record['file_id']}".lower()
        return any(f in haystack for f in self.slide_filters)

    def _paths(self, slide: dict):
        source = self.cohort.slide_path(slide)
        key = self.cohort.slide_key(slide)
        h5 = self.out_dir / f'{key}.h5'
        qc = self.out_dir / 'qc' / f'{key}.png' if self.qc_overlays else None
        return source, h5, qc

    def run(self) -> List[dict]:
        slides = self._selected()
        logger.header(f'Tiling {len(slides)} slide(s) from {self.cohort_name}')
        logger.result('Patch size', f'{self.spec.patch_size} px @ {self.spec.target_mpp} um/px')
        self._log_filters()
        logger.result('Output', self.out_dir)

        rows = []
        for slide in tqdm(slides, unit='slide'):
            rows.append(self._run_one(slide))
            self._write_report(rows)

        self._report(rows)
        return rows

    def _log_filters(self):
        dropped = getattr(self.cohort, 'dropped_modality', 0)
        if dropped:
            logger.result('Non-slide series', f'{dropped} dropped (not {SLIDE_MODALITY})')
        if self.dropped_cases:
            logger.result('Clinical exclusions', f'{len(self.dropped_cases)} case(s)')
        excluded = len(getattr(self.cohort, 'excluded', ()))
        for label, value in (('Tissue', self.tissue), ('Specimen', self.specimen)):
            if value:
                logger.result(label, value)
        if excluded:
            logger.result('Slides excluded', excluded)

    def _run_one(self, slide: dict) -> dict:
        source, h5, qc = self._paths(slide)
        record = self.cohort.slide_record(slide)
        row = {**record, 'mpp': '', 'patch_size_level0': '',
               'n_patches': 0, 'tissue_frac': '', 'seconds': ''}

        if not slide_exists(source):
            return {**row, 'status': 'missing_file'}
        if h5.exists() and not self.force:
            return {**row, 'status': 'cached', **cached_stats(h5)}

        start = time.time()
        try:
            stats = process_slide(
                source, h5, self.spec,
                extra_attrs=record,
                qc_path=qc,
            )
        except Exception as exc:
            logger.error(f"{record['file_name']}: {exc}")
            return {**row, 'status': 'failed'}

        return {**row, **stats, 'seconds': round(time.time() - start, 1)}

    def _write_report(self, rows: List[dict]) -> Path:
        report = self.out_dir / REPORT_CSV
        write_csv(report, REPORT_FIELDS,
                  [[row.get(field, '') for field in REPORT_FIELDS] for row in rows])
        return report

    def _report(self, rows: List[dict]):
        report = self._write_report(rows)

        by_status = {}
        for row in rows:
            by_status.setdefault(row['status'], []).append(row)

        logger.subsection('Tiling summary')
        for status, group in sorted(by_status.items()):
            logger.result(status, len(group))

        tiled = by_status.get('ok', [])
        if tiled:
            counts = sorted(row['n_patches'] for row in tiled)
            logger.result('patches min/median/max',
                          f'{counts[0]} / {counts[len(counts) // 2]} / {counts[-1]}')

        for row in tiled:
            if row['n_patches'] < SUSPICIOUS_PATCH_COUNT:
                logger.warning(
                    f"{row['file_name']}: only {row['n_patches']} patches -- check QC overlay")

        skipped = [row for status in SKIP_REASONS for row in by_status.get(status, [])]
        for row in skipped:
            logger.warning(f"{row['file_name']}: {row['status']}")

        logger.result('Report', report)
        logger.result('Skipped', self._write_skipped(skipped))
        logger.result('Protocol', self._write_protocol(rows, by_status, skipped))

    def _write_protocol(self, rows: List[dict], by_status: dict, skipped: List[dict]) -> Path:
        """Human-readable counts: what the run saw, what it kept, what it
        dropped and why -- the numbers a methods section has to state."""
        total = len(rows) or 1
        lines = [
            'Tiling protocol',
            '=' * 60,
            f'Cohort           : {self.cohort_name}',
            f'Patch            : {self.spec.patch_size} px @ {self.spec.target_mpp} um/px'
            f' (tissue threshold {self.spec.tissue_threshold})',
            f'Output           : {self.out_dir}',
            '',
            f'Slides processed : {len(rows)}',
        ]
        for status, group in sorted(by_status.items()):
            lines.append(f'  {status:<14} {len(group):>5}  ({len(group) / total:6.1%})')

        tiled = by_status.get('ok', [])
        if tiled:
            counts = sorted(row['n_patches'] for row in tiled)
            lines += [
                '',
                f'Patches          : {sum(counts):,} total',
                f'  per slide      : min {counts[0]:,} / median '
                f'{counts[len(counts) // 2]:,} / max {counts[-1]:,}',
            ]

        lines += ['', f'Skipped          : {len(skipped)} of {len(rows)}'
                      f'  ({len(skipped) / total:.1%})']
        for status in SKIP_REASONS:
            group = by_status.get(status, [])
            if not group:
                continue
            lines.append(f'  {status:<14} {len(group):>5}  -- {SKIP_REASONS[status]}')
            by_project = {}
            for row in group:
                by_project[project_label(row['project_id'])] = \
                    by_project.get(project_label(row['project_id']), 0) + 1
            lines.append('  ' + ' ' * 14 + '         by class: '
                         + ', '.join(f'{k} {v}' for k, v in sorted(by_project.items())))
        if skipped:
            lines.append(f'  slide list     -> {SKIPPED_CSV}')

        path = self.out_dir / PROTOCOL_TXT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return path

    def _write_skipped(self, skipped: List[dict]) -> Path:
        path = self.out_dir / SKIPPED_CSV
        write_csv(
            path,
            SKIPPED_FIELDS,
            [
                [
                    SKIP_REASONS[row['status']] if field == 'reason' else row.get(field, '')
                    for field in SKIPPED_FIELDS
                ]
                for row in sorted(skipped, key=lambda r: (r['status'], r['file_name']))
            ]
        )
        return path
