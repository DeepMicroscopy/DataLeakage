"""Per-slide audit of a DICOM cohort: modality, tissue type, stain, scanner.

An IDC collection download is not a slide cohort. CPTAC publishes the CT and MR
studies of the same patients under the same collection id, so the first column
that matters is `modality` -- only `SM` holds tileable pixels, and a CT series
would otherwise be counted as a slide with no tissue type and a scanner made by
Toshiba.

Among the slides that are real, CPTAC then ships normal adjacent tissue beside
the tumour. Labelling by collection alone would call every one of those normals
cancer, so the tumour / normal split has to be read off the header too. Both
sources for it are recorded:

* `PrimaryAnatomicStructureModifierSequence` inside the specimen description,
  a coded value ('Normal', SCT 17621005).
* `SeriesDescription`, free text the scanner operator typed ('HE normal').

Preservation comes from the same specimen module, but the Aperio-to-DICOM
converters CPTAC used wrote only staining steps into
`SpecimenPreparationSequence`, so expect it to come back 'unknown'. The count
is reported rather than assumed -- a cohort that did carry fixative codes
would show up here immediately.
"""

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from data.utils.cohort import human_bytes, write_csv
from data.utils.loader import load_cohort
from preprocessing.readers.probe import (
    classify_specimen,
    classify_tissue,
    modifier_meanings,
    stain_meanings,
)
from utils.config import config
from utils.logger import logger
from utils.paths import PathManager

AUDIT_CSV = 'slide_audit.csv'

AUDIT_FIELDS = ('cohort', 'project_id', 'case_id', 'modality', 'slide_id',
                'specimen_id', 'tissue', 'modifier', 'series_description',
                'preservation', 'stains', 'manufacturer', 'model', 'mpp',
                'width', 'height', 'levels', 'size', 'series_uid')

SUMMARY_FIELDS = (('modality', 'Modality'),
                  ('tissue', 'Tissue type'),
                  ('preservation', 'Preservation method'),
                  ('stains', 'Stains'),
                  ('manufacturer', 'Scanner'))

# Slide Microscopy is the only modality that holds tileable pixels. Everything
# else in an IDC collection download -- CT, MR, and any annotation or
# segmentation series -- is counted and reported, never tiled.
SLIDE_MODALITY = 'SM'


def _first(dataset, keyword: str):
    sequence = getattr(dataset, keyword, None)
    return sequence[0] if sequence else None


class CptacAuditor:
    """One row per slide, plus the counts that decide what gets tiled."""

    def __init__(self, cohorts: List[str], out_dir: Optional[Path] = None):
        self.cohorts = cohorts
        self.out_dir = Path(out_dir) if out_dir else None
        self.rows: List[dict] = []

    def run(self) -> List[dict]:
        import pydicom

        for name in self.cohorts:
            cohort = load_cohort(config.dataset_root / name, read_headers=True)
            logger.header(f'Auditing {len(cohort)} slide(s) from {name}')

            for slide in cohort.slides:
                files = sorted(cohort.slide_path(slide).glob('*.dcm'))
                if not files:
                    continue
                dataset = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)
                self.rows.append(self._row(name, slide, dataset))

        if not self.rows:
            logger.warning('No slides audited')
            return self.rows

        self._report()
        self._write()
        return self.rows

    def _row(self, cohort_name: str, slide: dict, dataset) -> dict:
        specimen = _first(dataset, 'SpecimenDescriptionSequence')

        return {
            'cohort': cohort_name,
            'project_id': slide['Project ID'],
            'case_id': slide['Case ID'],
            'modality': slide['modality'] or str(getattr(dataset, 'Modality', '') or '-'),
            'slide_id': slide.get('slide_id') or '',
            'specimen_id': str(getattr(specimen, 'SpecimenIdentifier', '') or ''),
            'tissue': classify_tissue(dataset),
            'modifier': ' / '.join(modifier_meanings(dataset)),
            'series_description': str(getattr(dataset, 'SeriesDescription', '') or ''),
            'preservation': classify_specimen(dataset),
            'stains': ' / '.join(stain_meanings(dataset)) or '-',
            'manufacturer': slide.get('manufacturer') or '',
            'model': slide.get('model') or '',
            'mpp': slide.get('mpp') or '',
            'width': slide.get('width') or '',
            'height': slide.get('height') or '',
            'levels': slide.get('levels') or '',
            'size': slide['size'],
            'series_uid': slide['series_uid'],
        }

    def _counts(self, field: str) -> Dict[str, Counter]:
        by_project: Dict[str, Counter] = {}
        for row in self.rows:
            by_project.setdefault(row['project_id'], Counter())[row[field] or '-'] += 1
        return by_project

    def _report(self):
        total = len(self.rows)
        logger.subsection('Audit summary')
        logger.result('Slides', total)
        logger.result('Cases', len({(r['project_id'], r['case_id']) for r in self.rows}))
        logger.result('On disk', human_bytes(sum(r['size'] for r in self.rows)))

        for field, title in SUMMARY_FIELDS:
            logger.subsection(title)
            overall = Counter()
            for project, counts in sorted(self._counts(field).items()):
                overall += counts
                logger.result(project, ', '.join(f'{k} {v}' for k, v in counts.most_common()))
            top, count = overall.most_common(1)[0]
            logger.result('most slides', f'{top} ({count} of {total}, {count / total:.1%})')

        slides = [r for r in self.rows if r['modality'] == SLIDE_MODALITY]
        other = total - len(slides)
        if other:
            logger.warning(f'{other} series are not {SLIDE_MODALITY} -- radiology or '
                           f'annotation data, not slides; the pixel pipelines skip them')

        normals = sum(1 for r in slides if r['tissue'] == 'normal')
        unknown = sum(1 for r in slides if r['tissue'] == 'unknown')
        if normals:
            logger.warning(f'{normals} slide(s) are normal tissue -- exclude them '
                           f'before labelling by collection')
        if unknown:
            logger.warning(f'{unknown} slide(s) have no tissue type in the header')

        logger.subsection(f'Tissue type, {SLIDE_MODALITY} only')
        logger.result('Slides', len(slides))
        for project in sorted({r['project_id'] for r in slides}):
            counts = Counter(r['tissue'] for r in slides if r['project_id'] == project)
            logger.result(project, ', '.join(f'{k} {v}' for k, v in counts.most_common()))

    def _write(self) -> Path:
        out_dir = self.out_dir or PathManager.resolve(config.output_dir / 'analysis' / 'cptac')
        path = out_dir / AUDIT_CSV
        write_csv(path, AUDIT_FIELDS,
                  [[row.get(field, '') for field in AUDIT_FIELDS]
                   for row in sorted(self.rows, key=lambda r: (r['project_id'],
                                                               r['case_id'],
                                                               r['slide_id']))])
        logger.result('Audit', path)
        return path
