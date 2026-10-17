from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from data.utils.cohort import Cohort, human_bytes, project_label, write_csv
from utils.config import config
from utils.logger import logger
from utils.paths import PathManager

DEFAULT_COHORT = 'TCGA/NSCLC'

CLASS_SUMMARY_CSV = 'class_summary.csv'
MULTI_SLIDE_CSV = 'multi_slide_patients.csv'
INSTITUTION_CSV = 'institution_summary.csv'

CONSTANT_FIELDS = (
    ('Data Category', 'Data category'),
    ('Data Type', 'Data type'),
    ('Tissue Type', 'Tissue type'),
    ('Tumor Descriptor', 'Tumor descriptor'),
    ('Specimen Type', 'Specimen type'),
    ('Preservation Method', 'Preservation method'),
    ('slide_type', 'Slide type'),
    ('sample_code', 'Sample code'),
    ('vial', 'Vial'),
)


class DatasetAnalyzer:
    def __init__(self, cohort: str = DEFAULT_COHORT, out_dir: Optional[Path] = None,
                 read_headers: bool = False):
        self.cohort_name = cohort
        self.cohort_dir = config.dataset_root / cohort
        self.out_dir = Path(out_dir) if out_dir else None
        self.read_headers = read_headers
        self.cohort: Optional[Cohort] = None
        self.institutions = None

    # load
    def load_cohort(self):
        from data.splits import Institutions, institution_lookup
        from data.utils.loader import load_cohort

        logger.step(1, 3, f"Loading cohort from {self.cohort_dir}")

        self.cohort = load_cohort(self.cohort_dir, read_headers=self.read_headers)
        if isinstance(self.cohort, Cohort):
            self.institutions = Institutions.load(institution_lookup())

        logger.success(f"Loaded {len(self.cohort):,} slides "f"across {len(self.cohort.by_case()):,} cases")

    def by_institution(self) -> Dict[str, List[dict]]:
        institutions: Dict[str, List[dict]] = defaultdict(list)
        for slide in self.cohort.slides:
            institutions[self.institutions.name_for(slide['tss'])].append(slide)
        return dict(institutions)

    def institution_table(self) -> List[dict]:
        rows = []
        for name, slides in self.by_institution().items():
            balance = Counter(project_label(s['Project ID']) for s in slides)
            rows.append({
                'institution': name,
                'tss_codes': ' ; '.join(sorted({s['tss'] for s in slides})),
                'patients': len({s['Case ID'] for s in slides}),
                'slides': len(slides),
                'classes': len(balance),
                'class_counts': ' ; '.join(f'{k}:{v}' for k, v in sorted(balance.items())),
                'purity': max(balance.values()) / len(slides),
                'bytes': sum(s['size'] for s in slides),
            })
        return sorted(rows, key=lambda row: (-row['slides'], row['institution']))

    # compute
    def compute_statistics(self) -> dict:
        cohort = self.cohort
        cases = cohort.by_case()
        stats = {
            'Cohort': self.cohort_name,
            'Classes': ', '.join(project_label(p) for p in cohort.projects),
            'Slides (WSI)': f'{len(cohort):,}',
            'Patients (cases)': f'{len(cases):,}',
        }
        if cohort.has_samples:
            stats['Samples'] = f'{len({s["Sample ID"] for s in cohort.slides}):,}'
        if cohort.has_institutions:
            stats['Tissue source sites'] = f'{len(cohort.by_site()):,}'
        stats.update({
            'Slides per patient (mean)': f'{len(cohort) / len(cases):.2f}',
            'Patients with >1 slide': f'{sum(1 for v in cases.values() if len(v) > 1):,}',
            'Total size on disk': human_bytes(cohort.total_bytes),
            'Mean slide size': human_bytes(cohort.total_bytes / len(cohort)),
        })
        return stats

    def class_table(self) -> List[dict]:
        cohort = self.cohort
        rows = []
        for project in cohort.projects:
            slides = cohort.slides_of(project)
            cases = cohort.cases_of(project)
            rows.append({
                'project_id': project,
                'label': project_label(project),
                'patients': len(cases),
                'slides': len(slides),
                'samples': len({s['Sample ID'] for s in slides}) if cohort.has_samples else 0,
                'sites': len({s['tss'] for s in slides}) if cohort.has_institutions else 0,
                'slides_per_patient': len(slides) / len(cases),
                'slide_share': len(slides) / len(cohort),
                'bytes': sum(s['size'] for s in slides),
            })
        return rows

    def multi_slide_table(self) -> List[dict]:
        rows = [
            {
                'case_submitter_id': case,
                'project_id': slides[0]['Project ID'],
                'n_slides': len(slides),
                'tss': slides[0].get('tss', ''),
                'bytes': sum(s['size'] for s in slides),
                'slide_files': ' ; '.join(sorted(s['File Name'] for s in slides)),
            }
            for case, slides in self.cohort.by_case().items() if len(slides) > 1
        ]
        return sorted(rows, key=lambda r: (-r['n_slides'], r['case_submitter_id']))

    def slides_per_patient_distribution(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for slides in self.cohort.by_case().values():
            counts[len(slides)] = counts.get(len(slides), 0) + 1
        return dict(sorted(counts.items()))

    def consistency_checks(self) -> List[tuple]:
        cohort = self.cohort
        if hasattr(cohort, 'consistency_checks'):
            return cohort.consistency_checks()

        sheet_ids = {s['File ID'] for s in cohort.slides}
        manifest_ids = set(cohort.size_by_id)
        metadata_ids = {e['file_id'] for e in cohort.metadata}
        ids_match = sheet_ids == manifest_ids == metadata_ids

        duplicate_names = len(cohort.slides) - len({s['File Name'] for s in cohort.slides})
        duplicate_md5 = len(cohort.metadata) - len({e['md5sum'] for e in cohort.metadata})
        unreleased = sum(1 for state in cohort.state_by_id.values() if state != 'released')
        missing_size = sum(1 for s in cohort.slides if not s['size'])
        annotated = sum(1 for e in cohort.metadata if e.get('annotations'))
        multi_sample = sum(1 for v in cohort.by_case().values() if len({s['Sample ID'] for s in v}) > 1)
        multi_project = sum(1 for v in cohort.case_projects().values() if len(v) > 1)

        return [
            ('sheet == manifest == metadata ids', ids_match, ids_match),
            ('duplicate file names', duplicate_names, duplicate_names == 0),
            ('duplicate md5 checksums', duplicate_md5, duplicate_md5 == 0),
            ('files not in state=released', unreleased, unreleased == 0),
            ('files with missing size', missing_size, missing_size == 0),
            ('files carrying GDC annotations', annotated, annotated == 0),
            ('cases with >1 sample', multi_sample, multi_sample == 0),
            ('cases in >1 project', multi_project, multi_project == 0),
        ]

    # report
    def write_reports(self) -> List[Path]:
        out_dir = self.out_dir or PathManager.resolve(
            config.output_dir / 'analysis' / self.cohort_name)

        class_path = out_dir / CLASS_SUMMARY_CSV
        write_csv(
            class_path,
            ['project_id', 'label', 'patients', 'slides', 'samples', 'sites',
             'slides_per_patient', 'slide_share', 'bytes', 'size_human'],
            [[r['project_id'], r['label'], r['patients'], r['slides'], r['samples'],
              r['sites'], f'{r["slides_per_patient"]:.4f}', f'{r["slide_share"]:.4f}',
              r['bytes'], human_bytes(r['bytes'])]
             for r in self.class_table()])

        multi_path = out_dir / MULTI_SLIDE_CSV
        write_csv(
            multi_path,
            ['case_submitter_id', 'project_id', 'n_slides', 'tss', 'bytes', 'size_human', 'slide_files'],
            [
                [
                    r['case_submitter_id'], r['project_id'], r['n_slides'], r['tss'], r['bytes'],
                    human_bytes(r['bytes']), r['slide_files']
                ]
                for r in self.multi_slide_table()
            ]
        )

        if not self.cohort.has_institutions:
            return [class_path, multi_path]

        institution_path = out_dir / INSTITUTION_CSV
        write_csv(
            institution_path,
            ['institution', 'tss_codes', 'patients', 'slides', 'classes',
             'class_counts', 'purity', 'bytes', 'size_human'],
            [
                [
                    r['institution'], r['tss_codes'], r['patients'], r['slides'],
                    r['classes'], r['class_counts'], f'{r["purity"]:.4f}',
                    r['bytes'], human_bytes(r['bytes'])
                ]
                for r in self.institution_table()
            ]
        )

        return [class_path, multi_path, institution_path]

    def _print_class_breakdown(self):
        logger.subsection("Per class")
        logger.result('class', 'patients    slides   samples    sites   slides/patient        size', width=8)
        for row in self.class_table():
            logger.result(
                row['label'],
                f'{row["patients"]:>8,} {row["slides"]:>9,} {row["samples"]:>9,} '
                f'{row["sites"]:>8,} {row["slides_per_patient"]:>16.2f}   '
                f'{human_bytes(row["bytes"]):>10}',
                width=8)

    def _print_institutions(self, limit: int = 10):
        rows = self.institution_table()
        mixed = [row for row in rows if row['classes'] > 1]
        mixed_slides = sum(row['slides'] for row in mixed)

        logger.subsection(f"Per institution ({len(rows):,} institutions from "
                          f"{len(self.cohort.by_site()):,} TSS codes)")
        logger.result('contributing both classes',
                      f'{len(mixed):,} institutions, {mixed_slides:,} slides '
                      f'({mixed_slides / len(self.cohort):.0%} of the cohort)', width=28)
        for row in rows[:limit]:
            logger.result(f'  {row["institution"][:34]}',
                          f'{row["slides"]:>5,} slides  {row["patients"]:>5,} patients  '
                          f'{row["class_counts"]}', width=38)
        if len(rows) > limit:
            logger.print(f"    ... {len(rows) - limit} more (see {INSTITUTION_CSV})")

    def _print_constants(self):
        logger.subsection("Slide fields")
        for field, name in getattr(self.cohort, 'constant_fields', CONSTANT_FIELDS):
            counts = self.cohort.value_counts(field)
            logger.result(name, ', '.join(f'{k} ({v:,})' for k, v in counts.most_common()))

    def _print_multi_slide_patients(self, limit: int = 10):
        rows = self.multi_slide_table()
        distribution = self.slides_per_patient_distribution()

        logger.subsection(f"Slides per patient ({len(rows):,} patients contribute more than one)")
        logger.result('distribution', ', '.join(f'{n}x: {c:,}' for n, c in distribution.items()))
        for row in rows[:limit]:
            logger.result(f'  {project_label(row["project_id"])} {row["case_submitter_id"]}',
                          f'{row["n_slides"]} slides')
        if len(rows) > limit:
            logger.print(f"    ... {len(rows) - limit} more (see {MULTI_SLIDE_CSV})")

    def _print_checks(self):
        logger.subsection("Consistency checks")
        for name, value, passed in self.consistency_checks():
            logger.result(name, f'{value}   {"[OK]" if passed else "[FAIL]"}', width=40)

    # run
    def run(self) -> dict:
        logger.header(f"Cohort Analysis -- {self.cohort_name}")

        self.load_cohort()

        logger.step(2, 3, "Computing statistics")
        stats = self.compute_statistics()
        logger.summary("Cohort Summary", stats)
        self._print_class_breakdown()
        if self.cohort.has_institutions:
            self._print_institutions()
        self._print_constants()
        self._print_multi_slide_patients()
        self._print_checks()

        logger.step(3, 3, "Writing reports")
        for path in self.write_reports():
            logger.result(path.name, f'{path.stat().st_size:,} bytes', width=40)

        failed = [name for name, _, passed in self.consistency_checks() if not passed]
        if failed:
            logger.warning(f"Failed consistency checks: {', '.join(failed)}")
        else:
            logger.success("Dataset analysis complete")

        return stats
