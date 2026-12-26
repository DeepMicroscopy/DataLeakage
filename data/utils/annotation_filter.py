import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.utils.cohort import CohortFiles, collapse_ids, read_tsv, write_tsv
from utils import config, logger

DEFAULT_COHORT = 'TCGA/NSCLC'
DEFAULT_SOURCE = 'uncleaned'

ANNOTATION_CSV = 'annotated_cases_annotations.csv'
CASE_CSV = 'annotated_cases_summary.csv'


def collect_annotations(files: List[dict]) -> Dict[str, dict]:
    annotations: Dict[str, dict] = {}
    for entry in files:
        for annotation in entry.get('annotations') or []:
            annotations[annotation['annotation_id']] = annotation
    return annotations


def case_of(annotation: dict) -> str:
    return annotation.get('case_submitter_id') or annotation.get('entity_submitter_id', '')


def excluded_file_ids(
        files: List[dict],
        sheet: List[Dict[str, str]],
        drop_cases: Set[str],
        drop_case_uuids: Set[str],
        spare_cases: Set[str],
) -> Set[str]:
    file_ids: Set[str] = set()

    for entry in files:
        if entry.get('annotations'):
            file_ids.add(entry['file_id'])
        for entity in entry.get('associated_entities') or []:
            if entity.get('case_id') in drop_case_uuids:
                file_ids.add(entry['file_id'])

    for row in sheet:
        if row['Case ID'] in drop_cases:
            file_ids.add(row['File ID'])

    if spare_cases:
        file_ids -= {row['File ID'] for row in sheet if row['Case ID'] in spare_cases}

    return file_ids


def write_annotation_report(
        out_dir: Path,
        annotations: Dict[str, dict],
        case_project: Dict[str, str],
        case_slides: Dict[str, Set[str]],
) -> Tuple[Path, Path]:
    per_case: Dict[str, List[dict]] = defaultdict(list)
    for annotation in annotations.values():
        per_case[case_of(annotation)].append(annotation)

    def note(annotation: dict) -> str:
        return (annotation.get('notes') or '').replace('\n', ' ').strip()

    annotation_path = out_dir / ANNOTATION_CSV
    with open(annotation_path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'case_submitter_id', 'project_id', 'n_slides_for_case',
            'annotation_id', 'category', 'classification', 'status',
            'entity_type', 'entity_submitter_id', 'created_datetime', 'notes'
        ])
        rows = [
            [case_of(a), case_project.get(case_of(a), ''), len(case_slides.get(case_of(a), ())),
             a['annotation_id'], a.get('category', ''), a.get('classification', ''),
             a.get('status', ''), a.get('entity_type', ''), a.get('entity_submitter_id', ''),
             a.get('created_datetime', ''), note(a)]
            for a in annotations.values()
        ]
        writer.writerows(sorted(rows, key=lambda r: (r[1], r[4], r[0])))

    case_path = out_dir / CASE_CSV
    with open(case_path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'case_submitter_id', 'project_id', 'n_slides_for_case',
            'n_annotations', 'categories', 'classifications',
            'notes_joined', 'slide_files'
        ])
        rows = [
            [case, case_project.get(case, ''), len(case_slides.get(case, ())), len(items),
             ' | '.join(sorted({i.get('category', '') for i in items})),
             ' | '.join(sorted({i.get('classification', '') for i in items})),
             ' || '.join(note(i) for i in items),
             ' ; '.join(sorted(case_slides.get(case, ())))]
            for case, items in per_case.items()
        ]
        writer.writerows(sorted(rows, key=lambda r: (r[1], r[4], r[0])))

    return annotation_path, case_path


def report_categories(annotations: Dict[str, dict], case_project: Dict[str, str]):
    logger.subsection('Annotation categories (unique annotations)')
    for category, count in Counter(a.get('category', '') for a in annotations.values()).most_common():
        logger.result(category, count, width=68)

    logger.subsection('Classification / status')
    for field in ('classification', 'status', 'entity_type'):
        counts = Counter(a.get(field, '') for a in annotations.values())
        logger.result(field, ', '.join(f'{k}={v}' for k, v in counts.most_common()), width=68)

    per_case: Dict[str, Set[str]] = defaultdict(set)
    for annotation in annotations.values():
        per_case[case_of(annotation)].add(annotation.get('category', ''))

    logger.subsection('Annotated cases by category combination')
    grouped: Dict[str, List[str]] = defaultdict(list)
    for case, categories in per_case.items():
        grouped[' | '.join(sorted(categories))].append(case)
    for combo, cases in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        logger.print(f'\n  {combo}  ({len(cases)} cases)')
        for case in sorted(cases, key=lambda c: (case_project.get(c, ''), c)):
            logger.print(f'    {case_project.get(case, "?")[5:]:5} {case}')


def summarise(label: str, rows: List[Dict[str, str]]) -> str:
    slides = Counter(row['Project ID'] for row in rows)
    cases: Dict[str, Set[str]] = defaultdict(set)
    for row in rows:
        cases[row['Project ID']].add(row['Case ID'])
    parts = [f'{project[5:]} {len(cases[project])}c/{slides[project]}s'
             for project in sorted(slides)]
    total_cases = sum(len(v) for v in cases.values())
    return f'{label:10} ' + '   '.join(parts) + f'   TOTAL {total_cases}c/{len(rows)}s'


def run_annotation_filter(
        cohort: str = DEFAULT_COHORT,
        source: str = DEFAULT_SOURCE,
        out_dir: str = None,
        report_only: bool = False,
        keep_categories: Sequence[str] = (),
):
    cohort_dir = config.dataset_root / cohort
    source_dir = cohort_dir / source
    out_dir = Path(out_dir).resolve() if out_dir else cohort_dir

    if not source_dir.is_dir():
        logger.error(f'Source directory not found: {source_dir}')
        logger.info(f'Expected the pristine GDC export under {cohort}/{source}/')
        sys.exit(1)

    files = CohortFiles(source_dir)
    logger.header(f'Annotation filter -- {cohort}')
    logger.result('Source', source_dir)
    logger.result('Output', out_dir)

    with open(files.metadata, encoding='utf-8') as handle:
        metadata: List[dict] = json.load(handle)

    sheet_fields, sheet = read_tsv(files.sample_sheet)
    manifest_fields, manifest = read_tsv(files.manifest)

    for row in sheet:
        row['Case ID'] = collapse_ids(row['Case ID'])
        row['Sample ID'] = collapse_ids(row['Sample ID'])

    case_project = {row['Case ID']: row['Project ID'] for row in sheet}
    case_slides: Dict[str, Set[str]] = defaultdict(set)
    for row in sheet:
        case_slides[row['Case ID']].add(row['File Name'])

    annotations = collect_annotations(metadata)
    annotated_cases = {case_of(a) for a in annotations.values()}

    if not annotations:
        logger.warning('No annotations found -- is the source already filtered?')

    logger.subsection('Totals')
    logger.result('Files in metadata', len(metadata))
    logger.result('Cases in sample sheet', len(case_project))
    logger.result('Unique annotations', len(annotations))
    logger.result('Annotated cases', len(annotated_cases))

    report_categories(annotations, case_project)

    annotation_csv, case_csv = write_annotation_report(
        source_dir, annotations, case_project, case_slides)
    logger.subsection('Annotation report written')
    logger.result('Per annotation', annotation_csv.name)
    logger.result('Per case', case_csv.name)

    if report_only:
        logger.success('Report only -- cohort left untouched.')
        return

    keep = set(keep_categories)
    drop_cases: Set[str] = set()
    drop_case_uuids: Set[str] = set()
    for annotation in annotations.values():
        if annotation.get('category', '') in keep:
            continue
        drop_cases.add(case_of(annotation))
        if annotation.get('case_id'):
            drop_case_uuids.add(annotation['case_id'])

    spared = annotated_cases - drop_cases
    if keep:
        logger.subsection(f'Spared by --keep-category ({len(spared)} cases)')
        for case in sorted(spared):
            logger.print(f'    {case}')

    drop_ids = excluded_file_ids(metadata, sheet, drop_cases, drop_case_uuids, spared)

    kept_sheet = [row for row in sheet if row['File ID'] not in drop_ids]
    dropped_sheet = [row for row in sheet if row['File ID'] in drop_ids]
    kept_manifest = [row for row in manifest if row['id'] not in drop_ids]
    kept_metadata = [entry for entry in metadata if entry['file_id'] not in drop_ids]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / files.sample_sheet.name, sheet_fields, kept_sheet)
    write_tsv(out_dir / files.manifest.name, manifest_fields, kept_manifest)
    with open(out_dir / files.metadata.name, 'w', encoding='utf-8') as handle:
        json.dump(kept_metadata, handle, indent=2)
    write_tsv(files.excluded_sheet(), sheet_fields, dropped_sheet)

    logger.subsection('Cohort size')
    logger.print(summarise('before', sheet))
    logger.print(summarise('excluded', dropped_sheet))
    logger.print(summarise('clean', kept_sheet))

    ids_match = ({row['id'] for row in kept_manifest}
                 == {row['File ID'] for row in kept_sheet}
                 == {entry['file_id'] for entry in kept_metadata})
    residual = sum(1 for entry in kept_metadata if entry.get('annotations'))
    multi = {case: n for case, n in Counter(r['Case ID'] for r in kept_sheet).items() if n > 1}

    logger.subsection('Checks')
    logger.result('manifest == sheet == metadata ids', ids_match)
    logger.result('residual annotated files', residual)
    logger.result('cases with >1 slide', f'{len(multi)} ({sum(multi.values())} slides)')

    logger.subsection('Written')
    for path in (out_dir / files.manifest.name, out_dir / files.sample_sheet.name,
                 out_dir / files.metadata.name, files.excluded_sheet()):
        logger.result(path.name, f'{path.stat().st_size:,} bytes')

    if not ids_match or (residual and not keep):
        logger.error('Consistency check failed.')
        sys.exit(1)
    logger.success(f'{len(kept_sheet)} slides across '
                   f'{len({r["Case ID"] for r in kept_sheet})} cases retained.')


def main():
    parser = argparse.ArgumentParser(
        description='Report GDC case annotations and write an annotation-free cohort.')
    parser.add_argument('--cohort', default=DEFAULT_COHORT,
                        help=f'Cohort directory relative to dataset root (default: {DEFAULT_COHORT})')
    parser.add_argument('--source', default=DEFAULT_SOURCE,
                        help=f'Subdirectory holding the pristine GDC export (default: {DEFAULT_SOURCE})')
    parser.add_argument('--out-dir', default=None,
                        help='Where the filtered files go (default: the cohort directory)')
    parser.add_argument('--report-only', action='store_true',
                        help='Write only the annotation CSVs, leave the cohort untouched')
    parser.add_argument('--keep-category', action='append', default=[], metavar='CATEGORY',
                        help='Do not exclude cases whose only annotations are this category (repeatable, exact match)')
    args = parser.parse_args()

    run_annotation_filter(
        cohort=args.cohort,
        source=args.source,
        out_dir=args.out_dir,
        report_only=args.report_only,
        keep_categories=args.keep_category,
    )


if __name__ == '__main__':
    main()
