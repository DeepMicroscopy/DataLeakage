import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from typing import Dict, List, Optional, Sequence, Set, Tuple

from data.utils.cohort import (
    Cohort,
    CohortFiles,
    human_bytes,
    project_label,
    write_csv,
    write_tsv,
)
from utils.config import config
from utils.logger import logger

DEFAULT_COHORT = 'TCGA/RCC'
SELECTION_CSV = 'subsample_selection.csv'

SELECTION_FIELDS = (
    'case_submitter_id', 'project_id', 'label', 'tss', 'n_slides',
    'annotated', 'bytes', 'size_human', 'slide_files'
)


def patients_of(slides: Sequence[dict]) -> Dict[str, List[dict]]:
    patients: Dict[str, List[dict]] = defaultdict(list)
    for slide in slides:
        patients[slide['Case ID']].append(slide)
    return dict(patients)


def annotated_file_ids(metadata: Sequence[dict]) -> Set[str]:
    return {entry['file_id'] for entry in metadata if entry.get('annotations')}


def select_for_class(
        slides: Sequence[dict],
        target: int,
        annotated: Set[str],
        rng: Random,
) -> List[str]:
    by_patient = patients_of(slides)

    by_site: Dict[str, List[str]] = defaultdict(list)
    for case, case_slides in by_patient.items():
        by_site[case_slides[0]['tss']].append(case)

    def rank(case: str) -> tuple:
        is_annotated = any(s['File ID'] in annotated for s in by_patient[case])
        return int(is_annotated), rng.random(), case

    pools = {site: sorted(cases, key=rank) for site, cases in by_site.items()}

    order = sorted(pools, key=lambda s: (-len(pools[s]), s))
    chosen: List[str] = []
    while len(chosen) < target and any(pools.values()):
        for site in order:
            if not pools[site]:
                continue
            chosen.append(pools[site].pop(0))
            if len(chosen) >= target:
                break
    return chosen


def summarise(label: str, rows: Sequence[dict]) -> str:
    slides = Counter(row['Project ID'] for row in rows)
    cases: Dict[str, Set[str]] = defaultdict(set)
    for row in rows:
        cases[row['Project ID']].add(row['Case ID'])
    parts = [f'{project_label(p)} {len(cases[p])}c/{slides[p]}s' for p in sorted(slides)]
    total_cases = sum(len(v) for v in cases.values())
    return f'{label:10} ' + '   '.join(parts) + f'   TOTAL {total_cases}c/{len(rows)}s'


def run_subsample(
        cohort: str = DEFAULT_COHORT,
        out_cohort: Optional[str] = None,
        per_class: Optional[int] = None,
        seed: int = 42,
) -> Path:
    cohort_dir = config.dataset_root / cohort
    if not cohort_dir.is_dir():
        raise FileNotFoundError(f'Cohort directory not found: {cohort_dir}')

    source = Cohort(cohort_dir)
    files: CohortFiles = source.files
    annotated = annotated_file_ids(source.metadata)

    per_project_patients = {p: len(source.cases_of(p)) for p in source.projects}
    target = per_class or min(per_project_patients.values())
    out_name = out_cohort or f'{cohort}-{target}'
    out_dir = config.dataset_root / out_name

    if out_dir.resolve() == cohort_dir.resolve():
        raise ValueError('Refusing to overwrite the source cohort; pass --out-cohort')

    logger.header(f'Cohort subsample -- {cohort}')
    logger.result('Source', cohort_dir)
    logger.result('Output cohort', out_name)
    logger.result('Patients per class', target)
    logger.result('Seed', seed)
    logger.result('Annotated files in source', f'{len(annotated):,}')

    rng = Random(seed)
    chosen_cases: Set[str] = set()

    logger.subsection('Selection')
    for project in source.projects:
        pool = source.slides_of(project)
        picked = select_for_class(pool, target, annotated, rng)
        if len(picked) < target:
            logger.warning(f'{project_label(project)}: only {len(picked)} patients '
                           f'available, asked for {target}')
        chosen_cases.update(picked)
        picked_set = set(picked)
        sites = len({s['tss'] for s in pool if s['Case ID'] in picked_set})
        logger.result(f'  {project_label(project)}',
                      f'{len(picked):>4} of {per_project_patients[project]:>4} patients   '
                      f'{sites:>3} sites', width=12)

    kept_sheet = [row for row in source.sheet if row['Case ID'] in chosen_cases]
    kept_ids = {row['File ID'] for row in kept_sheet}
    dropped_sheet = [row for row in source.sheet if row['File ID'] not in kept_ids]
    kept_manifest = [row for row in source.manifest if row['id'] in kept_ids]
    kept_metadata = [entry for entry in source.metadata if entry['file_id'] in kept_ids]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(out_dir / files.sample_sheet.name, source.sheet_fields, kept_sheet)
    write_tsv(out_dir / files.manifest.name, source.manifest_fields, kept_manifest)
    with open(out_dir / files.metadata.name, 'w', encoding='utf-8') as handle:
        json.dump(kept_metadata, handle, indent=2)

    by_case = patients_of([s for s in source.slides if s['Case ID'] in chosen_cases])
    selection_path = out_dir / SELECTION_CSV
    write_csv(
        selection_path, SELECTION_FIELDS,
        sorted(
            (
                [case, slides[0]['Project ID'], project_label(slides[0]['Project ID']),
                 slides[0]['tss'], len(slides),
                 int(any(s['File ID'] in annotated for s in slides)),
                 sum(s['size'] for s in slides),
                 human_bytes(sum(s['size'] for s in slides)),
                 ' ; '.join(sorted(s['File Name'] for s in slides))]
                for case, slides in by_case.items()
            ),
            key=lambda row: (row[2], row[0])
        )
    )

    kept_slides = [s for s in source.slides if s['File ID'] in kept_ids]
    kept_bytes = sum(s['size'] for s in kept_slides)
    kept_sites = len({s['tss'] for s in kept_slides})

    logger.subsection('Cohort size')
    logger.print(summarise('source', source.sheet))
    logger.print(summarise('dropped', dropped_sheet))
    logger.print(summarise('subset', kept_sheet))

    logger.subsection('Download')
    logger.result('Slides to fetch', f'{len(kept_sheet):,} of {len(source.sheet):,}', width=40)
    logger.result('Bytes to fetch',
                  f'{human_bytes(kept_bytes)} of {human_bytes(source.total_bytes)} '
                  f'({kept_bytes / source.total_bytes:.0%})', width=40)

    ids_match = ({row['id'] for row in kept_manifest} == kept_ids == {entry['file_id'] for entry in kept_metadata})

    logger.subsection('Checks')
    logger.result('manifest == sheet == metadata ids', ids_match, width=40)
    logger.result('tissue source sites retained', f'{kept_sites} of {len(source.by_site())}', width=40)
    logger.result('annotated files retained', len(kept_ids & annotated), width=40)

    logger.subsection('Written')
    for path in (out_dir / files.manifest.name, out_dir / files.sample_sheet.name,
                 out_dir / files.metadata.name, selection_path):
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=40)

    if not ids_match:
        raise ValueError('Subset files disagree on file ids')

    logger.success(f'{len(kept_sheet)} slides across {len(chosen_cases)} patients written to {out_name}')
    rel_dir = Path('data') / out_name
    logger.info(f'Download with: gdc-client download '
                f'-m {rel_dir / files.manifest.name} -d {rel_dir}')
    return out_dir
