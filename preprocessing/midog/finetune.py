from pathlib import Path
from typing import Dict, List, Sequence

import tifffile

from data.pipelines.midog.external import memory_mappable
from preprocessing.midog.test_cohort import is_excluded
from utils.config import config
from utils.logger import logger
from utils.study import isolated

ROIS_SUBDIR = 'rois'


def scanner_cases(rows: Sequence[dict]) -> Dict[str, List[str]]:
    cases: Dict[str, set] = {}
    for row in rows:
        cases.setdefault(row['scanner'], set()).add(int(row['case_id']))
    return {scanner: [str(case) for case in sorted(found)] for scanner, found in sorted(cases.items())}


def roi_path(directory: Path, case_id: int) -> Path:
    return directory / f'{case_id:03d}.tiff'


def copies_dir(cohort: str) -> Path:
    return isolated(config.study_cache_dir / ROIS_SUBDIR / cohort)


def prepare_rois(cohort: str, cases: Sequence[int]) -> Path:
    banned = [case for case in cases if is_excluded(case)]
    if banned:
        raise ValueError(f'Cases {banned} come from an excluded scanner and must never be used')
    source = config.dataset_root / cohort
    if all(memory_mappable(roi_path(source, case)) for case in cases):
        return source

    out_dir = copies_dir(cohort)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [case for case in cases if not roi_path(out_dir, case).is_file()]
    logger.info(f'{cohort} ROIs are compressed: writing {len(todo)} uncompressed copies to {out_dir}')
    for position, case in enumerate(todo, start=1):
        target = roi_path(out_dir, case)
        partial = target.with_suffix('.partial')
        tifffile.imwrite(partial, tifffile.imread(roi_path(source, case))[..., :3], photometric='rgb')
        partial.replace(target)
        logger.progress(f'[{position}/{len(todo)}] {target.name}')
    return out_dir


def rois_dir(cohort: str, cases: Sequence[int]) -> Path:
    copies = copies_dir(cohort)
    if all(roi_path(copies, case).is_file() for case in cases):
        return copies
    source = config.dataset_root / cohort
    if all(memory_mappable(roi_path(source, case)) for case in cases):
        return source
    raise FileNotFoundError(f'{cohort} ROIs are compressed and not all copied to {copies}; run midog-ft-prepare first')
