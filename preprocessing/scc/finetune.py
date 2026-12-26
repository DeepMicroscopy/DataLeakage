import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence

from preprocessing.scc.catch import CATCH_CLASS_INDEX, CatchCohort, CatchSlide, catch_scale
from preprocessing.scc.splits import DEV, SAMPLE, SccSplitPlan
from preprocessing.scc.tiling import (
    INDEX_CSV, TileSpec, rasterize, read_polygons, resample, tile_slide, write_index, write_slide,
)
from utils.logger import logger

FROM_TRAIN = 'train'
FROM_CATCH = 'catch'
ORIGINS = (FROM_TRAIN, FROM_CATCH)

SCRATCH = 'scratch'
TUNE = 'tune'
ARMS = (SCRATCH, TUNE)

TRAIN_ONLY = -2

TILING_SPEC_JSON = 'tiling_spec.json'


def arm_split_name(study_split: str, origin: str, k: int, arm: str, fold: int) -> str:
    return f'{study_split}__ft-{origin}-k{k:02d}-{arm}-f{fold}'


def draw_train_samples(plan: SccSplitPlan, fold: int, size: int, seed: int) -> List[str]:
    train, _ = plan.fold(fold)
    samples = sorted({row['sample_id'] for row in train})
    if size > len(samples):
        raise ValueError(f'Fold {fold} has {len(samples)} training samples, cannot draw {size}')
    random.Random(f'{seed}:ft-train:{fold}').shuffle(samples)
    return samples[:size]


def draw_catch_patients(slides: Sequence[CatchSlide], size: int, seed: int) -> List[str]:
    by_type: Dict[str, List[str]] = {}
    for slide in slides:
        patients = by_type.setdefault(slide.tumour_type, [])
        if slide.sample_id not in patients:
            patients.append(slide.sample_id)

    types = sorted(by_type)
    random.Random(f'{seed}:ft-catch:types').shuffle(types)
    queues = []
    for kind in types:
        patients = sorted(by_type[kind])
        random.Random(f'{seed}:ft-catch:{kind}').shuffle(patients)
        queues.append(patients)

    order = [queue[i] for i in range(max(map(len, queues))) for queue in queues if i < len(queue)]
    if size > len(order):
        raise ValueError(f'CATCH has {len(order)} evaluation patients, cannot draw {size}')
    return order[:size]


def catch_row(slide: CatchSlide) -> dict:
    return {**slide.row(), 'bag_id': slide.key, 'unit': SAMPLE, 'role': DEV, 'fold': TRAIN_ONLY}


def train_arm_rows(base: SccSplitPlan, fold: int, samples: Sequence[str], arm: str) -> List[dict]:
    picked = set(samples)
    if arm == SCRATCH:
        return [row for row in base.rows if row['sample_id'] not in picked]
    _, val = base.fold(fold)
    return base.test_rows + val + [row for row in base.dev_rows if row['sample_id'] in picked]


def catch_arm_rows(base: SccSplitPlan, fold: int, rows: Sequence[dict], arm: str) -> List[dict]:
    if arm == SCRATCH:
        return base.rows + list(rows)
    _, val = base.fold(fold)
    return base.test_rows + val + list(rows)


def arm_plan(base: SccSplitPlan, name: str, rows: List[dict]) -> SccSplitPlan:
    return SccSplitPlan(spec=replace(base.spec, name=name), cohort_name=base.cohort_name, rows=rows)


def check_arm(base: SccSplitPlan, plan: SccSplitPlan, fold: int, origin: str, arm: str, members: Sequence[str]):
    samples = lambda rows: {row['sample_id'] for row in rows}
    base_train, base_val = base.fold(fold)
    train, val = plan.fold(fold)
    members = set(members)

    if samples(val) != samples(base_val):
        raise ValueError(f'{plan.spec.name}: fold {fold} validation differs from the study split')
    if samples(plan.test_rows) != samples(base.test_rows):
        raise ValueError(f'{plan.spec.name}: test set differs from the study split')
    if arm == TUNE:
        expected = members
    elif origin == FROM_TRAIN:
        expected = samples(base_train) - members
    else:
        expected = samples(base_train) | members
    if samples(train) != expected:
        raise ValueError(f'{plan.spec.name}: fold {fold} training samples are not the ones the arm needs')


def tile_spec_of(tiles_dir: Path) -> TileSpec:
    path = Path(tiles_dir) / TILING_SPEC_JSON
    if not path.is_file():
        raise FileNotFoundError(f'No tiling spec at {path}; the CATCH slides must be tiled like CanineSCC')
    return TileSpec(**json.loads(path.read_text(encoding='utf-8'))['spec'])


def tile_catch(cohort: CatchCohort, names: Sequence[str], spec: TileSpec, out_dir: Path) -> Path:
    index = Path(out_dir) / INDEX_CSV
    if index.is_file():
        logger.warning(f'CATCH tiles already at {index}, kept as is')
        return index

    wanted = set(names)
    slides = [slide for slide in cohort.slides if slide.key in wanted]
    missing = sorted(wanted - {slide.key for slide in slides})
    if missing:
        raise FileNotFoundError(f'{len(missing)} drawn CATCH slide(s) not under {cohort.directory}: {missing[:5]}')

    logger.header(f'Tiling {len(slides)} CATCH slide(s) for the fine-tuning sets')
    logger.result('Grid', f'{spec.patch_size} px @ {spec.target_mpp} um/px, stride {spec.stride}')
    tiles = []
    for position, slide in enumerate(slides, start=1):
        scale = catch_scale(slide, spec.target_mpp)
        image = resample(slide.path, scale)
        mask = rasterize(read_polygons(cohort, slide), scale, image.shape[1], image.shape[0], CATCH_CLASS_INDEX)
        write_slide(out_dir, slide.key, image, mask)
        found = tile_slide(slide, image, mask, spec)
        if not found:
            logger.warning(f'{slide.key}: no tile carries a CanineSCC class')
        tiles.extend(found)
        logger.progress(f'[{position}/{len(slides)}] {slide.key}  {image.shape[1]}x{image.shape[0]}  {len(found)} tiles')
    return write_index(tiles, out_dir)
