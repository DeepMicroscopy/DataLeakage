from pathlib import Path
from typing import Dict, List, Tuple

from data.pipelines.scc import SegmentationSpec
from preprocessing.scc.finetune import ARMS, FROM_TRAIN, ORIGINS, SCRATCH, TUNE, arm_split_name
from training.mil_mlp.val_absorb import FINAL_CKPT
from training.results import HISTORY_JSON, reports_dir
from training.unet.finetune import RUNS, base_run, run_name
from training.unet.model import UNetPlan
from training.unet.study_eval import (
    Counts, Pair, StudyRun, fold_counts, load_catch_counts, load_test_counts, run_slides_dir, study_catch_dir,
    write_catch_ci, write_test_ci,
)
from training.unet.trainer import run_directory
from utils.logger import logger
from utils.study import isolated

BASE = 'base'
JOINT, SEQUENTIAL, WITHOUT_SET = 'joint', 'sequential', 'without S'


def arm_label(origin: str, k: int, arm: str) -> str:
    return f'{origin}_k{k:02d}_{arm}'


def arm_role(origin: str, arm: str) -> str:
    if arm == TUNE:
        return SEQUENTIAL
    return WITHOUT_SET if origin == FROM_TRAIN else JOINT


def run_folders(plan: dict, model_name: str) -> Dict[str, List[Path]]:
    cohort, split, folds = plan['cohort'], plan['split'], range(plan['folds'])
    folders = {BASE: [base_run(model_name, cohort, split, fold) for fold in folds]}
    for origin in ORIGINS:
        for k in plan['k'][origin]:
            for arm in ARMS:
                folders[arm_label(origin, k, arm)] = [
                    isolated(run_directory(
                        run_name(model_name), cohort, arm_split_name(split, origin, k, arm, fold), fold
                    ))
                    for fold in folds
                ]
    return folders


def trained_runs(plan: dict, model_name: str, unet_plan: UNetPlan) -> List[StudyRun]:
    runs = []
    for label, folders in run_folders(plan, model_name).items():
        missing = [fold for fold, folder in enumerate(folders)
                   if not (folder / HISTORY_JSON).is_file() or not (folder / FINAL_CKPT).is_file()]
        if missing:
            logger.warning(f'Skipping {label}: fold(s) {missing} are not trained to the end')
            continue
        runs.append(StudyRun(label, tuple(folder / FINAL_CKPT for folder in folders), unet_plan))
    return runs


def predictions_dir(spec: SegmentationSpec) -> Path:
    return reports_dir(cohort=spec.cohort) / spec.split / RUNS


def predictions_path(spec: SegmentationSpec, label: str) -> Path:
    return isolated(predictions_dir(spec) / f'{label}.npz')


def catch_directory(spec: SegmentationSpec, model_name: str) -> Path:
    return study_catch_dir(model_name, spec.split, RUNS)


def run_tags(plan: dict) -> Dict[str, dict]:
    tags = {BASE: {'origin': '', 'k': 0, 'arm': BASE, 'role': ''}}
    for origin in ORIGINS:
        for k in plan['k'][origin]:
            for arm in ARMS:
                tags[arm_label(origin, k, arm)] = {'origin': origin, 'k': k, 'arm': arm, 'role': arm_role(origin, arm)}
    return tags


def joint_label(origin: str, k: int) -> str:
    return BASE if origin == FROM_TRAIN else arm_label(origin, k, SCRATCH)


def arm_pairs(plan: dict) -> List[Pair]:
    sets = [(origin, k) for origin in ORIGINS for k in plan['k'][origin]]
    pairs = [(joint_label(origin, k), arm_label(origin, k, TUNE)) for origin, k in sets]
    for origin, k in sets:
        scratch, tune = arm_label(origin, k, SCRATCH), arm_label(origin, k, TUNE)
        pairs += [(scratch, tune), (BASE, scratch), (BASE, tune)]
    return list(dict.fromkeys(pairs))


def _ready(counts: Counts, plan: dict) -> Tuple[Counts, Dict[str, dict], List[Pair]]:
    tags = run_tags(plan)
    missing = [label for label in tags if label not in counts]
    if missing:
        logger.warning(f'{len(counts)} of {len(tags)} runs scored, missing: {", ".join(missing)}')
    return fold_counts(counts), tags, arm_pairs(plan)


def analyze(spec: SegmentationSpec, plan: dict, model_name: str, resamples: int = 1000) -> List[Path]:
    paths = {label: predictions_path(spec, label) for label in run_tags(plan)}
    _, counts = load_test_counts({label: path for label, path in paths.items() if path.is_file()})
    return write_test_ci(
        *_ready(counts, plan), predictions_dir(spec) / f'{model_name}_ft_test_ci',
        f'{model_name} | joint vs sequential', resamples
    )


def analyze_catch(spec: SegmentationSpec, plan: dict, model_name: str, resamples: int = 1000) -> List[Path]:
    directory = catch_directory(spec, model_name)
    _, counts = load_catch_counts(
        {label: run_slides_dir(directory, label) for label in run_tags(plan)},
        exclude_patients=plan['catch_patients']
    )
    return write_catch_ci(
        *_ready(counts, plan), directory / f'{model_name}_ft_catch_ci',
        f'{model_name} | joint vs sequential', resamples
    )
