import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

from data.pipelines.scc import SegmentationSpec
from preprocessing.scc.catch import CatchCohort, catch_tag
from preprocessing.scc.finetune import (
    ARMS, FROM_CATCH, FROM_TRAIN, ORIGINS, SCRATCH, arm_plan, arm_split_name, catch_arm_rows, catch_row,
    check_arm, draw_catch_patients, draw_train_samples, train_arm_rows,
)
from preprocessing.scc.splits import MANIFEST_JSON, load_split, split_dir, write_split
from preprocessing.scc.tiling import INDEX_CSV
from training.mil_mlp.val_absorb import FINAL_CKPT, HP_STUDY, study_output
from training.results import HISTORY_JSON
from training.unet.hp_search import (
    CONFIGS_JSON, HP_NAMES, default_hparams, hp_run, hp_run_name, is_trained, prepare_split,
)
from training.unet.trainer import MODEL_BLOCK
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

STUDY = 'finetune_leakage'
DESIGN = 'joint-vs-sequential'
PLANS_SUBDIR = 'plans'
RUNS = 'ft'

FOLDS = 3
K = {FROM_TRAIN: (2, 4, 8), FROM_CATCH: (5, 10, 20)}
EPOCHS = 50
LR_SCALE = 0.1
DRAW_SEED = 0
DEFAULT_CONFIG = 0


@dataclass(frozen=True)
class Job:
    origin: str
    k: int
    fold: int
    arm: str
    split: str


def plan_path(spec: SegmentationSpec) -> Path:
    return config.output_dir / PLANS_SUBDIR / spec.cohort / f'{spec.split}.json'


def load_plan(spec: SegmentationSpec) -> dict:
    path = plan_path(spec)
    if not path.is_file():
        raise FileNotFoundError(f'No fine-tuning plan at {path}; run scc-ft-prepare first')
    return json.loads(path.read_text(encoding='utf-8'))


def catch_tiles_dir() -> Path:
    return isolated(config.study_cache_dir / 'tiles' / catch_tag(config.get('scc.tiling.target_mpp', 0.5)))


def base_run(run_name: str, cohort: str, split: str, fold: int) -> Path:
    return config.base_checkpoint_dir / HP_STUDY / hp_run_name(run_name,
                                                               DEFAULT_CONFIG) / cohort / split / f'fold{fold}'


def check_base(cohort: str, split: str):
    path = study_output(HP_STUDY) / CONFIGS_JSON
    if not path.is_file():
        raise FileNotFoundError(f'No hyperparameter configs at {path}; the base runs come from the {HP_STUDY} study')
    source = json.loads(path.read_text(encoding='utf-8'))['configs'][DEFAULT_CONFIG]
    default = default_hparams()
    if any(source[name] != default[name] for name in HP_NAMES):
        raise ValueError(f'Config {DEFAULT_CONFIG} of the {HP_STUDY} study is no longer the config.yaml default')

    key = lambda plan: sorted((row['slide_key'], row['role'], row['fold']) for row in plan.rows)
    if key(load_split(cohort, split)) != key(load_split(cohort, split, config.base_splits_dir / HP_STUDY)):
        raise ValueError(
            f'{cohort} / {split} is dealt differently in {STUDY} and {HP_STUDY}; the base runs would not match')


def build_plan(spec: SegmentationSpec, folds: int, catch_dir: Optional[Path], epochs: int, lr_scale: float) -> dict:
    base = load_split(spec.cohort, spec.split)
    train_sets = {
        str(fold): draw_train_samples(base, fold, max(K[FROM_TRAIN]), DRAW_SEED) for fold in range(folds)
    }

    cohort = CatchCohort(slides_dir=catch_dir)
    patients = draw_catch_patients(cohort.slides, max(K[FROM_CATCH]), DRAW_SEED)
    rank = {patient: position for position, patient in enumerate(patients)}
    slides = sorted((slide for slide in cohort.slides if slide.sample_id in rank),
                    key=lambda slide: (rank[slide.sample_id], slide.key))

    return {
        'design': DESIGN,
        'cohort': spec.cohort,
        'split': spec.split,
        'folds': folds,
        'draw_seed': DRAW_SEED,
        'k': {origin: list(K[origin]) for origin in ORIGINS},
        'finetune': {'epochs': epochs, 'lr_scale': lr_scale},
        'base': {'study': HP_STUDY, 'config': DEFAULT_CONFIG},
        'train_sets': train_sets,
        'catch_dir': str(cohort.directory),
        'catch_patients': patients,
        'catch_slides': [catch_row(slide) for slide in slides],
    }


def members(plan: dict, origin: str, k: int, fold: int) -> List[str]:
    if origin == FROM_TRAIN:
        return plan['train_sets'][str(fold)][:k]
    return plan['catch_patients'][:k]


def write_arm_splits(plan: dict) -> int:
    cohort, split, folds = plan['cohort'], plan['split'], plan['folds']
    base = load_split(cohort, split)
    written = 0
    for origin in ORIGINS:
        for k in plan['k'][origin]:
            for fold in range(folds):
                picked = members(plan, origin, k, fold)
                chosen = set(picked)
                catch_rows = [row for row in plan['catch_slides'] if row['sample_id'] in chosen]
                for arm in ARMS:
                    name = arm_split_name(split, origin, k, arm, fold)
                    if (isolated(split_dir(cohort, name)) / MANIFEST_JSON).is_file():
                        continue
                    rows = (train_arm_rows(base, fold, picked, arm) if origin == FROM_TRAIN
                            else catch_arm_rows(base, fold, catch_rows, arm))
                    derived = arm_plan(base, name, rows)
                    check_arm(base, derived, fold, origin, arm, picked)
                    write_split(derived, extra={
                        'study_split': split,
                        'origin': origin,
                        'k': k,
                        'arm': arm,
                        'fold_used': fold,
                        'members': picked
                    })
                    written += 1
    return written


def prepare(
        spec: SegmentationSpec,
        base: str,
        folds: int,
        catch_dir: Optional[Path],
        epochs: int,
        lr_scale: float
) -> Path:
    logger.result('Study split', prepare_split(spec.cohort, base, folds))
    check_base(spec.cohort, spec.split)
    path = plan_path(spec)
    if path.is_file():
        logger.warning(f'Plan already at {path}, kept as is')
        plan = load_plan(spec)
    else:
        plan = build_plan(spec, folds, catch_dir, epochs, lr_scale)
        refuse_existing(path, 'The fine-tuning plan').parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')

    for fold, samples in plan['train_sets'].items():
        logger.result(f'Train set fold {fold}', ', '.join(samples))
    logger.result('CATCH patients', ', '.join(plan['catch_patients']))
    logger.result('CATCH slides', len(plan['catch_slides']))
    logger.result('Splits', f'{write_arm_splits(plan)} written')
    return path


def jobs(plan: dict, origins: Sequence[str], ks: Sequence[int], folds: Sequence[int]) -> Iterator[Job]:
    for origin in origins:
        for k in (ks or plan['k'][origin]):
            if k not in plan['k'][origin]:
                raise ValueError(f'k={k} is not in the plan for {origin} ({plan["k"][origin]})')
            for fold in folds:
                for arm in ARMS:
                    yield Job(origin, k, fold, arm, arm_split_name(plan['split'], origin, k, arm, fold))


def run_name(model_name: str) -> str:
    return f'{model_name}/{RUNS}'


def job_spec(spec: SegmentationSpec, job: Job, hp: dict) -> SegmentationSpec:
    extra = None
    if job.origin == FROM_CATCH:
        extra = catch_tiles_dir()
        if not (extra / INDEX_CSV).is_file():
            raise FileNotFoundError(f'No CATCH tiles at {extra}; run scc-ft-tiling first')
    return replace(spec, split=job.split, oversample_foreground=hp['oversample_foreground'], extra_tiles_root=extra)


def init_weights(job: Job, model_name: str, spec: SegmentationSpec, hp: dict) -> Optional[Path]:
    if job.arm == SCRATCH:
        return None
    if job.origin == FROM_TRAIN:
        scratch = replace(job, arm=SCRATCH, split=arm_split_name(spec.split, job.origin, job.k, SCRATCH, job.fold))
        source_spec = job_spec(spec, scratch, hp)
        if not is_trained(run_name(model_name), source_spec, job.fold):
            raise FileNotFoundError(f'{scratch.split} fold {job.fold} is not trained to the end yet')
        return hp_run(run_name(model_name), source_spec, job.fold) / FINAL_CKPT

    source = base_run(model_name, spec.cohort, spec.split, job.fold)
    if not (source / HISTORY_JSON).is_file():
        raise FileNotFoundError(f'The base run {source} is not trained to the end yet ({HP_STUDY}, config 0)')
    return source / FINAL_CKPT


def finetune_overrides(plan: dict, hp: dict) -> dict:
    return {
        f'{MODEL_BLOCK}.num_epochs': plan['finetune']['epochs'],
        f'{MODEL_BLOCK}.optimizer.lr': hp['lr'] * plan['finetune']['lr_scale'],
    }
