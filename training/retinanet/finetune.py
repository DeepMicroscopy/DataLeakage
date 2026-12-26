import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.pipelines.midog import DetectionSpec, ExtraCases, fold_loaders, test_loader
from preprocessing.midog.finetune import prepare_rois, rois_dir, scanner_cases
from preprocessing.midog.splits import MidogSplitPlan, load_split, read_index
from training.mil_mlp.finetune import (
    BASE, DESIGN, FROM_EXTERNAL, FROM_TRAIN, ORIGINS, PLANS_SUBDIR, TRAINED, TUNED, base_run_name, group_draws,
    set_run_name, slide_sets,
)
from training.mil_mlp.val_absorb import FINAL_CKPT
from training.retinanet.case_pool import collect, detections_dir, pool_path
from training.retinanet.evaluation import BEST_CKPT
from training.retinanet.external import external_index, external_part, load_fold
from training.retinanet.hp_search import default_hparams, hp_overrides, hp_run, is_trained
from training.retinanet.metrics import DEFAULT_RADIUS, counts_at
from training.retinanet.threshold import TEST, VAL
from training.retinanet.trainer import MODEL_BLOCK
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

BASE_SPLIT = 'scanner-wise'
FOLDS = 3
K_GRID = (2, 4, 8)
DRAWS = 5
EPOCHS = 10
LR_SCALE = 0.1


@dataclass(frozen=True)
class Job:
    name: str
    arm: str
    fold: int
    spec: DetectionSpec
    run: Path
    init: Optional[Path] = None

    @property
    def checkpoint(self) -> str:
        return FINAL_CKPT if self.arm == TUNED else BEST_CKPT


def plan_path(cohort: str, split: str) -> Path:
    return isolated(config.output_dir / PLANS_SUBDIR / cohort / f'{split}.json')


def load_plan(cohort: str, split: str) -> dict:
    path = plan_path(cohort, split)
    if not path.is_file():
        raise FileNotFoundError(f'No fine-tuning plan at {path}; run midog-ft-prepare first')
    return json.loads(path.read_text(encoding='utf-8'))


def build_plan(
        cohort: str,
        split: str,
        target: str,
        k_grid: Sequence[int],
        draws: int,
        epochs: int,
        lr_scale: float,
        seed: int
) -> dict:
    base = load_split(cohort, split)
    folds = base.spec.k_folds
    rows = {
        FROM_TRAIN: [base.fold(fold)[0] for fold in range(folds)],
        FROM_EXTERNAL: [read_index(external_index(target))],
    }

    sets = []
    for position, origin in enumerate(ORIGINS):
        pools = [scanner_cases(part) for part in rows[origin]]
        for k in sorted(set(k_grid)):
            sets += slide_sets(pools, origin, folds, [k], draws, np.random.default_rng([seed, position, k]))
    for entry in sets:
        entry['cases'] = [sorted(int(case) for case in cases) for cases in entry['cases']]
        for fold, cases in enumerate(entry['cases']):
            part = rows[entry['origin']][fold if entry['origin'] == FROM_TRAIN else 0]
            if not sum(row['n_mitosis'] for row in part if row['case_id'] in set(cases)):
                raise ValueError(
                    f"Set {entry['origin']} k={entry['k']} draw {entry['draw']} has no mitosis in fold {fold}; "
                    f'draw again with another --config-seed'
                )
    return {
        'design': DESIGN, 'cohort': cohort, 'split': split, 'target_cohort': target, 'folds': folds,
        'draw_seed': seed, 'k_per_scanner': sorted(set(k_grid)), 'epochs': epochs, 'lr_scale': lr_scale,
        'draws': sets,
    }


def external_cases(plan: dict) -> List[int]:
    return sorted({
        case for draw in plan['draws'] if draw['origin'] == FROM_EXTERNAL for cases in draw['cases'] for case in cases
    })


def write_plan(plan: dict) -> Path:
    path = refuse_existing(plan_path(plan['cohort'], plan['split']), 'The fine-tuning plan')
    logger.result('External ROIs read from', prepare_rois(plan['target_cohort'], external_cases(plan)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    return path


def arm_name(run_name: str, origin: str, k: int, draw: int, seed: int, arm: str) -> str:
    return f'{set_run_name(run_name, origin, k, draw, seed)}/{arm}'


def base_jobs(plan: dict, run_name: str, spec: DetectionSpec, seed: int, folds: Sequence[int]) -> List[Job]:
    name = base_run_name(run_name, seed)
    return [Job(name, BASE, fold, spec, hp_run(name, plan['cohort'], plan['split'], fold)) for fold in folds]


def set_jobs(
        plan: dict,
        split_plan: MidogSplitPlan,
        run_name: str,
        spec: DetectionSpec,
        origin: str,
        k: int,
        draw: int,
        seed: int
) -> Iterator[Job]:
    found = [entry for entry in group_draws(plan, origin, k) if entry['draw'] == draw]
    if not found:
        raise ValueError(f'The plan has no set {origin} k={k} draw {draw}')
    run_of = lambda name, fold: hp_run(name, plan['cohort'], plan['split'], fold)
    trained, tuned = (arm_name(run_name, origin, k, draw, seed, arm) for arm in (TRAINED, TUNED))

    for fold, cases in enumerate(found[0]['cases']):
        if origin == FROM_TRAIN:
            everything = {row['case_id'] for row in split_plan.fold(fold)[0]}
            full = replace(spec, train_cases=tuple(sorted(everything - set(cases))))
            alone = replace(spec, train_cases=tuple(cases))
            unseen = run_of(trained, fold)
        else:
            target = plan['target_cohort']
            extra = ExtraCases(target, tuple(cases), external_index(target), rois_dir(target, cases))
            full = replace(spec, extra=extra)
            alone = replace(spec, train_cases=(), extra=extra)
            unseen = run_of(base_run_name(run_name, seed), fold)
        yield Job(trained, TRAINED, fold, full, run_of(trained, fold))
        yield Job(tuned, TUNED, fold, alone, run_of(tuned, fold), init=unseen / BEST_CKPT)


def overrides(plan: dict, arm: str, seed: int) -> dict:
    hp = default_hparams()
    values = {**hp_overrides(hp), 'midog.detector.seed': seed}
    if arm == TUNED:
        values.update({
            f'{MODEL_BLOCK}.num_epochs': plan['epochs'],
            f'{MODEL_BLOCK}.optimizer.lr': hp['lr'] * plan['lr_scale'],
            f'{MODEL_BLOCK}.early_stopping.enabled': False,
            f'{MODEL_BLOCK}.checkpointing.save_best': False,
        })
    return values


def check_base(plan: dict, run_name: str, seed: int):
    runs = [hp_run(base_run_name(run_name, seed), plan['cohort'], plan['split'], fold) for fold in range(plan['folds'])]
    missing = [str(run) for run in runs if not is_trained(run)]
    if missing:
        raise FileNotFoundError(f'Base model(s) not trained to the end: {missing}; run midog-ft-base first')


class Scorer:
    def __init__(self, plan: dict, split_plan: MidogSplitPlan, num_workers: Optional[int], device: Optional[str]):
        self.plan, self.split_plan, self.num_workers = plan, split_plan, num_workers
        self.device = device or config.training_config['device']
        self.amp = config.get(f'{MODEL_BLOCK}.amp', True) and self.device.startswith('cuda')
        self.radius = config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS)
        self.parts = (VAL, TEST, plan['target_cohort'])
        self._loaders: Dict[str, DataLoader] = {}

    def loader(self, part: str, fold: int) -> DataLoader:
        key = f'{part}{fold}' if part == VAL else part
        if key not in self._loaders:
            spec = DetectionSpec.from_config(
                cohort=self.plan['cohort'], split=self.plan['split'], num_workers=self.num_workers,
                persistent_workers=False
            )
            if part == VAL:
                self._loaders[key] = fold_loaders(spec, fold, self.split_plan).val
            elif part == TEST:
                self._loaders[key] = test_loader(spec, self.split_plan)[0]
            else:
                self._loaders[key] = external_part(part, self.num_workers)[0]
        return self._loaders[key]

    def predict(self, job: Job) -> List[Path]:
        out_dir = detections_dir(self.plan['cohort'], job.name, self.plan['split'])
        todo = [part for part in self.parts if not pool_path(out_dir, job.fold, part).exists()]
        if not todo:
            return []
        out_dir.mkdir(parents=True, exist_ok=True)
        model, threshold = load_fold(job.run, self.device, job.checkpoint)
        written = []
        for part in todo:
            pool = collect(model, self.loader(part, job.fold), self.device, self.amp, self.radius, threshold)
            written.append(pool.save(pool_path(out_dir, job.fold, part)))
            f1 = counts_at(pool.detections(), threshold)['f1']
            logger.result(
                f'{job.arm} fold {job.fold} {part}',
                f'F1 {f1:.4f} at the validation threshold {threshold:.2f} ({len(pool.cases)} cases)', width=40
            )
        return written


def keep_weights_only(job: Job):
    path = isolated(job.run / job.checkpoint)
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state.pop('optimizer_state_dict', None) is not None:
        partial = path.with_suffix('.partial')
        torch.save(state, partial)
        partial.replace(path)
    for stored in job.run.glob('*.ckpt'):
        if stored.name != job.checkpoint:
            stored.unlink()
