import json
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from tqdm import tqdm

from data.pipelines.scc import OVERSAMPLE_FOREGROUND, SegmentationSpec, fold_loaders, test_loader
from preprocessing.scc.augmented import refold_name, refolded
from preprocessing.scc.splits import MANIFEST_JSON, load_split, split_dir, write_split
from training.results import HISTORY_JSON, reports_dir
from training.unet.inference import SlidingWindowPredictor, load_fold_networks
from training.unet.metrics import confusion
from training.unet.model import UNetPlan
from training.unet.predict import InferenceSettings, fold_checkpoint
from training.unet.trainer import MODEL_BLOCK, run_directory
from training.utils import NNUNET_INITIAL_LR, NNUNET_MOMENTUM, NNUNET_WEIGHT_DECAY
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

CONFIGS_JSON = 'scc_hp_configs.json'
RUNS = 'hp'

LR_RANGE = (1e-3, 3e-2)
WD_RANGE = (1e-6, 1e-3)

HP_GRID = {
    'momentum': [0.9, 0.95, 0.99],
    'scheduler': ['poly', 'cosine'],
    'weight_ce': [0.5, 1.0, 2.0],
    'batch_dice': [True, False],
    'oversample_foreground': [0.0, 0.33, 0.66],
    'dropout': [0.0, 0.1, 0.2],
}
HP_NAMES = ('lr', 'weight_decay', *HP_GRID)


def default_hparams() -> dict:
    get = config.get
    return {
        'lr': get(f'{MODEL_BLOCK}.optimizer.lr', NNUNET_INITIAL_LR),
        'weight_decay': get(f'{MODEL_BLOCK}.optimizer.weight_decay', NNUNET_WEIGHT_DECAY),
        'momentum': get(f'{MODEL_BLOCK}.optimizer.momentum', NNUNET_MOMENTUM),
        'scheduler': get(f'{MODEL_BLOCK}.scheduler.type', 'poly'),
        'weight_ce': get(f'{MODEL_BLOCK}.loss.weight_ce', 1.0),
        'batch_dice': get(f'{MODEL_BLOCK}.loss.batch_dice', True),
        'oversample_foreground': get('scc.segmenter.data.oversample_foreground', OVERSAMPLE_FOREGROUND),
        'dropout': get(f'{MODEL_BLOCK}.planner.dropout', 0.0),
    }


def sample_configs(n: int, seed: int) -> List[dict]:
    rng = np.random.default_rng(seed)
    log_uniform = lambda low, high: float(f'{10 ** rng.uniform(np.log10(low), np.log10(high)):.3g}')

    configs = [default_hparams()]
    for _ in range(n - 1):
        hp = {'lr': log_uniform(*LR_RANGE), 'weight_decay': log_uniform(*WD_RANGE)}
        hp.update({name: values[rng.integers(len(values))] for name, values in HP_GRID.items()})
        configs.append(hp)
    return configs


def configs_path() -> Path:
    return config.output_dir / CONFIGS_JSON


def write_configs(configs: List[dict], meta: dict) -> Path:
    path = refuse_existing(configs_path(), 'The nnU-Net configuration list')
    payload = {**meta, 'configs': [{'id': index, **hp} for index, hp in enumerate(configs)]}
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return path


def load_configs() -> List[dict]:
    path = configs_path()
    if not path.is_file():
        raise FileNotFoundError(f'No configurations at {path}; run scc-hp-configs first')
    return json.loads(path.read_text(encoding='utf-8'))['configs']


def hp_overrides(hp: dict) -> dict:
    return {
        f'{MODEL_BLOCK}.optimizer.lr': hp['lr'],
        f'{MODEL_BLOCK}.optimizer.weight_decay': hp['weight_decay'],
        f'{MODEL_BLOCK}.optimizer.momentum': hp['momentum'],
        f'{MODEL_BLOCK}.scheduler.type': hp['scheduler'],
        f'{MODEL_BLOCK}.loss.weight_ce': hp['weight_ce'],
        f'{MODEL_BLOCK}.loss.batch_dice': hp['batch_dice'],
        f'{MODEL_BLOCK}.checkpointing.save_interval': 0,
    }


def hp_plan(plan: UNetPlan, hp: dict) -> UNetPlan:
    return replace(plan, dropout=float(hp['dropout']))


def hp_run_name(run_name: str, config_id: int) -> str:
    return f'{run_name}/{RUNS}/c{config_id:03d}'


def hp_run(name: str, spec: SegmentationSpec, fold: int) -> Path:
    return isolated(run_directory(name, spec.cohort, spec.split, fold))


def is_trained(name: str, spec: SegmentationSpec, fold: int) -> bool:
    return (hp_run(name, spec, fold) / HISTORY_JSON).is_file()


def best_checkpoints(name: str, spec: SegmentationSpec, folds: int) -> List[Path]:
    return [fold_checkpoint(name, spec.cohort, spec.split, fold) for fold in range(folds)]


def study_split(split: str, folds: Optional[int]) -> str:
    return refold_name(split, folds) if folds else split


def prepare_split(cohort: str, split: str, folds: Optional[int]) -> Path:
    source = config.base_splits_dir / cohort / split
    plan = load_split(cohort, split, config.base_splits_dir)
    if folds:
        plan = refolded(plan, folds)

    directory = isolated(split_dir(plan.cohort_name, plan.spec.name))
    if (directory / MANIFEST_JSON).is_file():
        logger.warning(f'{cohort} / {plan.spec.name}: already in the study at {directory}, kept as is')
        return directory
    return write_split(plan, extra={'copied_from': str(source)})


def predictions_dir(spec: SegmentationSpec) -> Path:
    return reports_dir(cohort=spec.cohort) / spec.split / RUNS


def predictions_path(spec: SegmentationSpec, config_id: int) -> Path:
    return isolated(predictions_dir(spec) / f'c{config_id:03d}.npz')


def _matrix(logits: torch.Tensor, mask: torch.Tensor, num_classes: int) -> np.ndarray:
    return confusion(logits.argmax(dim=0).flatten().cpu(), mask.flatten().cpu(), num_classes).numpy()


def _save(path: Path, **arrays) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.stem}.partial.npz')
    np.savez_compressed(partial, **arrays)
    partial.replace(path)
    return path


@torch.inference_mode()
def write_predictions(
        spec: SegmentationSpec,
        plan: UNetPlan,
        checkpoints: Sequence[Path],
        path: Path,
        settings: InferenceSettings
) -> Path:
    folds = len(checkpoints)
    predictors = [
        SlidingWindowPredictor(
            [network], plan,
            device=settings.device,
            tile_step_size=settings.tile_step_size,
            use_gaussian=settings.use_gaussian,
            use_mirroring=settings.use_mirroring,
            amp=settings.amp,
        )
        for network in load_fold_networks(checkpoints, plan, device=settings.device)
    ]
    classes = plan.num_classes

    val = np.zeros((folds, classes, classes), dtype=np.int64)
    for fold, predictor in enumerate(predictors):
        for images, masks in tqdm(fold_loaders(spec, fold).val, desc=f'Fold {fold} out-of-fold'):
            for image, mask in zip(images, masks):
                val[fold] += _matrix(predictor.predict_logits(image), mask, classes)

    loader, _ = test_loader(spec)
    tiles = loader.dataset.tiles
    samples = sorted({tile['sample_id'] for tile in tiles})
    row_of = {sample: row for row, sample in enumerate(samples)}

    test_folds = np.zeros((folds, len(samples), classes, classes), dtype=np.int64)
    test = np.zeros((len(samples), classes, classes), dtype=np.int64)
    position = 0
    for images, masks in tqdm(loader, desc='Test'):
        for image, mask in zip(images, masks):
            row = row_of[tiles[position]['sample_id']]
            position += 1
            logits = [predictor.predict_logits(image) for predictor in predictors]
            for fold, fold_logits in enumerate(logits):
                test_folds[fold, row] += _matrix(fold_logits, mask, classes)
            test[row] += _matrix(torch.stack(logits).mean(dim=0), mask, classes)

    return _save(
        path,
        val_confusion=val,
        test_samples=np.array(samples),
        test_fold_confusion=test_folds,
        test_confusion=test,
    )
