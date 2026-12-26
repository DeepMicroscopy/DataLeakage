import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from data.pipelines.scc import SegmentationSpec, fold_loaders, test_loader
from training.checkpoints import LATEST_CKPT
from training.unet import (
    PostprocessingPlan,
    SlidingWindowPredictor,
    UNetPlan,
    apply_postprocessing,
    determine_postprocessing,
    load_fold_networks,
)
from training.unet.metrics import SegmentationAccumulator
from training.unet.trainer import plan_directory, run_directory
from utils.config import config
from utils.logger import logger

MODEL_BLOCK = 'scc_unet'
BEST_CKPT = 'best_model.ckpt'
POSTPROCESSING_FILENAME = 'nnunet_postprocessing.json'
RESULTS_FILENAME = 'nnunet_test_metrics.json'


@dataclass
class InferenceSettings:
    tile_step_size: float = 0.5
    use_gaussian: bool = True
    use_mirroring: bool = True
    amp: bool = False
    device: str = 'cuda'

    @classmethod
    def from_config(cls, **overrides) -> 'InferenceSettings':
        get = lambda key, default: config.get(f'{MODEL_BLOCK}.inference.{key}', default)
        values = dict(
            tile_step_size=get('tile_step_size', 0.5),
            use_gaussian=get('use_gaussian', True),
            use_mirroring=get('use_mirroring', True),
            amp=config.get(f'{MODEL_BLOCK}.amp', False),
            device=config.get(f'{MODEL_BLOCK}.device', 'cuda'),
        )
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)


def fold_checkpoint(
        model_name: str, cohort: str,
        split: str, fold: int,
        prefer_best: bool = True
) -> Path:
    directory = run_directory(model_name, cohort, split, fold)
    candidates = [BEST_CKPT, LATEST_CKPT] if prefer_best else [LATEST_CKPT, BEST_CKPT]
    for name in candidates:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f'No checkpoint for fold {fold} under {directory}.')


def available_folds(model_name: str, cohort: str, split: str, k_folds: int) -> List[int]:
    folds = []
    for fold in range(k_folds):
        try:
            fold_checkpoint(model_name, cohort, split, fold)
            folds.append(fold)
        except FileNotFoundError:
            continue
    return folds


def build_predictor(
        folds: Sequence[int],
        plan: UNetPlan,
        spec: SegmentationSpec,
        model_name: str,
        settings: InferenceSettings,
) -> SlidingWindowPredictor:
    paths = [fold_checkpoint(model_name, spec.cohort, spec.split, fold) for fold in folds]
    networks = load_fold_networks(paths, plan, device=settings.device)
    return SlidingWindowPredictor(
        networks, plan,
        device=settings.device,
        tile_step_size=settings.tile_step_size,
        use_gaussian=settings.use_gaussian,
        use_mirroring=settings.use_mirroring,
        amp=settings.amp,
    )


@torch.inference_mode()
def _predict_loader(
        predictor: SlidingWindowPredictor,
        loader,
        description: str
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    predictions: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for images, masks in tqdm(loader, desc=description):
        for image, mask in zip(images, masks):
            logits = predictor.predict_logits(image)
            predictions.append(logits.argmax(dim=0).cpu().numpy().astype(np.int16))
            targets.append(mask.cpu().numpy().astype(np.int16))
    return predictions, targets


def _accumulate(
        predictions: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        num_classes: int
) -> SegmentationAccumulator:
    from training.unet.metrics import confusion

    accumulator = SegmentationAccumulator(num_classes=num_classes)
    for prediction, target in zip(predictions, targets):
        accumulator.matrix += confusion(
            torch.from_numpy(np.asarray(prediction).ravel()).long(),
            torch.from_numpy(np.asarray(target).ravel()).long(),
            num_classes
        )
    return accumulator


def cross_validate(
        spec: SegmentationSpec,
        plan: UNetPlan,
        model_name: str,
        k_folds: int = 5,
        settings: Optional[InferenceSettings] = None,
) -> Tuple[PostprocessingPlan, Dict[str, float]]:
    settings = settings or InferenceSettings.from_config()
    folds = available_folds(model_name, spec.cohort, spec.split, k_folds)
    if not folds:
        raise FileNotFoundError(
            f'No trained folds under {run_directory(model_name, spec.cohort, spec.split, 0).parent}'
        )

    if len(folds) < k_folds:
        logger.warning(f'Only folds {folds} are trained; the ensemble will be '
                       f'{len(folds)}-way rather than {k_folds}-way')

    all_predictions: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    for fold in folds:
        predictor = build_predictor([fold], plan, spec, model_name, settings)
        fold_data = fold_loaders(spec, fold)
        predictions, targets = _predict_loader(predictor, fold_data.val, f'Fold {fold} out-of-fold')
        all_predictions.extend(predictions)
        all_targets.extend(targets)

    before = _accumulate(all_predictions, all_targets, plan.num_classes).compute()
    logger.section('Out-of-Fold Cross-Validation')
    logger.result('Cases', f'{len(all_predictions):,}')
    logger.result('Mean foreground dice', f"{before['dice']:.4f}")

    logger.section('Selecting Postprocessing')
    postprocessing = determine_postprocessing(all_predictions, all_targets, plan.num_classes)
    logger.print('\n'.join(postprocessing.report()))
    return postprocessing, before


def save_postprocessing(
        plan: PostprocessingPlan,
        model_name: str,
        cohort: str,
        split: str
) -> Path:
    directory = plan_directory(model_name, cohort) / split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / POSTPROCESSING_FILENAME
    path.write_text(json.dumps(plan.to_dict(), indent=2), encoding='utf-8')
    logger.info(f'Saved postprocessing decision to {path}')
    return path


def load_postprocessing(
        model_name: str,
        cohort: str,
        split: str
) -> Optional[PostprocessingPlan]:
    path = plan_directory(model_name, cohort) / split / POSTPROCESSING_FILENAME
    if not path.is_file():
        return None
    return PostprocessingPlan.from_dict(json.loads(path.read_text(encoding='utf-8')))


def predict_test(
        spec: SegmentationSpec,
        plan: UNetPlan,
        model_name: str,
        k_folds: int = 5,
        postprocessing: Optional[PostprocessingPlan] = None,
        settings: Optional[InferenceSettings] = None,
) -> Dict[str, object]:
    settings = settings or InferenceSettings.from_config()
    folds = available_folds(model_name, spec.cohort, spec.split, k_folds)
    if not folds:
        raise FileNotFoundError('No trained folds to ensemble')

    predictor = build_predictor(folds, plan, spec, model_name, settings)
    logger.section('Test Prediction')
    logger.info(f'Ensemble: {predictor.describe()}')

    loader, stats = test_loader(spec)
    logger.info(
        f'Test: {stats["tiles"]:,} tiles | {stats["slides"]} slides | {stats["samples"]} samples | {stats["scanners"]}'
    )

    predictions, targets = _predict_loader(predictor, loader, 'Test ensemble')
    raw = _accumulate(predictions, targets, plan.num_classes)
    results: Dict[str, object] = {
        'folds': folds,
        'split': spec.split,
        'cohort': spec.cohort,
        'inference': {
            'tile_step_size': settings.tile_step_size,
            'use_gaussian': settings.use_gaussian,
            'use_mirroring': settings.use_mirroring,
        },
        'raw': raw.compute(),
        'test_stats': stats,
    }
    logger.section('Test Results (no postprocessing)')
    logger.print('\n'.join(raw.per_class_table()))
    logger.result('Mean foreground dice', f"{results['raw']['dice']:.4f}")

    if postprocessing is not None and postprocessing.enabled:
        cleaned = [
            apply_postprocessing(prediction, postprocessing)
            for prediction in predictions
        ]
        after = _accumulate(cleaned, targets, plan.num_classes)
        results['postprocessed'] = after.compute()
        results['postprocessing'] = postprocessing.to_dict()
        logger.section('Test Results (postprocessed)')
        logger.print('\n'.join(after.per_class_table()))
        logger.result('Mean foreground dice', f"{results['postprocessed']['dice']:.4f}")

    directory = plan_directory(model_name, spec.cohort) / spec.split
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RESULTS_FILENAME
    path.write_text(json.dumps(results, indent=2, default=float), encoding='utf-8')
    logger.info(f'Saved test metrics to {path}')
    return results
