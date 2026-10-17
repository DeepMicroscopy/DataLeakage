from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.pipelines.scc import SegmentationSpec, fold_loaders
from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES
from preprocessing.scc.fingerprint import DatasetFingerprint, extract_fingerprint
from training.checkpoints import EPOCH_CKPT, LATEST_CKPT, CheckpointPolicy
from training.unet import (
    PlannerConfig,
    UNetPlan,
    build_loss,
    build_unet,
    plan_experiment,
    plan_report,
)
from training.unet.metrics import SegmentationAccumulator, class_key
from training.trainer import Trainer
from training.utils import (
    NNUNET_MOMENTUM,
    create_optimizer,
    create_scheduler,
    load_hyperparams,
    save_hyperparams,
)
from utils.config import config
from utils.logger import logger

MODEL_BLOCK = 'scc_unet'
HISTORY_KEYS = ('dice', 'iou', 'pixel_acc', 'ema_fg_dice')
EMA_ALPHA = 0.9
MONITOR = 'ema_fg_dice'


def checkpoint_policy() -> CheckpointPolicy:
    get = lambda key, default: config.get(f'{MODEL_BLOCK}.checkpointing.{key}', default)
    return CheckpointPolicy(
        monitor=get('monitor', MONITOR),
        mode=get('mode', 'max'),
        save_best=get('save_best', True),
        save_last=get('save_last', True),
        save_interval=get('save_interval', 50),
        keep_last_n=get('keep_last_n', 2),
    )


def planner_config(**overrides) -> PlannerConfig:
    get = lambda key, default: config.get(f'{MODEL_BLOCK}.planner.{key}', default)
    values = dict(
        vram_target_gb=get('vram_target_gb', 8.0),
        base_num_features=get('base_num_features', 32),
        max_features=get('max_features', 512),
        deep_supervision=get('deep_supervision', True),
        dropout=get('dropout', 0.0),
        batch_size_override=get('batch_size_override', 0) or 0,
        patch_size_override=tuple(get('patch_size_override', ()) or ()),
    )
    values.update({key: value for key, value in overrides.items() if value is not None})
    return PlannerConfig(**values)


def run_directory(model_name: str, cohort: str, split: str, fold: int) -> Path:
    return config.checkpoint_dir / model_name / cohort / split / f'fold{fold}'


def plan_directory(model_name: str, cohort: str) -> Path:
    return config.checkpoint_dir / model_name / cohort


def build_plan(
        spec: SegmentationSpec,
        model_name: str,
        settings: Optional[PlannerConfig] = None,
        force: bool = False,
        sample_intensities: bool = True,
) -> Tuple[UNetPlan, DatasetFingerprint]:
    directory = plan_directory(model_name, spec.cohort)
    if not force:
        try:
            plan = UNetPlan.load(directory)
            fingerprint = DatasetFingerprint.load(directory)
            logger.info(f'Reusing plan from {directory}')
            if settings and settings.batch_size_override and settings.batch_size_override != plan.batch_size:
                logger.warning(
                    f'Cached plan uses batch size {plan.batch_size}, not the requested '
                    f'{settings.batch_size_override}. Pass --replan to plan again.')
            return plan, fingerprint
        except FileNotFoundError:
            pass

    logger.section('Extracting Dataset Fingerprint')
    fingerprint = extract_fingerprint(
        spec.tiles_dir,
        cohort=spec.cohort,
        target_mpp=config.get('scc.tiling.target_mpp', 0.5),
        sample_intensities=sample_intensities,
        seed=spec.seed,
    )
    logger.print('\n'.join(fingerprint.report()))

    logger.section('Planning Experiment')
    plan = plan_experiment(fingerprint, settings or planner_config())
    logger.print('\n'.join(plan_report(plan)))

    fingerprint.save(directory)
    path = plan.save(directory)
    logger.info(f'Saved plan to {path}')
    return plan, fingerprint


class UNetTrainer(Trainer):
    def __init__(
            self,
            model: nn.Module,
            train_loader: DataLoader,
            val_loader: DataLoader,
            optimizer: optim.Optimizer,
            scheduler: Any,
            device: str,
            checkpoint_dir: Path,
            model_name: str,
            log_interval: int,
            save_interval: int,
            early_stopping_patience: int,
            early_stopping_warmup: int,
            early_stopping_enabled: bool,
            gradient_clip_max_norm: float,
            max_consecutive_nan_batches: int,
            split: str,
            fold: int,
            fold_stats: Dict[str, Any],
            plan: UNetPlan,
            class_weights: Optional[torch.Tensor] = None,
            weight_ce: float = 1.0,
            weight_dice: float = 1.0,
            batch_dice: bool = True,
            policy: Optional[CheckpointPolicy] = None,
            amp: bool = False,
    ):
        self.split = split
        self.fold = fold
        self.fold_stats = fold_stats
        self.plan = plan
        self.policy = policy or checkpoint_policy()
        self.best_monitor = self.policy.worst
        self.ema_fg_dice: Optional[float] = None
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.batch_dice = batch_dice
        self.amp = amp and device.startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)

        self.class_weights = (class_weights.to(device) if class_weights is not None else None)
        self.criterion = build_loss(
            plan, class_weights=self.class_weights,
            weight_ce=weight_ce, weight_dice=weight_dice,
            batch_dice=batch_dice
        ).to(device)

        super().__init__(
            model=model, train_loader=train_loader, val_loader=val_loader,
            optimizer=optimizer, scheduler=scheduler, device=device,
            checkpoint_dir=checkpoint_dir, model_name=model_name,
            log_interval=log_interval, save_interval=save_interval,
            early_stopping_patience=early_stopping_patience,
            early_stopping_warmup=early_stopping_warmup,
            early_stopping_enabled=early_stopping_enabled,
            gradient_clip_max_norm=gradient_clip_max_norm,
            max_consecutive_nan_batches=max_consecutive_nan_batches,
        )

    def _get_training_name(self) -> str:
        return f'{self.plan.describe()} | {self.split} fold {self.fold}'

    def _class_history_keys(self) -> tuple:
        return tuple(f'val_dice_{class_key(name)}'
                     for index, name in INDEX_NAMES.items() if index != BACKGROUND)

    def _init_history(self) -> dict:
        history = {'train_loss': [], 'val_loss': [], 'learning_rate': []}
        history.update({f'val_{key}': [] for key in HISTORY_KEYS})
        history.update({key: [] for key in self._class_history_keys()})
        return history

    def _log_extra_config(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        logger.info(f'Parameters: {total:,} total / {trainable:,} trainable')
        logger.print('\n'.join(plan_report(self.plan)))
        logger.info(f'Loss: {self.weight_ce:g} x CE + {self.weight_dice:g} x soft Dice '
                    f'({"batch" if self.batch_dice else "per-sample"} dice, background '
                    f'excluded) | AMP: {self.amp}')
        if self.plan.deep_supervision:
            from training.unet.loss import deep_supervision_weights
            weights = deep_supervision_weights(len(self.plan.deep_supervision_scales))
            logger.info('Deep supervision weights: ' + ', '.join(f'{w:.3f}' for w in weights))

        sampler = getattr(self.train_loader, 'sampler', None)
        if hasattr(sampler, 'describe'):
            logger.info(f'Sampling: {sampler.describe()}')

        logger.info(f'Monitor: {self.policy.monitor} ({self.policy.mode}) | '
                    f'grad clip {self.gradient_clip_max_norm:g}')

        if self.class_weights is not None:
            values = ', '.join(f'{w:.2f}' for w in self.class_weights.tolist())
            logger.warning(f'Class weights active [{values}] -- nnU-Net leaves the '
                           f'loss unweighted and answers imbalance by oversampling')
        for name in ('train', 'val'):
            stats = self.fold_stats[name]
            logger.info(
                f'{name:>5}: {stats["tiles"]:,} tiles | {stats["slides"]} slides | '
                f'{stats["samples"]} samples | {stats["scanners"]}'
            )

    def _set_epoch(self, epoch: int):
        for target in (self.train_loader.dataset, self.train_loader.sampler):
            if hasattr(target, 'set_epoch'):
                target.set_epoch(epoch)

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        self.model.deep_supervision = self.plan.deep_supervision
        self._set_epoch(self.current_epoch)

        total, batches, consecutive_nan = 0.0, 0, 0
        bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}')

        for index, (images, masks) in enumerate(bar):
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            if torch.isnan(loss) or torch.isinf(loss):
                consecutive_nan = self._nan_batch(f'Loss is {loss.item()}', consecutive_nan)
                continue

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(),
                                                 max_norm=self.gradient_clip_max_norm)

            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.update()
                consecutive_nan = self._nan_batch(f'Gradient norm is {grad_norm}', consecutive_nan)
                continue

            consecutive_nan = 0
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.global_step += 1

            total += loss.item()
            batches += 1
            if index % self.log_interval == 0:
                bar.set_postfix({'loss': f'{loss.item():.3f}'})

        if not batches:
            raise RuntimeError('No valid batches in epoch. Check the tiles and the split.')
        return {'loss': total / batches}

    def _nan_batch(self, message: str, consecutive: int) -> int:
        consecutive += 1
        logger.warning(f'{message}, skipping batch')
        self._log_to_file(f'WARNING: {message} at step {self.global_step}')
        if consecutive >= self.max_consecutive_nan_batches:
            raise RuntimeError(f'Too many consecutive NaN batches ({consecutive}). '
                               f'Training unstable.')
        return consecutive

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Pseudo Dice on the validation patches.

        nnU-Net calls this "pseudo" because it is measured on patches at training
        resolution with a plain forward pass -- no sliding window, no test-time
        augmentation, no fold ensemble. It is a model-selection signal, not the
        number that goes in a results table; ``scc-predict`` produces that one.
        """
        self.model.eval()
        self.model.deep_supervision = self.plan.deep_supervision
        accumulator = SegmentationAccumulator(num_classes=self.plan.num_classes)

        for images, masks in tqdm(self.val_loader, desc='Validation'):
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, masks)

            full_resolution = logits[0] if isinstance(logits, (list, tuple)) else logits
            accumulator.add_loss(loss.item())
            accumulator.update(full_resolution.float(), masks)

        self.last_accumulator = accumulator
        metrics = accumulator.compute()

        fg_dice = metrics['dice']
        if not np.isnan(fg_dice):
            self.ema_fg_dice = (fg_dice if self.ema_fg_dice is None
                                else EMA_ALPHA * self.ema_fg_dice + (1 - EMA_ALPHA) * fg_dice)
        metrics['ema_fg_dice'] = (self.ema_fg_dice if self.ema_fg_dice is not None
                                  else float('nan'))
        return metrics

    def _monitored(self, val_metrics: Dict[str, float]) -> float:
        if self.policy.monitor not in val_metrics:
            raise KeyError(f'Monitor {self.policy.monitor!r} is not among the validation '
                           f'metrics {sorted(val_metrics)}')
        return val_metrics[self.policy.monitor]

    def _is_best(self, val_metrics: Dict[str, float]) -> bool:
        value = self._monitored(val_metrics)
        if np.isnan(value):
            return False
        return self.policy.is_better(value, self.best_monitor)

    def _update_best_metrics(self, val_metrics: Dict[str, float]):
        self.best_val_loss = val_metrics['loss']
        self.best_monitor = self._monitored(val_metrics)

    def _get_scheduler_metric(self, val_metrics: Dict[str, float]) -> float:
        return self.policy.as_loss(self._monitored(val_metrics))

    def _get_best_metric_display(self) -> Tuple[str, str]:
        return (f'Best Val {self.policy.monitor}', f'{self.best_monitor:.4f}')

    def _get_checkpoint_config(self) -> dict:
        return {
            'split': self.split,
            'fold': self.fold,
            'weight_ce': self.weight_ce,
            'weight_dice': self.weight_dice,
            'batch_dice': self.batch_dice,
            'plan': self.plan.to_dict(),
            'checkpointing': self.policy.__dict__,
        }

    def _get_extra_checkpoint_state(self) -> dict:
        return {'best_monitor': self.best_monitor,
                'ema_fg_dice': self.ema_fg_dice,
                'fold_stats': self.fold_stats}

    def _restore_extra_state(self, checkpoint: dict):
        self.best_monitor = checkpoint.get('best_monitor', self.policy.worst)
        self.ema_fg_dice = checkpoint.get('ema_fg_dice')

    def _save_checkpoints(self, epoch: int, is_best: bool):
        if self.policy.save_interval and (epoch + 1) % self.policy.save_interval == 0:
            name = EPOCH_CKPT.format(epoch + 1)
            self.save_checkpoint(name)
            self._log_to_file(f'Checkpoint saved: {name}')
            self._prune_epoch_checkpoints()

        if self.policy.save_last or (is_best and self.policy.save_best):
            self.save_checkpoint(LATEST_CKPT, is_best=is_best and self.policy.save_best)

        if is_best:
            self._log_to_file(f'New best model at epoch {epoch + 1}')

    def _prune_epoch_checkpoints(self):
        if not self.policy.keep_last_n:
            return
        snapshots = sorted(self.checkpoint_dir.glob('epoch_*.ckpt'),
                           key=lambda path: int(path.stem.split('_')[1]))
        for stale in snapshots[:-self.policy.keep_last_n]:
            stale.unlink(missing_ok=True)
            self._log_to_file(f'Pruned checkpoint: {stale.name}')

    def _record_metrics(self, train_metrics: Dict[str, float],
                        val_metrics: Dict[str, float], current_lr: float):
        self.history['train_loss'].append(train_metrics['loss'])
        self.history['val_loss'].append(val_metrics['loss'])
        for key in HISTORY_KEYS:
            self.history.setdefault(f'val_{key}', []).append(
                val_metrics.get(key, float('nan')))
        # A run resumed from before per-class dice was recorded carries a history without
        # these keys; pad so every class list stays indexable by epoch alongside val_loss.
        epochs = len(self.history['val_loss'])
        for key in self._class_history_keys():
            values = self.history.setdefault(key, [])
            values.extend([float('nan')] * (epochs - 1 - len(values)))
            values.append(val_metrics.get(key[4:], float('nan')))
        self.history['learning_rate'].append(current_lr)

    def _log_epoch_results(self, epoch: int, total_epochs: int, epoch_time: float,
                           train_metrics: Dict[str, float], val_metrics: Dict[str, float],
                           current_lr: float):
        logger.section(f'Epoch {epoch + 1}/{total_epochs} ({epoch_time:.1f}s)')
        logger.result('Train loss', f"{train_metrics['loss']:.4f}")
        logger.result('Val loss', f"{val_metrics['loss']:.4f}")
        logger.result('Pseudo dice / iou / pixel acc',
                      f"{val_metrics['dice']:.4f} / {val_metrics['iou']:.4f} / "
                      f"{val_metrics['pixel_acc']:.4f}")
        logger.result('EMA pseudo dice', f"{val_metrics['ema_fg_dice']:.4f}")
        logger.result('Classes scored', f"{val_metrics['classes_seen']} of "
                                        f'{self.plan.num_classes - 1}')
        logger.result(f'Best val {self.policy.monitor}', f'{self.best_monitor:.4f}')
        logger.result('LR', f'{current_lr:.2e}')

        if getattr(self, 'last_accumulator', None) is not None:
            logger.print('\n'.join(self.last_accumulator.per_class_table()))

        self._log_to_file(
            f'Epoch {epoch + 1}/{total_epochs} | Time: {epoch_time:.1f}s | '
            f"Train Loss: {train_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Pseudo Dice: {val_metrics['dice']:.4f} | "
            f"EMA: {val_metrics['ema_fg_dice']:.4f} | "
            f"Val IoU: {val_metrics['iou']:.4f} | "
            f"Val PixAcc: {val_metrics['pixel_acc']:.4f} | "
            f'Best {self.policy.monitor}: {self.best_monitor:.4f} | LR: {current_lr:.2e}')


def train_scc_segmenter(
        num_epochs: int,
        learning_rate: float,
        weight_decay: float,
        optimizer_type: str,
        scheduler_type: str,
        scheduler_factor: float,
        scheduler_patience: int,
        min_lr: float,
        gradient_clip_max_norm: float,
        early_stopping_patience: int,
        early_stopping_warmup: int,
        early_stopping_enabled: bool,
        max_consecutive_nan_batches: int,
        log_interval: int,
        save_interval: int,
        model_name: str,
        device: str,
        resume_from: Optional[str] = None,
        split: Optional[str] = None,
        fold: int = 0,
        spec: Optional[SegmentationSpec] = None,
        plan: Optional[UNetPlan] = None,
        replan: bool = False,
) -> Dict[str, Any]:
    spec = spec or SegmentationSpec.from_config(split=split)
    if plan is None:
        plan, _ = build_plan(spec, model_name, force=replan)
    # The plan owns patch size and batch size; the loaders must not contradict it.
    spec = spec.with_plan(plan)

    policy = checkpoint_policy()
    checkpoint_dir = run_directory(model_name, spec.cohort, spec.split, fold)

    resume_ckpt: Optional[Path] = None
    if resume_from:
        resume_path = Path(resume_from)
        hp_dir = resume_path.parent if resume_path.is_file() else resume_path
        resume_ckpt = resume_path if resume_path.is_file() else hp_dir / LATEST_CKPT
        if not resume_ckpt.is_file():
            raise FileNotFoundError(f'Nothing to resume from: {resume_ckpt} does not exist')
        saved = load_hyperparams(hp_dir)
        if saved:
            logger.section('Loading Hyperparameters from Checkpoint')
            num_epochs = saved.get('num_epochs', num_epochs)
            learning_rate = saved.get('learning_rate', learning_rate)
            weight_decay = saved.get('weight_decay', weight_decay)
            optimizer_type = saved.get('optimizer_type', optimizer_type)
            scheduler_type = saved.get('scheduler_type', scheduler_type)
            min_lr = saved.get('min_lr', min_lr)
            if saved.get('plan'):
                plan = UNetPlan.from_dict(saved['plan'])
                spec = spec.with_plan(plan)

    if not torch.cuda.is_available() and device.startswith('cuda'):
        logger.warning('CUDA is not available, falling back to CPU')
        device = 'cpu'

    if device.startswith('cuda'):
        # Every step feeds the same (batch, 3, *patch_size) shape, so let cuDNN
        # benchmark the convolution algorithms once and reuse the winner.
        torch.backends.cudnn.benchmark = True

    fold_data = fold_loaders(spec, fold)
    model = build_unet(plan)
    momentum = config.get(f'{MODEL_BLOCK}.optimizer.momentum', NNUNET_MOMENTUM)
    optimizer = create_optimizer(model, optimizer_type, learning_rate, weight_decay,
                                 momentum=momentum)
    scheduler = create_scheduler(optimizer, scheduler_type, num_epochs,
                                 scheduler_factor, scheduler_patience, min_lr)

    trainer = UNetTrainer(
        model=model,
        train_loader=fold_data.train,
        val_loader=fold_data.val,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=checkpoint_dir,
        model_name=model_name,
        log_interval=log_interval,
        save_interval=save_interval,
        early_stopping_patience=early_stopping_patience,
        early_stopping_warmup=early_stopping_warmup,
        early_stopping_enabled=early_stopping_enabled,
        gradient_clip_max_norm=gradient_clip_max_norm,
        max_consecutive_nan_batches=max_consecutive_nan_batches,
        split=spec.split,
        fold=fold,
        fold_stats={'train': fold_data.train_stats, 'val': fold_data.val_stats},
        plan=plan,
        class_weights=(fold_data.class_weights
                       if config.get(f'{MODEL_BLOCK}.class_weighting', False) else None),
        weight_ce=config.get(f'{MODEL_BLOCK}.loss.weight_ce', 1.0),
        weight_dice=config.get(f'{MODEL_BLOCK}.loss.weight_dice', 1.0),
        batch_dice=config.get(f'{MODEL_BLOCK}.loss.batch_dice', True),
        policy=policy,
        amp=config.get(f'{MODEL_BLOCK}.amp', False),
    )

    save_hyperparams(checkpoint_dir, {
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'optimizer_type': optimizer_type,
        'momentum': momentum,
        'scheduler_type': scheduler_type,
        'min_lr': min_lr,
        'gradient_clip_max_norm': gradient_clip_max_norm,
        'iterations_per_epoch': spec.iterations_per_epoch,
        'oversample_foreground': spec.oversample_foreground,
        'split': spec.split,
        'fold': fold,
        'cohort': spec.cohort,
        'plan': plan.to_dict(),
    })

    return trainer.train(num_epochs=num_epochs, resume_from=resume_ckpt)


def train_all_folds(k_folds: int, **kwargs) -> Dict[int, Dict[str, Any]]:
    """Train every fold of the cross-validation, which is what the ensemble needs."""
    histories = {}
    for fold in range(k_folds):
        logger.section(f'Fold {fold} of {k_folds}')
        histories[fold] = train_scc_segmenter(fold=fold, **kwargs)
    return histories
