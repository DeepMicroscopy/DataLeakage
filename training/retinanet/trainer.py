from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.pipelines.midog import DetectionSpec, fold_loaders
from training.retinanet.metrics import DEFAULT_RADIUS, DetectionAccumulator
from training.checkpoints import EPOCH_CKPT, LATEST_CKPT, CheckpointPolicy
from training.retinanet import RetinaNetSpec, build_retinanet
from training.trainer import Trainer
from training.utils import create_optimizer, create_scheduler, load_hyperparams, save_hyperparams
from utils.config import config
from utils.logger import logger

MODEL_BLOCK = 'midog_retinanet'
HISTORY_KEYS = ('f1', 'precision', 'recall', 'ap', 'best_f1', 'best_threshold')


def checkpoint_policy() -> CheckpointPolicy:
    get = lambda key, default: config.get(f'{MODEL_BLOCK}.checkpointing.{key}', default)
    return CheckpointPolicy(
        monitor=get('monitor', 'f1'),
        mode=get('mode', 'max'),
        save_best=get('save_best', True),
        save_last=get('save_last', True),
        save_interval=get('save_interval', 1),
        keep_last_n=get('keep_last_n', 3),
    )


def run_directory(model_name: str, cohort: str, split: str, fold: int) -> Path:
    return config.checkpoint_dir / model_name / cohort / split / f'fold{fold}'


class RetinaNetTrainer(Trainer):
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
            model_spec: RetinaNetSpec,
            policy: Optional[CheckpointPolicy] = None,
            match_radius: float = DEFAULT_RADIUS,
            amp: bool = False,
    ):
        self.split = split
        self.fold = fold
        self.fold_stats = fold_stats
        self.model_spec = model_spec
        self.policy = policy or checkpoint_policy()
        self.best_monitor = self.policy.worst
        self.match_radius = match_radius
        self.amp = amp and device.startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)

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
        return f'RetinaNet ResNet18 | {self.split} fold {self.fold}'

    def _init_history(self) -> dict:
        history = {'train_loss': [], 'val_loss': [], 'learning_rate': []}
        history.update({f'val_{key}': [] for key in HISTORY_KEYS})
        return history

    def _log_extra_config(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f'Parameters: {total:,} total / {trainable:,} trainable')
        logger.info(f'Match radius: {self.match_radius:.0f} px | AMP: {self.amp}')
        logger.info(f'Monitor: {self.policy.monitor} ({self.policy.mode})')
        for name in ('train', 'val'):
            stats = self.fold_stats[name]
            logger.info(
                f'{name:>5}: {stats["patches"]:,} patches | {stats["cases"]} cases | '
                f'{stats["mitoses"]} mitoses | {stats["positive_patches"]:,} positive | '
                f'{stats["scanners"]}'
            )

    def _to_device(self, images, targets):
        images = [image.to(self.device, non_blocking=True) for image in images]
        moved = [{'boxes': target['boxes'].to(self.device, non_blocking=True),
                  'labels': target['labels'].to(self.device, non_blocking=True)}
                 for target in targets]
        return images, moved

    def _set_epoch(self, epoch: int):
        for loader in (self.train_loader,):
            if hasattr(loader.dataset, 'set_epoch'):
                loader.dataset.set_epoch(epoch)
            if loader.sampler is not None and hasattr(loader.sampler, 'set_epoch'):
                loader.sampler.set_epoch(epoch)

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        self._set_epoch(self.current_epoch)

        total, batches, consecutive_nan = 0.0, 0, 0
        bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}')

        for index, (images, targets) in enumerate(bar):
            images, targets = self._to_device(images, targets)

            with torch.amp.autocast('cuda', enabled=self.amp):
                losses = self.model(images, targets)
                loss = sum(losses.values())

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
                consecutive_nan = self._nan_batch(f'Gradient norm is {grad_norm}', consecutive_nan)
                continue

            consecutive_nan = 0
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.global_step += 1

            total += loss.item()
            batches += 1
            if index % self.log_interval == 0:
                bar.set_postfix({key: f'{value.item():.3f}' for key, value in losses.items()})

        if not batches:
            raise RuntimeError('No valid batches in epoch. Check the patches and the split.')
        return {'loss': total / batches}

    def _nan_batch(self, message: str, consecutive: int) -> int:
        consecutive += 1
        logger.warning(f'{message}, skipping batch')
        self._log_to_file(f'WARNING: {message} at step {self.global_step}')
        if consecutive >= self.max_consecutive_nan_batches:
            raise RuntimeError(f'Too many consecutive NaN batches ({consecutive}). Training unstable.')
        return consecutive

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        accumulator = DetectionAccumulator(radius=self.match_radius)

        for images, targets in tqdm(self.val_loader, desc='Validation'):
            device_images, device_targets = self._to_device(images, targets)

            self.model.train()
            with torch.amp.autocast('cuda', enabled=self.amp):
                losses = self.model(device_images, device_targets)
            accumulator.add_loss(sum(losses.values()).item())

            self.model.eval()
            with torch.amp.autocast('cuda', enabled=self.amp):
                predictions = self.model(device_images)
            accumulator.update(predictions, targets)

        return accumulator.compute()

    def _monitored(self, val_metrics: Dict[str, float]) -> float:
        if self.policy.monitor not in val_metrics:
            raise KeyError(f'Monitor {self.policy.monitor!r} is not among the validation '
                           f'metrics {sorted(val_metrics)}')
        return val_metrics[self.policy.monitor]

    def _is_best(self, val_metrics: Dict[str, float]) -> bool:
        return self.policy.is_better(self._monitored(val_metrics), self.best_monitor)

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
            'match_radius': self.match_radius,
            'model_spec': self.model_spec.to_dict(),
            'checkpointing': self.policy.__dict__,
        }

    def _get_extra_checkpoint_state(self) -> dict:
        return {'best_monitor': self.best_monitor, 'fold_stats': self.fold_stats}

    def _restore_extra_state(self, checkpoint: dict):
        self.best_monitor = checkpoint.get('best_monitor', self.policy.worst)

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
            self.history[f'val_{key}'].append(val_metrics[key])
        self.history['learning_rate'].append(current_lr)

    def _log_epoch_results(self, epoch: int, total_epochs: int, epoch_time: float,
                           train_metrics: Dict[str, float], val_metrics: Dict[str, float],
                           current_lr: float):
        logger.section(f'Epoch {epoch + 1}/{total_epochs} ({epoch_time:.1f}s)')
        logger.result('Train loss', f"{train_metrics['loss']:.4f}")
        logger.result('Val loss', f"{val_metrics['loss']:.4f}")
        logger.result('Val f1 / precision / recall',
                      f"{val_metrics['f1']:.4f} / {val_metrics['precision']:.4f} / "
                      f"{val_metrics['recall']:.4f}")
        logger.result('Val ap / best f1 @ thr',
                      f"{val_metrics['ap']:.4f} / {val_metrics['best_f1']:.4f} @ "
                      f"{val_metrics['best_threshold']:.2f}")
        logger.result('Val tp / fp / fn',
                      f"{val_metrics['tp']} / {val_metrics['fp']} / {val_metrics['fn']}")
        logger.result(f'Best val {self.policy.monitor}', f'{self.best_monitor:.4f}')
        logger.result('LR', f'{current_lr:.2e}')
        logger.result('Patience', f'{self.epochs_without_improvement}/{self.early_stopping_patience}')

        self._log_to_file(
            f'Epoch {epoch + 1}/{total_epochs} | Time: {epoch_time:.1f}s | '
            f"Train Loss: {train_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f} | Val P: {val_metrics['precision']:.4f} | "
            f"Val R: {val_metrics['recall']:.4f} | Val AP: {val_metrics['ap']:.4f} | "
            f'Best {self.policy.monitor}: {self.best_monitor:.4f} | LR: {current_lr:.2e} | '
            f'Patience: {self.epochs_without_improvement}/{self.early_stopping_patience}'
        )


def train_midog_detector(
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
        spec: Optional[DetectionSpec] = None,
        model_spec: Optional[RetinaNetSpec] = None,
        init_weights: Optional[str] = None,
) -> Dict[str, Any]:
    spec = spec or DetectionSpec.from_config(split=split)
    model_spec = model_spec or RetinaNetSpec.from_config()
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

    if not torch.cuda.is_available() and device.startswith('cuda'):
        logger.warning('CUDA is not available, falling back to CPU')
        raise RuntimeError('CUDA is not available, cannot train RetinaNet on CPU')

    fold_data = fold_loaders(spec, fold)
    model = build_retinanet(model_spec)
    if init_weights and resume_ckpt is None:
        model.load_state_dict(torch.load(init_weights, map_location='cpu', weights_only=False)['model_state_dict'])
        logger.result('Initial weights', init_weights)
    optimizer = create_optimizer(model, optimizer_type, learning_rate, weight_decay)
    scheduler = create_scheduler(optimizer, scheduler_type, num_epochs, scheduler_factor, scheduler_patience, min_lr)

    trainer = RetinaNetTrainer(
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
        model_spec=model_spec,
        policy=policy,
        match_radius=config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS),
        amp=config.get(f'{MODEL_BLOCK}.amp', True),
    )

    save_hyperparams(checkpoint_dir, {
        'num_epochs': num_epochs,
        'learning_rate': learning_rate,
        'weight_decay': weight_decay,
        'optimizer_type': optimizer_type,
        'scheduler_type': scheduler_type,
        'min_lr': min_lr,
        'split': spec.split,
        'fold': fold,
        'cohort': spec.cohort,
        'negative_ratio': spec.negative_ratio,
        'batch_size': spec.batch_size,
        'seed': spec.seed,
        'absorb_val': spec.absorb_val,
        'train_cases': None if spec.train_cases is None else list(spec.train_cases),
        'extra_cases': spec.extra.to_dict() if spec.extra else None,
        'init_weights': str(init_weights) if init_weights else None,
        'model_spec': model_spec.to_dict(),
        'checkpointing': policy.__dict__,
        'early_stopping_enabled': early_stopping_enabled,
        'early_stopping_warmup': early_stopping_warmup,
        'early_stopping_patience': early_stopping_patience,
        'fold_stats': {'train': fold_data.train_stats, 'val': fold_data.val_stats},
    })

    return trainer.train(num_epochs=num_epochs, resume_from=resume_ckpt)
