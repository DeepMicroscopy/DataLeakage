from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.pipelines import Fold, MILSpec, bag_index, fold_loaders, pooled_bags, to_device
from training.checkpoints import EPOCH_CKPT, LATEST_CKPT, CheckpointPolicy
from training.metrics import MetricAccumulator
from training.mil_mlp import MILMLP
from training.trainer import Trainer
from training.utils import create_optimizer, create_scheduler, load_hyperparams, save_hyperparams
from utils.config import config
from utils.logger import logger

class MILMLPTrainer(Trainer):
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
            classes: Tuple[str, ...],
            split: str,
            fold: int,
            fold_stats: Dict[str, Any],
            policy: Optional[CheckpointPolicy] = None,
            class_weights: Optional[torch.Tensor] = None,
    ):
        self.classes = tuple(classes)
        self.split = split
        self.fold = fold
        self.fold_stats = fold_stats
        self.policy = policy or CheckpointPolicy()
        self.best_monitor = self.policy.worst
        self.criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device) if class_weights is not None else None)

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
        return f'MIL MLP (mean-pooled) | {self.split} fold {self.fold}'

    def _init_history(self) -> dict:
        keys = ['loss', 'acc', 'balanced_acc', 'auroc', 'f1']
        return {f'{phase}_{key}': [] for phase in ('train', 'val') for key in keys} | {'learning_rate': []}

    def _log_extra_config(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f'Parameters: {total:,} total / {trainable:,} trainable')
        logger.info(f'Classes: {", ".join(self.classes)}')
        logger.info(f'Monitor: {self.policy.monitor} ({self.policy.mode})')
        for name, stats in (('train', self.fold_stats['train']), ('val', self.fold_stats['val'])):
            logger.info(
                f'{name:>5}: {stats["bags"]:,} bags | {stats["slides"]:,} slides | '
                f'{stats["patients"]:,} patients | {stats["institutions"]:,} institutions | '
                f'{stats["class_counts"]}'
            )

    def _forward(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = to_device(batch, self.device)
        logits = self.model(batch['features'], batch.get('mask'))
        return logits, batch['label']

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        accumulator = MetricAccumulator(len(self.classes), self.classes)
        consecutive_nan = 0

        bar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1}')
        for index, batch in enumerate(bar):
            logits, labels = self._forward(batch)
            loss = self.criterion(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                consecutive_nan = self._nan_batch(f'Loss is {loss.item()}', consecutive_nan)
                continue

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip_max_norm)

            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                self.optimizer.zero_grad()
                consecutive_nan = self._nan_batch(f'Gradient norm is {grad_norm}', consecutive_nan)
                continue

            consecutive_nan = 0
            self.optimizer.step()
            self.global_step += 1

            accumulator.update(logits, labels, loss.item(), batch['bag_id'])
            if index % self.log_interval == 0:
                bar.set_postfix({'loss': f'{loss.item():.4f}'})

        if accumulator.empty:
            raise RuntimeError('No valid batches in epoch. Check the features and the split.')
        return accumulator.compute()

    def _nan_batch(self, message: str, consecutive: int) -> int:
        consecutive += 1
        logger.warning(f'{message}, skipping batch')
        self._log_to_file(f'WARNING: {message} at step {self.global_step}')
        if consecutive >= self.max_consecutive_nan_batches:
            raise RuntimeError(f'Too many consecutive NaN batches ({consecutive}). Training unstable.')
        return consecutive

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        accumulator = MetricAccumulator(len(self.classes), self.classes)

        for batch in tqdm(self.val_loader, desc='Validation'):
            logits, labels = self._forward(batch)
            loss = self.criterion(logits, labels)
            finite = not (torch.isnan(loss) or torch.isinf(loss))
            accumulator.update(logits, labels, loss.item() if finite else None, batch['bag_id'])

        return accumulator.compute()

    def _monitored(self, val_metrics: Dict[str, float]) -> float:
        if self.policy.monitor not in val_metrics:
            raise KeyError(f'Monitor {self.policy.monitor!r} is not among the validation metrics {sorted(val_metrics)}')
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
            'classes': list(self.classes),
            'split': self.split,
            'fold': self.fold,
            'embed_dim': getattr(self.model, 'embed_dim', None),
            'model_config': config.model_config,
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
        snapshots = sorted(
            self.checkpoint_dir.glob('epoch_*.ckpt'),
            key=lambda path: int(path.stem.split('_')[1]),
        )
        for stale in snapshots[:-self.policy.keep_last_n]:
            stale.unlink(missing_ok=True)
            self._log_to_file(f'Pruned checkpoint: {stale.name}')

    def _record_metrics(
            self,
            train_metrics: Dict[str, float],
            val_metrics: Dict[str, float],
            current_lr: float
    ):
        for key in ('loss', 'acc', 'balanced_acc', 'auroc', 'f1'):
            self.history[f'train_{key}'].append(train_metrics[key])
            self.history[f'val_{key}'].append(val_metrics[key])
        self.history['learning_rate'].append(current_lr)

    def _log_epoch_results(
            self, epoch: int,
            total_epochs: int,
            epoch_time: float,
            train_metrics: Dict[str, float],
            val_metrics: Dict[str, float],
            current_lr: float
    ):
        logger.section(f'Epoch {epoch + 1}/{total_epochs} ({epoch_time:.1f}s)')
        for name, metrics in (('Train', train_metrics), ('Val', val_metrics)):
            logger.result(f'{name} loss / acc', f"{metrics['loss']:.4f} / {metrics['acc']:.4f}")
            logger.result(
                f'{name} bal-acc / auroc / f1',
                f"{metrics['balanced_acc']:.4f} / {metrics['auroc']:.4f} / {metrics['f1']:.4f}"
            )
        logger.result(f'Best val {self.policy.monitor}', f'{self.best_monitor:.4f}')
        logger.result('LR', f'{current_lr:.2e}')
        logger.result('Patience', f'{self.epochs_without_improvement}/{self.early_stopping_patience}')

        self._log_to_file(
            f'Epoch {epoch + 1}/{total_epochs} | Time: {epoch_time:.1f}s | '
            f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['acc']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['acc']:.4f} | "
            f"Val AUROC: {val_metrics['auroc']:.4f} | Val BalAcc: {val_metrics['balanced_acc']:.4f} | "
            f'Best {self.policy.monitor}: {self.best_monitor:.4f} | LR: {current_lr:.2e} | '
            f'Patience: {self.epochs_without_improvement}/{self.early_stopping_patience}'
        )


def run_directory(model_name: str, cohort: str, encoder: str, split: str, fold: int) -> Path:
    return config.checkpoint_dir / model_name / cohort / encoder / split / f'fold{fold}'


def train_mil_mlp(
        num_epochs: int,
        learning_rate: float,
        weight_decay: float,
        optimizer_type: str,
        scheduler_type: str,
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
        cohort: Optional[str] = None,
        encoder: Optional[str] = None,
        pooled: bool = True,
        data: Optional[Fold] = None,
) -> Dict[str, Any]:
    spec = MILSpec.from_config(cohort=cohort, encoder=encoder, split=split)
    split = spec.split
    policy = CheckpointPolicy.from_config()
    checkpoint_dir = run_directory(model_name, spec.cohort, spec.encoder, split, fold)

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
            gradient_clip_max_norm = saved.get('gradient_clip_max_norm', gradient_clip_max_norm)
            early_stopping_patience = saved.get('early_stopping_patience', early_stopping_patience)
            early_stopping_warmup = saved.get('early_stopping_warmup', early_stopping_warmup)
            early_stopping_enabled = saved.get('early_stopping_enabled', early_stopping_enabled)
            max_consecutive_nan_batches = saved.get('max_consecutive_nan_batches', max_consecutive_nan_batches)
            model_name = saved.get('model_name', model_name)
            fold = saved.get('fold', fold)
            pooled = saved.get('pooled', pooled)
            spec = MILSpec.from_config(
                cohort=saved.get('cohort'),
                encoder=saved.get('encoder'),
                split=saved.get('split')
            )
            split = spec.split
            checkpoint_dir = hp_dir
            for key, value in saved.items():
                logger.info(f'  {key}: {value}')
        else:
            logger.warning('No hyperparams.json found, using config values')

    if device.startswith('cuda') and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if data is None:
        logger.section('Building bags')
        index = bag_index(spec)
        vectors = pooled_bags(index, spec) if pooled else None
        data = fold_loaders(index, fold, spec, pooled=vectors)

    logger.section('Creating model')
    model = MILMLP(data.embed_dim, data.n_classes, config.model_config)
    logger.info(f'Parameters: {sum(p.numel() for p in model.parameters()):,}')

    optimizer = create_optimizer(model, optimizer_type, learning_rate, weight_decay)
    scheduler = create_scheduler(
        optimizer, scheduler_type, num_epochs,
        scheduler_patience=config.get('mil_mlp.scheduler.patience', 5),
        scheduler_factor=config.get('mil_mlp.scheduler.factor', 0.5),
        scheduler_min_lr=min_lr
    )

    trainer = MILMLPTrainer(
        model=model, train_loader=data.train, val_loader=data.val,
        optimizer=optimizer, scheduler=scheduler, device=device,
        checkpoint_dir=checkpoint_dir,
        model_name=f'{model_name}/{spec.cohort}/{spec.encoder}/{split}/fold{fold}',
        log_interval=log_interval, save_interval=save_interval,
        early_stopping_patience=early_stopping_patience,
        early_stopping_warmup=early_stopping_warmup,
        early_stopping_enabled=early_stopping_enabled,
        gradient_clip_max_norm=gradient_clip_max_norm,
        max_consecutive_nan_batches=max_consecutive_nan_batches,
        classes=data.classes, split=split, fold=fold,
        fold_stats={'train': data.train_stats, 'val': data.val_stats},
        policy=policy,
        class_weights=data.weights if config.get('mil_mlp.class_weighting', True) else None,
    )

    hyperparams = {
        'num_epochs': num_epochs, 'learning_rate': learning_rate, 'weight_decay': weight_decay,
        'optimizer_type': optimizer_type, 'scheduler_type': scheduler_type, 'min_lr': min_lr,
        'gradient_clip_max_norm': gradient_clip_max_norm,
        'early_stopping_patience': early_stopping_patience,
        'early_stopping_warmup': early_stopping_warmup,
        'early_stopping_enabled': early_stopping_enabled,
        'max_consecutive_nan_batches': max_consecutive_nan_batches,
        'log_interval': log_interval, 'save_interval': save_interval,
        'model_name': model_name, 'device': device,
        'cohort': spec.cohort, 'encoder': spec.encoder, 'split': split, 'fold': fold,
        'pooled': pooled, 'seed': spec.seed, 'absorb_val': spec.absorb_val,
        'classes': list(data.classes), 'embed_dim': data.embed_dim,
        'model_config': config.model_config,
        'checkpointing': policy.__dict__,
        'fold_stats': {'train': data.train_stats, 'val': data.val_stats},
    }
    save_hyperparams(checkpoint_dir, hyperparams)

    history = trainer.train(num_epochs, resume_from=resume_ckpt)

    return {
        'history': history,
        'model': model,
        'trainer': trainer,
        'checkpoint_dir': trainer.checkpoint_dir,
        'best': {policy.monitor: trainer.best_monitor},
    }
