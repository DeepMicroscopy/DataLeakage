import gc
import json
import time
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from utils.logger import logger


class Trainer(ABC):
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
    ):
        self.device = device
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimizer = optimizer
        self.scheduler = scheduler

        self.model_name = model_name
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0

        self.log_interval = log_interval
        self.save_interval = save_interval
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_warmup = early_stopping_warmup
        self.early_stopping_enabled = early_stopping_enabled
        self.gradient_clip_max_norm = gradient_clip_max_norm
        self.max_consecutive_nan_batches = max_consecutive_nan_batches

        self._setup_logging()
        self.history = self._init_history()

    def _setup_logging(self):
        self.log_file = self.checkpoint_dir / 'training.log'
        self.file_logger = logging.getLogger(f'trainer_{self.model_name}')
        self.file_logger.setLevel(logging.INFO)

        if self.file_logger.handlers:
            self.file_logger.handlers.clear()

        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        file_handler.setFormatter(formatter)
        self.file_logger.addHandler(file_handler)

        logger.info(f"Logging to: {self.log_file}")

    def _log_to_file(self, message: str):
        self.file_logger.info(message)

    @abstractmethod
    def _init_history(self) -> dict:
        ...

    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        ...

    @abstractmethod
    def validate(self) -> Dict[str, float]:
        ...

    @abstractmethod
    def _record_metrics(self, train_metrics: Dict[str, float], val_metrics: Dict[str, float], current_lr: float):
        ...

    @abstractmethod
    def _log_epoch_results(
            self,
            epoch: int,
            total_epochs: int,
            epoch_time: float,
            train_metrics: Dict[str, float],
            val_metrics: Dict[str, float],
            current_lr: float,
    ):
        ...

    @abstractmethod
    def _get_training_name(self) -> str:
        ...

    def _get_checkpoint_config(self) -> dict:
        return {}

    def _get_extra_checkpoint_state(self) -> dict:
        return {}

    def _restore_extra_state(self, checkpoint: dict):
        pass

    def _get_scheduler_metric(self, val_metrics: Dict[str, float]) -> float:
        return val_metrics['loss']

    def _is_best(self, val_metrics: Dict[str, float]) -> bool:
        return val_metrics['loss'] < self.best_val_loss

    def _update_best_metrics(self, val_metrics: Dict[str, float]):
        self.best_val_loss = val_metrics['loss']

    def _log_extra_config(self):
        pass

    def _get_best_metric_display(self) -> Tuple[str, str]:
        return ("Best Val Loss", f"{self.best_val_loss:.6f}")

    def _post_epoch_cleanup(self):
        for loader in (self.train_loader, self.val_loader):
            if hasattr(loader, 'dataset') and hasattr(loader.dataset, 'clear_cache'):
                loader.dataset.clear_cache()

        gc_collected = gc.collect()

        if self.device.startswith('cuda') and torch.cuda.is_available():
            torch.cuda.empty_cache()
            self._log_to_file(
                f"Post-epoch cleanup: gc.collect()={gc_collected}, torch.cuda.empty_cache()=executed"
            )
        else:
            self._log_to_file(
                f"Post-epoch cleanup: gc.collect()={gc_collected}, torch.cuda.empty_cache()=skipped (non-cuda device)"
            )

    def train(
            self,
            num_epochs: int,
            resume_from: Optional[Path] = None,
    ) -> Dict[str, list]:
        self._resume_if_checkpoint_provided(resume_from)
        self._log_training_configuration(num_epochs)

        for epoch in range(self.current_epoch, num_epochs):
            if self._should_stop_early():
                break
            self._train_single_epoch(epoch, num_epochs)

        self._finalize_training()
        return self.history

    def _resume_if_checkpoint_provided(self, resume_from: Optional[Path]):
        if resume_from and resume_from.exists():
            self.load_checkpoint(resume_from)

    def _log_training_configuration(self, num_epochs: int):
        training_name = self._get_training_name()
        logger.header(f"Training {training_name}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Experiment: {self.model_name}")
        logger.info(f"Epochs: {self.current_epoch} -> {num_epochs}")
        logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        logger.info(f"Validation samples: {len(self.val_loader.dataset)}")
        self._log_extra_config()
        logger.info(f"Checkpoint dir: {self.checkpoint_dir}")

        self._log_to_file("=" * 80)
        self._log_to_file(f"Training Configuration")
        self._log_to_file(f"Experiment: {self.model_name}")
        self._log_to_file(f"Device: {self.device}")
        self._log_to_file(f"Epochs: {self.current_epoch} -> {num_epochs}")
        self._log_to_file(f"Training samples: {len(self.train_loader.dataset)}")
        self._log_to_file(f"Validation samples: {len(self.val_loader.dataset)}")
        self._log_to_file(f"Learning rate: {self.optimizer.param_groups[0]['lr']}")
        self._log_to_file(f"Checkpoint dir: {self.checkpoint_dir}")
        self._log_to_file("=" * 80)

    def _should_stop_early(self) -> bool:
        if not self.early_stopping_enabled:
            return False
        return self.epochs_without_improvement >= self.early_stopping_patience

    def _train_single_epoch(self, epoch: int, total_epochs: int):
        self.current_epoch = epoch
        epoch_start = time.time()

        try:
            train_metrics = self.train_epoch()
            val_metrics = self.validate()
        finally:
            self._post_epoch_cleanup()

        self._update_scheduler(val_metrics)

        current_lr = self._get_current_learning_rate()
        self._record_metrics(train_metrics, val_metrics, current_lr)
        is_best = self._check_and_save_best_model(val_metrics, epoch, total_epochs)

        epoch_time = time.time() - epoch_start
        self._log_epoch_results(epoch, total_epochs, epoch_time, train_metrics, val_metrics, current_lr)
        self._save_checkpoints(epoch, is_best)

        if self._should_stop_early():
            logger.warning(f"Early stopping after {self.epochs_without_improvement} epochs without improvement")

    def _update_scheduler(self, val_metrics: Dict[str, float]):
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(self._get_scheduler_metric(val_metrics))
        else:
            self.scheduler.step()

    def _get_current_learning_rate(self) -> float:
        return self.optimizer.param_groups[0]['lr']

    def _check_and_save_best_model(self, val_metrics: Dict[str, float], epoch: int, total_epochs: int) -> bool:
        if self.early_stopping_enabled and epoch < self.early_stopping_warmup:
            return False

        is_best = self._is_best(val_metrics)
        if is_best:
            self._update_best_metrics(val_metrics)
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return is_best

    def save_checkpoint(self, filename: str = 'checkpoint.ckpt', is_best: bool = False):
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'epochs_without_improvement': self.epochs_without_improvement,
            'history': self.history,
            'config': self._get_checkpoint_config(),
        }
        checkpoint.update(self._get_extra_checkpoint_state())

        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.checkpoint_dir / 'best_model.ckpt'
            torch.save(checkpoint, best_path)
            metric_name, metric_value = self._get_best_metric_display()
            logger.success(f"New best model saved | {metric_name}: {metric_value}")
            self._log_to_file(f"New best model | {metric_name}: {metric_value}")

    def load_checkpoint(self, checkpoint_path: Path):
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.current_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint.get('history', self.history)
        self.epochs_without_improvement = checkpoint.get('epochs_without_improvement', 0)

        self._restore_extra_state(checkpoint)

        logger.success(f"Resumed training - will continue from epoch {self.current_epoch}")

    def _save_checkpoints(self, epoch: int, is_best: bool):
        if (epoch + 1) % self.save_interval == 0:
            self.save_checkpoint(f'epoch_{epoch + 1}.ckpt')
            logger.info(f"Saved checkpoint: epoch_{epoch + 1}.ckpt")
            self._log_to_file(f"Checkpoint saved: epoch_{epoch + 1}.ckpt")

        self.save_checkpoint('latest.ckpt', is_best=is_best)

        if is_best:
            self._log_to_file(f"New best model at epoch {epoch + 1}")

    def _finalize_training(self):
        self.save_checkpoint('final.ckpt')
        self._save_training_history()
        logger.success("Training complete!")
        metric_name, metric_value = self._get_best_metric_display()
        logger.result(metric_name, metric_value)

    def _save_training_history(self):
        history_path = self.checkpoint_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
