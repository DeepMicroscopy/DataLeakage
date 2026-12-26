import json
import random
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

from utils.logger import logger

NNUNET_INITIAL_LR = 1e-2
NNUNET_MOMENTUM = 0.99
NNUNET_WEIGHT_DECAY = 3e-5
NNUNET_GRADIENT_CLIP = 12.0
POLY_EXPONENT = 0.9

SGD_MOMENTUM = NNUNET_MOMENTUM


def load_hyperparams(checkpoint_dir: Path) -> Optional[Dict[str, Any]]:
    hyperparams_path = checkpoint_dir / 'hyperparams.json'
    if hyperparams_path.exists():
        with open(hyperparams_path, 'r') as f:
            return json.load(f)
    return None


def save_hyperparams(checkpoint_dir: Path, hyperparams: Dict[str, Any]):
    hyperparams_path = checkpoint_dir / 'hyperparams.json'
    with open(hyperparams_path, 'w') as f:
        json.dump(hyperparams, f, indent=2)
    logger.info(f"Saved hyperparameters to {hyperparams_path}")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_optimizer(
        model: nn.Module,
        optimizer_type: str,
        lr: float,
        weight_decay: float,
        momentum: float = SGD_MOMENTUM,
        nesterov: bool = True,
) -> optim.Optimizer:
    if optimizer_type.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov)
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")


def create_scheduler(
        optimizer: optim.Optimizer,
        scheduler_type: str,
        num_epochs: int,
        scheduler_factor: float = 0.5,
        scheduler_patience: int = 10,
        scheduler_min_lr: float = 0.0,
):
    if scheduler_type.lower() == 'none':
        return None

    if scheduler_type.lower() == 'reduce_lr_on_plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=scheduler_min_lr,
        )

    elif scheduler_type.lower() == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=scheduler_min_lr,
        )

    elif scheduler_type.lower() == 'poly':
        if scheduler_min_lr:
            raise ValueError(f'The nnU-Net poly schedule decays to 0 and has no floor; set min_lr to 0, got {scheduler_min_lr}')
        base_lr = max(group['lr'] for group in optimizer.param_groups)
        return PolyLRScheduler(optimizer, base_lr, num_epochs, POLY_EXPONENT)
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
