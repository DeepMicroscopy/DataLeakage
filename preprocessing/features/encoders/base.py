import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch.nn as nn
from torchvision import transforms

from utils.config import config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

WEIGHTS_DIR = './checkpoints/encoders'


@dataclass(frozen=True)
class Encoder:
    name: str
    weights: str
    model: nn.Module
    embed_dim: int
    transform: Callable

    @property
    def label(self) -> str:
        return f'{self.name}/{self.weights}'


def imagenet_transform() -> Callable:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def weights_dir() -> Path:
    path = Path(config.get('preprocessing.features.weights_dir', WEIGHTS_DIR))
    return path if path.is_absolute() else (config.project_root / path).resolve()


def local_weights(
        weights: str,
        filename: str,
        env_var: str,
        source: str,
        extra: Optional[str] = None,
) -> Path:
    candidates = []
    for name in (weights, os.environ.get(env_var), filename):
        if not name:
            continue
        path = Path(name)
        path = path if path.is_absolute() or len(path.parts) > 1 else weights_dir() / path
        if path not in candidates:
            candidates.append(path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    searched = ', '.join(str(candidate) for candidate in candidates)
    hint = f'\n{extra}' if extra else ''
    raise FileNotFoundError(
        f'Checkpoint {filename} not found (looked at: {searched}).\n'
        f'Download it from {source}, drop it in {weights_dir()} '
        f'or point ${env_var} at it.{hint}'
    )


def freeze(encoder: Encoder) -> Encoder:
    encoder.model.eval()
    for parameter in encoder.model.parameters():
        parameter.requires_grad_(False)
    return encoder
