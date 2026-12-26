from typing import Dict

import torch
import torch.nn as nn
from torchvision.models import densenet121

from preprocessing.features.encoders.base import Encoder, imagenet_transform, local_weights

DEFAULT_WEIGHTS = 'KimiaNetPyTorchWeights.pth'
WEIGHTS_ENV = 'KIMIANET_WEIGHTS'
SOURCE = 'https://tizhoosh.com/news/sdm_downloads/kimianet-weights/'
EMBED_DIM = 1024

TRUNK_PREFIXES = ('module.model.0.', 'model.0.', 'module.features.', 'features.')


def _trunk_state(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    for prefix in TRUNK_PREFIXES:
        trunk = {key[len(prefix):]: tensor
                 for key, tensor in state.items() if key.startswith(prefix)}
        if trunk:
            return trunk

    raise ValueError(
        'No densenet trunk parameters in the KimiaNet checkpoint; expected keys prefixed with one of {TRUNK_PREFIXES}'
    )


def _backbone(weights: str) -> nn.Sequential:
    path = local_weights(weights, DEFAULT_WEIGHTS, WEIGHTS_ENV, source=SOURCE)
    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state, dict):
        state = state.get('state_dict', state)

    model = densenet121(weights=None)
    model.features.load_state_dict(_trunk_state(state), strict=True)

    return nn.Sequential(
        model.features,
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(1),
    )


def build_kimianet(weights: str = DEFAULT_WEIGHTS) -> Encoder:
    return Encoder(
        name='kimianet',
        weights=weights,
        model=_backbone(weights),
        embed_dim=EMBED_DIM,
        transform=imagenet_transform(),
    )
