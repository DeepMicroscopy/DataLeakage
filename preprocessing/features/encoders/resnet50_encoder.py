import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from preprocessing.features.encoders.base import Encoder, imagenet_transform

DEFAULT_WEIGHTS = 'IMAGENET1K_V1'

# Index into resnet50.children(): conv1 bn1 relu maxpool layer1 layer2 layer3
# layer4 avgpool fc. Truncating at 7 drops layer4 and the classifier head.
AFTER_LAYER3 = 7


def _check_weights(weights: str):
    if weights not in ResNet50_Weights.__members__:
        raise ValueError(
            f"Unknown resnet50 weights '{weights}' | expected one of {sorted(ResNet50_Weights.__members__)}"
        )


def _backbone(weights: str, truncate: bool) -> nn.Sequential:
    model = resnet50(weights=ResNet50_Weights[weights])
    layers = list(model.children())

    if truncate:
        kept = layers[:AFTER_LAYER3] + [nn.AdaptiveAvgPool2d(1)]
    else:
        kept = layers[:-1]

    return nn.Sequential(*kept, nn.Flatten(1))


def build_resnet50(weights: str = DEFAULT_WEIGHTS) -> Encoder:
    _check_weights(weights)
    return Encoder(
        name='resnet50',
        weights=weights,
        model=_backbone(weights, truncate=False),
        embed_dim=2048,
        transform=imagenet_transform(),
    )


def build_resnet50_trunc(weights: str = DEFAULT_WEIGHTS) -> Encoder:
    _check_weights(weights)
    return Encoder(
        name='resnet50_trunc',
        weights=weights,
        model=_backbone(weights, truncate=True),
        embed_dim=1024,
        transform=imagenet_transform(),
    )
