from typing import Callable, Dict

from preprocessing.features.encoders.base import Encoder, freeze
from preprocessing.features.encoders.kimianet_encoder import build_kimianet
from preprocessing.features.encoders.resnet50_encoder import (
    build_resnet50,
    build_resnet50_trunc,
)
from preprocessing.features.encoders.uni_encoder import build_uni

DEFAULT_ENCODER = 'resnet50'

DEFAULT_WEIGHTS = ''

ENCODERS: Dict[str, Callable[..., Encoder]] = {
    'resnet50': build_resnet50,
    'resnet50_trunc': build_resnet50_trunc,
    'uni': build_uni,
    'kimianet': build_kimianet,
}


def build_encoder(name: str = DEFAULT_ENCODER, weights: str = DEFAULT_WEIGHTS) -> Encoder:
    try:
        builder = ENCODERS[name]
    except KeyError:
        raise ValueError(f"Unknown encoder '{name}'; expected one of {sorted(ENCODERS)}") from None

    return freeze(builder(weights) if weights else builder())
