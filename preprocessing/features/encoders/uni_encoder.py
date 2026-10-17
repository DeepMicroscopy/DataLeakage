"""
https://huggingface.co/MahmoodLab/UNI
"""

from typing import Any, Dict

import torch

from preprocessing.features.encoders.base import Encoder, imagenet_transform, local_weights

DEFAULT_WEIGHTS = 'pytorch_model.bin'
WEIGHTS_ENV = 'UNI_WEIGHTS'
SOURCE = 'https://huggingface.co/MahmoodLab/UNI/blob/main/pytorch_model.bin (gated)'
EMBED_DIM = 1024


TIMM_MODEL = 'vit_large_patch16_224'
TIMM_KWARGS = dict(
    img_size=224,
    patch_size=16,
    init_values=1e-5,
    num_classes=0,
    dynamic_img_size=True,
)


def _import_timm():
    try:
        import timm
    except ImportError:
        raise ImportError('The UNI encoder needs timm: pip install timm') from None
    return timm


def _state_dict(weights: str) -> Dict[str, Any]:
    path = local_weights(weights, DEFAULT_WEIGHTS, WEIGHTS_ENV, source=SOURCE)
    state = torch.load(path, map_location='cpu', weights_only=True)
    return state.get('state_dict', state) if isinstance(state, dict) else state


def build_uni(weights: str = DEFAULT_WEIGHTS) -> Encoder:
    timm = _import_timm()
    model = timm.create_model(TIMM_MODEL, pretrained=False, **TIMM_KWARGS)
    model.load_state_dict(_state_dict(weights), strict=True)

    return Encoder(
        name='uni',
        weights=weights,
        model=model,
        embed_dim=EMBED_DIM,
        transform=imagenet_transform(),
    )
