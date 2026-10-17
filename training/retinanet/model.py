from dataclasses import dataclass
from typing import Optional, Tuple

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.retinanet import RetinaNet
from torchvision.ops import misc as misc_nn_ops

from data.pipelines.midog.spec import MIDOG_MEAN, MIDOG_STD
from preprocessing.midog.cohort import HARD_NEGATIVE
from utils.config import config

ANCHOR_SIZES: Tuple[Tuple[int, ...], ...] = ((16, 24, 32), (32, 48, 64), (64, 96, 128))
RETURNED_LAYERS = [2, 3, 4]


@dataclass(frozen=True)
class RetinaNetSpec:
    num_classes: int = 3
    patch_size: int = 512
    pretrained: bool = True
    trainable_layers: int = 5
    fpn_channels: int = 256
    score_thresh: float = 0.05
    nms_thresh: float = 0.4
    detections_per_img: int = 300
    topk_candidates: int = 1000

    def __post_init__(self):
        if self.num_classes <= HARD_NEGATIVE:
            raise ValueError(f'num_classes must exceed the largest MIDOG label ({HARD_NEGATIVE}), got {self.num_classes}')
        if not 0 <= self.trainable_layers <= 5:
            raise ValueError(f'trainable_layers must be in [0, 5], got {self.trainable_layers}')

    @classmethod
    def from_config(cls, **overrides) -> 'RetinaNetSpec':
        get = lambda key, default: config.get(f'midog.detector.model.{key}', default)
        values = dict(
            num_classes=get('num_classes', 3),
            patch_size=config.get('midog.tiling.patch_size', 512),
            pretrained=get('pretrained', True),
            trainable_layers=get('trainable_layers', 5),
            score_thresh=get('score_thresh', 0.05),
            nms_thresh=get('nms_thresh', 0.4),
            detections_per_img=get('detections_per_img', 300),
            topk_candidates=get('topk_candidates', 1000),
        )
        values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**values)

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def build_backbone(spec: RetinaNetSpec) -> nn.Module:
    weights = ResNet18_Weights.IMAGENET1K_V1 if spec.pretrained else None
    resnet = resnet18(weights=weights, norm_layer=misc_nn_ops.FrozenBatchNorm2d)
    backbone = _resnet_fpn_extractor(
        resnet,
        trainable_layers=spec.trainable_layers,
        returned_layers=RETURNED_LAYERS,
    )
    backbone.fpn.extra_blocks = None
    return backbone


def build_anchor_generator(sizes: Tuple[Tuple[int, ...], ...] = ANCHOR_SIZES) -> AnchorGenerator:
    return AnchorGenerator(sizes=sizes, aspect_ratios=((1.0,),) * len(sizes))


def build_retinanet(spec: Optional[RetinaNetSpec] = None) -> RetinaNet:
    spec = spec or RetinaNetSpec.from_config()
    backbone = build_backbone(spec)

    return RetinaNet(
        backbone,
        num_classes=spec.num_classes,
        anchor_generator=build_anchor_generator(),
        min_size=spec.patch_size,
        max_size=spec.patch_size,
        image_mean=list(MIDOG_MEAN),
        image_std=list(MIDOG_STD),
        score_thresh=spec.score_thresh,
        nms_thresh=spec.nms_thresh,
        detections_per_img=spec.detections_per_img,
        topk_candidates=spec.topk_candidates,
    )
