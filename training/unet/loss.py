from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

from preprocessing.scc.cohort import IGNORE

SMOOTH = 1e-5


def deep_supervision_weights(num_scales: int) -> np.ndarray:
    if num_scales < 1:
        raise ValueError(f'num_scales must be >= 1, got {num_scales}')
    if num_scales == 1:
        return np.array([1.0])
    weights = np.array([1 / (2 ** level) for level in range(num_scales)])
    weights[-1] = 0
    return weights / weights.sum()


def downsample_seg_for_ds(
        target: torch.Tensor,
        scales: Sequence[Sequence[float]]
) -> List[torch.Tensor]:
    outputs = []
    spatial = target.shape[-len(scales[0]):]
    for scale in scales:
        if all(abs(value - 1) < 1e-8 for value in scale):
            outputs.append(target)
            continue
        size = [int(round(dim * factor)) for dim, factor in zip(spatial, scale)]
        resized = F.interpolate(target[:, None].float(), size=size, mode='nearest')
        outputs.append(resized[:, 0].long())
    return outputs


class SegmentationLoss(nn.Module):
    def __init__(self, loss: DC_and_CE_loss, scales: Sequence[Sequence[float]] = ()):
        super().__init__()
        self.loss = loss
        self.scales = [list(scale) for scale in scales]
        self.deep_supervision = (
            DeepSupervisionWrapper(loss, deep_supervision_weights(len(self.scales)))
            if self.scales else None
        )

    def forward(self, logits, target: torch.Tensor) -> torch.Tensor:
        target = target.long()
        if torch.is_tensor(logits):
            return self.loss(logits, target[:, None])
        if len(logits) != len(self.scales):
            raise ValueError(
                f'Network returned {len(logits)} deep-supervision outputs but the plan declares {len(self.scales)} scales')

        targets = [level[:, None] for level in downsample_seg_for_ds(target, self.scales)]
        return self.deep_supervision(list(logits), targets)


def build_loss(
        plan, class_weights: Optional[torch.Tensor] = None,
        weight_ce: float = 1.0, weight_dice: float = 1.0,
        batch_dice: bool = True,
        ignore_label: Optional[int] = IGNORE
) -> nn.Module:
    loss = DC_and_CE_loss(
        {'batch_dice': batch_dice, 'smooth': SMOOTH, 'do_bg': False, 'ddp': False},
        {} if class_weights is None else {'weight': class_weights},
        weight_ce=weight_ce,
        weight_dice=weight_dice,
        ignore_label=ignore_label,
        dice_class=MemoryEfficientSoftDiceLoss,
    )
    return SegmentationLoss(loss, plan.deep_supervision_scales if plan.deep_supervision else ())
