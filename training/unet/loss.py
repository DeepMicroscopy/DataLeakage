from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SMOOTH = 1e-5
CLIP_MIN = 1e-8


class MemoryEfficientSoftDiceLoss(nn.Module):
    def __init__(
            self,
            batch_dice: bool = True,
            do_bg: bool = False,
            smooth: float = SMOOTH,
            apply_nonlin: bool = True,
    ):
        super().__init__()
        self.batch_dice = batch_dice
        self.do_bg = do_bg
        self.smooth = smooth
        self.apply_nonlin = apply_nonlin

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        axes = ([0] + list(range(2, logits.ndim))) if self.batch_dice else list(range(2, logits.ndim))

        x = torch.softmax(logits, dim=1) if self.apply_nonlin else logits

        with torch.no_grad():
            if target.ndim == logits.ndim:
                target = target[:, 0]
            one_hot = F.one_hot(target.long().clamp(0, num_classes - 1), num_classes)
            one_hot = one_hot.permute(0, target.ndim, *range(1, target.ndim)).float()

        if not self.do_bg:
            x = x[:, 1:]
            one_hot = one_hot[:, 1:]

        intersect = (x * one_hot).sum(axes)
        sum_pred = x.sum(axes)
        sum_gt = one_hot.sum(axes)

        dice = (2 * intersect + self.smooth) / torch.clip(sum_gt + sum_pred + self.smooth, min=CLIP_MIN)
        return -dice.mean()


class DiceCELoss(nn.Module):
    def __init__(
            self,
            weight_ce: float = 1.0,
            weight_dice: float = 1.0,
            batch_dice: bool = True,
            do_bg: bool = False,
            smooth: float = SMOOTH,
            ignore_label: Optional[int] = None,
            class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.ignore_label = ignore_label
        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_label if ignore_label is not None else -100
        )
        self.dice = MemoryEfficientSoftDiceLoss(batch_dice=batch_dice, do_bg=do_bg, smooth=smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.ndim == logits.ndim:
            target = target[:, 0]
        target = target.long()

        dice_loss = self.dice(logits, target) if self.weight_dice else 0.0
        ce_loss = self.ce(logits, target) if self.weight_ce else 0.0
        return self.weight_ce * ce_loss + self.weight_dice * dice_loss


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


class DeepSupervisionWrapper(nn.Module):
    def __init__(self, loss: nn.Module, scales: Sequence[Sequence[float]]):
        super().__init__()
        self.loss = loss
        self.scales = [list(scale) for scale in scales]
        self.register_buffer(
            'weights',
            torch.tensor(deep_supervision_weights(len(self.scales)), dtype=torch.float32)
        )

    def forward(self, logits, target: torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(logits):
            return self.loss(logits, target)
        if len(logits) != len(self.scales):
            raise ValueError(
                f'Network returned {len(logits)} deep-supervision outputs but the plan declares {len(self.scales)} scales')

        targets = downsample_seg_for_ds(target, self.scales)
        total = None
        for level, (level_logits, level_target) in enumerate(zip(logits, targets)):
            weight = float(self.weights[level])
            if weight == 0.0:
                continue
            term = weight * self.loss(level_logits, level_target)
            total = term if total is None else total + term
        if total is None:
            raise RuntimeError('All deep-supervision weights are zero')
        return total


def build_loss(
        plan, class_weights: Optional[torch.Tensor] = None,
        weight_ce: float = 1.0, weight_dice: float = 1.0,
        batch_dice: bool = True
) -> nn.Module:
    loss = DiceCELoss(
        weight_ce=weight_ce,
        weight_dice=weight_dice,
        batch_dice=batch_dice,
        class_weights=class_weights
    )
    if not plan.deep_supervision:
        return loss
    return DeepSupervisionWrapper(loss, plan.deep_supervision_scales)
