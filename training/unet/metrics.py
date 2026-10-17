from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES, NUM_CLASSES


def class_key(name: str) -> str:
    return name.lower().replace('/', '_').replace(' ', '_')


def confusion(
        prediction: torch.Tensor,
        target: torch.Tensor,
        num_classes: int = NUM_CLASSES
) -> torch.Tensor:
    """Rows are ground truth, columns are prediction."""
    valid = (target >= 0) & (target < num_classes)
    indices = target[valid].to(torch.int64) * num_classes + prediction[valid].to(torch.int64)
    counts = torch.bincount(indices, minlength=num_classes ** 2)
    return counts.reshape(num_classes, num_classes)


class SegmentationAccumulator:
    def __init__(
            self,
            num_classes: int = NUM_CLASSES,
            ignore_background: bool = True,
            names: Optional[Dict[int, str]] = None
    ):
        self.num_classes = num_classes
        self.ignore_background = ignore_background
        self.names = names or INDEX_NAMES
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
        self.loss_total = 0.0
        self.loss_batches = 0

    def add_loss(self, value: float):
        self.loss_total += value
        self.loss_batches += 1

    def update(self, logits: torch.Tensor, target: torch.Tensor):
        prediction = logits.argmax(dim=1)
        self.matrix += confusion(
            prediction.flatten().cpu(),
            target.flatten().cpu(),
            self.num_classes
        )

    @property
    def scored_classes(self) -> List[int]:
        start = 1 if self.ignore_background else 0
        return list(range(start, self.num_classes))

    def _per_class(self) -> Dict[str, np.ndarray]:
        matrix = self.matrix.numpy().astype(np.float64)
        true_positive = np.diag(matrix)
        actual = matrix.sum(axis=1)
        predicted = matrix.sum(axis=0)

        seen = actual > 0
        dice = np.full(self.num_classes, np.nan)
        iou = np.full(self.num_classes, np.nan)

        denominator = actual + predicted
        dice[seen] = 2 * true_positive[seen] / denominator[seen]
        union = denominator - true_positive
        iou[seen] = true_positive[seen] / np.maximum(union[seen], 1e-9)
        return {'dice': dice, 'iou': iou, 'support': actual}

    def compute(self) -> Dict[str, float]:
        per_class = self._per_class()
        scored = self.scored_classes

        dice = per_class['dice'][scored]
        iou = per_class['iou'][scored]
        matrix = self.matrix.numpy().astype(np.float64)
        total = matrix.sum()

        metrics: Dict[str, float] = {
            'loss': self.loss_total / max(self.loss_batches, 1),
            'dice': float(np.nanmean(dice)) if not np.all(np.isnan(dice)) else float('nan'),
            'iou': float(np.nanmean(iou)) if not np.all(np.isnan(iou)) else float('nan'),
            'pixel_acc': float(np.diag(matrix).sum() / total) if total else float('nan'),
            'classes_seen': int(np.sum(~np.isnan(dice))),
        }
        for index in range(self.num_classes):
            metrics[f'dice_{class_key(self.names[index])}'] = float(per_class['dice'][index])
        return metrics

    def per_class_table(self) -> List[str]:
        per_class = self._per_class()
        header = f'{"class":<20} {"dice":>8} {"iou":>8} {"pixels":>14}'
        lines = [header, '-' * len(header)]
        for index in range(self.num_classes):
            dice = per_class['dice'][index]
            iou = per_class['iou'][index]
            marker = '' if index != BACKGROUND or not self.ignore_background else '  (not scored)'
            lines.append(
                f'{self.names[index]:<20} '
                f'{"n/a" if np.isnan(dice) else f"{dice:.4f}":>8} '
                f'{"n/a" if np.isnan(iou) else f"{iou:.4f}":>8} '
                f'{int(per_class["support"][index]):>14,}{marker}')
        return lines
