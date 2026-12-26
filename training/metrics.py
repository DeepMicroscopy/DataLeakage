from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

EPS = 1e-12


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind='mergesort')
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(1, len(values) + 1, dtype=np.float64)

    ordered = values[order]
    start = 0
    for stop in range(1, len(ordered) + 1):
        if stop == len(ordered) or ordered[stop] != ordered[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = ranks[order[start:stop]].mean()
            start = stop
    return ranks


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = labels == 1
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')

    ranks = _rankdata(scores)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auroc_macro(probabilities: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    if n_classes == 2:
        return auroc(probabilities[:, 1], labels)

    scores = [
        auroc(probabilities[:, c], (labels == c).astype(np.int64))
        for c in range(n_classes)
    ]
    scores = [s for s in scores if not np.isnan(s)]
    return float(np.mean(scores)) if scores else float('nan')


def confusion_matrix(predictions: np.ndarray, labels: np.ndarray, n_classes: int) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float((predictions == labels).mean()) if len(labels) else float('nan')


def balanced_accuracy(matrix: np.ndarray) -> float:
    support = matrix.sum(axis=1)
    present = support > 0
    if not present.any():
        return float('nan')
    return float((np.diag(matrix)[present] / support[present]).mean())


def per_class_f1(matrix: np.ndarray) -> np.ndarray:
    true_positive = np.diag(matrix).astype(np.float64)
    precision = true_positive / np.maximum(matrix.sum(axis=0), EPS)
    recall = true_positive / np.maximum(matrix.sum(axis=1), EPS)
    return 2 * precision * recall / np.maximum(precision + recall, EPS)


def f1_macro(matrix: np.ndarray) -> float:
    present = matrix.sum(axis=1) > 0
    return float(per_class_f1(matrix)[present].mean()) if present.any() else float('nan')


class MetricAccumulator:
    def __init__(self, n_classes: int, classes: Optional[Sequence[str]] = None):
        self.n_classes = n_classes
        self.classes = tuple(classes) if classes else tuple(str(i) for i in range(n_classes))
        self.reset()

    def reset(self):
        self._logits: List[np.ndarray] = []
        self._labels: List[np.ndarray] = []
        self._bag_ids: List[str] = []
        self._loss_total = 0.0
        self._loss_batches = 0

    def update(
            self,
            logits: torch.Tensor,
            labels: torch.Tensor,
            loss: Optional[float] = None,
            bag_ids: Optional[Sequence[str]] = None
    ):
        self._logits.append(logits.detach().float().cpu().numpy())
        self._labels.append(labels.detach().cpu().numpy())
        if bag_ids:
            self._bag_ids.extend(bag_ids)
        if loss is not None and np.isfinite(loss):
            self._loss_total += float(loss)
            self._loss_batches += 1

    def __len__(self) -> int:
        return sum(len(chunk) for chunk in self._labels)

    @property
    def empty(self) -> bool:
        return not self._labels

    def arrays(self):
        logits = np.concatenate(self._logits)
        labels = np.concatenate(self._labels)
        return logits, labels

    @property
    def bag_ids(self) -> List[str]:
        return list(self._bag_ids)

    def compute(self) -> Dict[str, float]:
        if self.empty:
            return {
                'loss': float('nan'),
                'acc': float('nan'),
                'balanced_acc': float('nan'),
                'auroc': float('nan'),
                'f1': float('nan'),
                'n': 0
            }

        logits, labels = self.arrays()
        predictions = logits.argmax(axis=1)
        matrix = confusion_matrix(predictions, labels, self.n_classes)

        return {
            'loss': self._loss_total / max(self._loss_batches, 1),
            'acc': accuracy(predictions, labels),
            'balanced_acc': balanced_accuracy(matrix),
            'auroc': auroc_macro(softmax(logits), labels, self.n_classes),
            'f1': f1_macro(matrix),
            'n': int(len(labels)),
        }

    def confusion(self) -> np.ndarray:
        logits, labels = self.arrays()
        return confusion_matrix(logits.argmax(axis=1), labels, self.n_classes)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def format_metrics(
        metrics: Dict[str, float],
        keys: Sequence[str] = ('loss', 'acc', 'balanced_acc', 'auroc', 'f1')
) -> str:
    return ' | '.join(f'{key}: {metrics[key]:.4f}' for key in keys if key in metrics)
