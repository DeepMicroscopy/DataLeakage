from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from preprocessing.midog.cohort import MITOTIC_FIGURE

DEFAULT_RADIUS = 25.0


def box_centres(boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1).astype(np.float32)


def nms_by_distance(centres: np.ndarray, scores: np.ndarray, radius: float = DEFAULT_RADIUS) -> np.ndarray:
    if len(centres) == 0:
        return np.zeros((0,), dtype=np.int64)

    order = np.argsort(scores)[::-1]
    alive = np.ones(len(centres), dtype=bool)
    keep = []

    for index in order:
        if not alive[index]:
            continue
        keep.append(index)
        alive[index] = False
        distances = np.linalg.norm(centres[alive] - centres[index], axis=1)
        living = np.flatnonzero(alive)
        alive[living[distances <= radius]] = False

    return np.array(sorted(keep), dtype=np.int64)


@dataclass
class Detections:
    scores: np.ndarray
    matched: np.ndarray
    n_ground_truth: int
    scanners: np.ndarray

    @classmethod
    def empty(cls) -> 'Detections':
        return cls(np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool), 0, np.zeros(0, dtype=object))


def match_image(
        pred_centres: np.ndarray,
        pred_scores: np.ndarray,
        true_centres: np.ndarray,
        radius: float = DEFAULT_RADIUS
) -> np.ndarray:
    matched = np.zeros(len(pred_centres), dtype=bool)
    if len(pred_centres) == 0 or len(true_centres) == 0:
        return matched

    claimed = np.zeros(len(true_centres), dtype=bool)
    for index in np.argsort(pred_scores)[::-1]:
        distances = np.linalg.norm(true_centres - pred_centres[index], axis=1)
        distances[claimed] = np.inf
        nearest = int(np.argmin(distances))
        if distances[nearest] <= radius:
            matched[index] = True
            claimed[nearest] = True
    return matched


class DetectionAccumulator:
    def __init__(
            self,
            radius: float = DEFAULT_RADIUS,
            nms_radius: Optional[float] = None,
            target_class: int = MITOTIC_FIGURE
    ):
        self.radius = radius
        self.nms_radius = radius if nms_radius is None else nms_radius
        self.target_class = target_class
        self._scores: List[np.ndarray] = []
        self._matched: List[np.ndarray] = []
        self._scanners: List[np.ndarray] = []
        self.gt_by_scanner: Counter = Counter()
        self.n_ground_truth = 0
        self.losses: List[float] = []

    @property
    def empty(self) -> bool:
        return self.n_ground_truth == 0 and not self._scores

    def add_loss(self, value: Optional[float]):
        if value is not None and np.isfinite(value):
            self.losses.append(float(value))

    def update(self, predictions: Sequence[dict], targets: Sequence[dict]):
        for prediction, target in zip(predictions, targets):
            self._update_one(prediction, target)

    def _update_one(self, prediction: dict, target: dict):
        boxes = _to_numpy(prediction['boxes'])
        scores = _to_numpy(prediction['scores'])
        labels = _to_numpy(prediction['labels'])

        keep = labels == self.target_class
        centres = box_centres(boxes[keep])
        scores = scores[keep].astype(np.float32)

        if len(centres):
            survivors = nms_by_distance(centres, scores, self.nms_radius)
            centres, scores = centres[survivors], scores[survivors]

        true_boxes = _to_numpy(target['boxes'])
        true_labels = _to_numpy(target['labels'])
        true_centres = box_centres(true_boxes[true_labels == self.target_class])

        self.n_ground_truth += len(true_centres)
        self.gt_by_scanner[str(target.get('scanner', ''))] += len(true_centres)
        self._scores.append(scores)
        self._matched.append(match_image(centres, scores, true_centres, self.radius))
        self._scanners.append(np.full(len(scores), target.get('scanner', ''), dtype=object))

    def detections(self) -> Detections:
        if not self._scores:
            return Detections.empty()
        return Detections(
            scores=np.concatenate(self._scores),
            matched=np.concatenate(self._matched),
            n_ground_truth=self.n_ground_truth,
            scanners=np.concatenate(self._scanners),
        )

    def compute(self, threshold: Optional[float] = None) -> Dict[str, float]:
        pool = self.detections()
        best_f1, best_threshold = best_operating_point(pool)
        at = best_threshold if threshold is None else threshold
        metrics = counts_at(pool, at)
        metrics.update({
            'best_f1': best_f1,
            'best_threshold': best_threshold,
            'threshold': at,
            'ap': average_precision(pool),
            'loss': float(np.mean(self.losses)) if self.losses else float('nan'),
        })
        return metrics

    def per_scanner(self, threshold: float) -> Dict[str, Dict[str, float]]:
        pool = self.detections()
        results = {}
        for scanner in sorted(name for name in self.gt_by_scanner if name):
            mask = pool.scanners == scanner
            subset = Detections(pool.scores[mask], pool.matched[mask],
                                self.gt_by_scanner[scanner], pool.scanners[mask])
            results[scanner] = counts_at(subset, threshold)
        return results


def counts_at(pool: Detections, threshold: float) -> Dict[str, float]:
    keep = pool.scores >= threshold
    true_positives = int(pool.matched[keep].sum())
    false_positives = int(keep.sum()) - true_positives
    false_negatives = pool.n_ground_truth - true_positives

    precision = true_positives / (true_positives + false_positives) if keep.sum() else 0.0
    recall = true_positives / pool.n_ground_truth if pool.n_ground_truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {'f1': f1, 'precision': precision, 'recall': recall,
            'tp': true_positives, 'fp': false_positives, 'fn': false_negatives,
            'n_ground_truth': pool.n_ground_truth}


def threshold_grid(steps: int = 99) -> np.ndarray:
    return np.unique(np.round(np.linspace(0.01, 0.99, steps), 4))


def best_operating_point(pool: Detections, steps: int = 99) -> Tuple[float, float]:
    if len(pool.scores) == 0 or pool.n_ground_truth == 0:
        return 0.0, 0.5

    thresholds = threshold_grid(steps)
    scored = [(counts_at(pool, threshold)['f1'], threshold) for threshold in thresholds]
    return max(scored, key=lambda item: (item[0], -item[1]))


def average_precision(pool: Detections) -> float:
    if len(pool.scores) == 0 or pool.n_ground_truth == 0:
        return 0.0

    order = np.argsort(pool.scores)[::-1]
    hits = pool.matched[order].astype(np.float64)
    true_positives = np.cumsum(hits)
    false_positives = np.cumsum(1.0 - hits)

    recall = true_positives / pool.n_ground_truth
    precision = true_positives / np.maximum(true_positives + false_positives, 1e-9)

    precision = np.maximum.accumulate(precision[::-1])[::-1]
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[precision[0]], precision])
    return float(np.sum(np.diff(recall) * precision[1:]))


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)
