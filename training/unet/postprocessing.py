from dataclasses import dataclass, field
from typing import List, Sequence

import cv2
import numpy as np

from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES

MIN_IMPROVEMENT = 1e-5
CONNECTIVITY = 8


def remove_all_but_largest_component(
        mask: np.ndarray,
        background: int = 0
) -> np.ndarray:
    binary = (mask != background).astype(np.uint8)
    if not binary.any():
        return mask

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, CONNECTIVITY)
    if count <= 2:
        return mask

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = mask.copy()
    out[(labels != largest) & (labels != 0)] = background
    return out


def _apply_foreground_rule(segmentation: np.ndarray) -> np.ndarray:
    foreground = (segmentation != BACKGROUND).astype(np.uint8)
    if not foreground.any():
        return segmentation

    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, CONNECTIVITY)

    if count <= 2: return segmentation

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = segmentation.copy()
    out[(labels != largest) & (labels != 0)] = BACKGROUND
    return out


def _apply_class_rule(segmentation: np.ndarray, class_index: int) -> np.ndarray:
    binary = (segmentation == class_index).astype(np.uint8)
    if not binary.any(): return segmentation

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, CONNECTIVITY)
    if count <= 2:
        return segmentation

    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = segmentation.copy()
    out[(labels != largest) & (labels != 0) & (segmentation == class_index)] = BACKGROUND
    return out


@dataclass
class PostprocessingPlan:
    keep_largest_foreground: bool = False
    keep_largest_per_class: List[int] = field(default_factory=list)
    baseline_dice: float = 0.0
    final_dice: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.keep_largest_foreground or bool(self.keep_largest_per_class)

    def to_dict(self) -> dict:
        return {
            'keep_largest_foreground': self.keep_largest_foreground,
            'keep_largest_per_class': list(self.keep_largest_per_class),
            'baseline_dice': self.baseline_dice,
            'final_dice': self.final_dice,
        }

    @classmethod
    def from_dict(cls, values: dict) -> 'PostprocessingPlan':
        return cls(
            keep_largest_foreground=bool(values.get('keep_largest_foreground', False)),
            keep_largest_per_class=[int(v) for v in values.get('keep_largest_per_class', [])],
            baseline_dice=float(values.get('baseline_dice', 0.0)),
            final_dice=float(values.get('final_dice', 0.0)),
        )

    def report(self) -> List[str]:
        if not self.enabled:
            return [
                f'No postprocessing adopted (baseline dice {self.baseline_dice:.4f}); no rule cleared the {MIN_IMPROVEMENT:g} improvement threshold.'
            ]
        lines = [f'Baseline dice {self.baseline_dice:.4f} -> {self.final_dice:.4f}']
        if self.keep_largest_foreground:
            lines.append('  keep largest foreground component')
        for index in self.keep_largest_per_class:
            lines.append(f'  keep largest component of {INDEX_NAMES.get(index, index)}')
        return lines


def apply_postprocessing(
        segmentation: np.ndarray,
        plan: PostprocessingPlan
) -> np.ndarray:
    if plan.keep_largest_foreground:
        segmentation = _apply_foreground_rule(segmentation)
    for index in plan.keep_largest_per_class:
        segmentation = _apply_class_rule(segmentation, index)
    return segmentation


def _global_dice(
        predictions: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        num_classes: int
) -> float:
    true_positive = np.zeros(num_classes, dtype=np.int64)
    predicted = np.zeros(num_classes, dtype=np.int64)
    actual = np.zeros(num_classes, dtype=np.int64)

    for prediction, target in zip(predictions, targets):
        for index in range(1, num_classes):
            p = prediction == index
            t = target == index
            true_positive[index] += int(np.count_nonzero(p & t))
            predicted[index] += int(np.count_nonzero(p))
            actual[index] += int(np.count_nonzero(t))

    seen = actual > 0
    if not seen.any():
        return float('nan')
    denominator = actual[seen] + predicted[seen]
    dice = np.where(denominator > 0, 2 * true_positive[seen] / np.maximum(denominator, 1), 0.0)
    return float(np.mean(dice))


def determine_postprocessing(
        predictions: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        num_classes: int,
        min_improvement: float = MIN_IMPROVEMENT,
) -> PostprocessingPlan:
    if len(predictions) != len(targets):
        raise ValueError(f'{len(predictions)} predictions but {len(targets)} targets')
    if not predictions:
        raise ValueError('determine_postprocessing needs at least one case')

    predictions = [np.asarray(p) for p in predictions]
    targets = [np.asarray(t) for t in targets]

    baseline = _global_dice(predictions, targets, num_classes)
    plan = PostprocessingPlan(baseline_dice=baseline, final_dice=baseline)
    current = predictions
    best = baseline

    candidate = [_apply_foreground_rule(p) for p in current]
    score = _global_dice(candidate, targets, num_classes)
    if score > best + min_improvement:
        plan.keep_largest_foreground = True
        current, best = candidate, score

    for index in range(1, num_classes):
        candidate = [_apply_class_rule(p, index) for p in current]
        score = _global_dice(candidate, targets, num_classes)
        if score > best + min_improvement:
            plan.keep_largest_per_class.append(index)
            current, best = candidate, score

    plan.final_dice = best
    return plan
