from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from training.retinanet.metrics import DEFAULT_RADIUS, DetectionAccumulator, Detections
from utils.config import config
from utils.study import isolated


def detections_dir(cohort: str, run_name: str, split: str) -> Path:
    return isolated(config.output_dir / 'detections' / cohort / run_name / split)


def pool_path(directory: Path, fold: int, part: str) -> Path:
    return directory / f'fold{fold}__{part.replace("/", "-")}.npz'


@dataclass
class CasePool:
    scores: np.ndarray
    matched: np.ndarray
    case: np.ndarray
    cases: np.ndarray
    ground_truth: np.ndarray
    domains: np.ndarray
    val_threshold: float = float('nan')

    def detections(self, keep: Optional[np.ndarray] = None) -> Detections:
        owner = np.searchsorted(self.cases, self.case)

        if keep is None:
            return Detections(
                self.scores,
                self.matched,
                int(self.ground_truth.sum()),
                self.domains[owner].astype(object)
            )

        chosen = keep[owner]
        return Detections(
            self.scores[chosen],
            self.matched[chosen],
            int(self.ground_truth[keep].sum()),
            self.domains[owner][chosen].astype(object)
        )

    def save(self, path: Path) -> Path:
        partial = path.with_name(f'{path.stem}.partial.npz')
        np.savez_compressed(
            partial,
            scores=self.scores, matched=self.matched, case=self.case, cases=self.cases,
            ground_truth=self.ground_truth, domains=self.domains.astype(str),
            val_threshold=np.float64(self.val_threshold),
        )
        partial.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> 'CasePool':
        with np.load(path) as stored:
            return cls(
                scores=stored['scores'], matched=stored['matched'], case=stored['case'], cases=stored['cases'],
                ground_truth=stored['ground_truth'], domains=stored['domains'],
                val_threshold=float(stored['val_threshold']),
            )


class CaseAccumulator(DetectionAccumulator):
    def __init__(self, radius: float = DEFAULT_RADIUS):
        super().__init__(radius=radius)
        self._cases: List[np.ndarray] = []
        self.gt_by_case: Counter = Counter()
        self.domain_by_case: Dict[int, str] = {}

    def _update_one(self, prediction: dict, target: dict):
        before = self.n_ground_truth
        super()._update_one(prediction, target)
        case_id = int(target['case_id'])
        self._cases.append(np.full(len(self._scores[-1]), case_id, dtype=np.int64))
        self.gt_by_case[case_id] += self.n_ground_truth - before
        self.domain_by_case[case_id] = str(target.get('scanner', ''))

    def pool(self, val_threshold: float = float('nan')) -> CasePool:
        cases = sorted(self.gt_by_case)
        joined = lambda parts, dtype: np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)
        return CasePool(
            scores=joined(self._scores, np.float32),
            matched=joined(self._matched, bool),
            case=joined(self._cases, np.int64),
            cases=np.array(cases, dtype=np.int64),
            ground_truth=np.array([self.gt_by_case[case] for case in cases], dtype=np.int64),
            domains=np.array([self.domain_by_case[case] for case in cases], dtype=str),
            val_threshold=val_threshold,
        )


def collect(model, loader, device: str, amp: bool, radius: float, val_threshold: float) -> CasePool:
    accumulator = CaseAccumulator(radius=radius)
    with torch.no_grad():
        for images, targets in loader:
            images = [image.to(device, non_blocking=True) for image in images]
            with torch.amp.autocast('cuda', enabled=amp):
                predictions = model(images)
            accumulator.update(predictions, targets)
    return accumulator.pool(val_threshold)
