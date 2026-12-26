import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from data.pipelines.midog import DetectionSpec, fold_loaders, test_loader
from preprocessing.midog.splits import load_split
from training.retinanet.case_pool import collect, detections_dir, pool_path
from training.retinanet.evaluation import BEST_CKPT, fold_model_spec
from training.retinanet.external import external_part
from training.retinanet.metrics import DEFAULT_RADIUS, threshold_grid
from training.retinanet.model import build_retinanet
from training.retinanet.trainer import MODEL_BLOCK
from utils.config import config
from utils.logger import logger

VAL = 'val'
TEST = 'test'

SCORE_FLOOR = 0.001
DETECTIONS_PER_PATCH = 1000
CANDIDATES_PER_LEVEL = 50000
COVERAGE_JSON = 'coverage.json'
GRID = np.unique(np.concatenate([np.round(np.arange(1, 10) / 1000, 4), threshold_grid()]))


def clean_run_directory(model_name: str, cohort: str, split: str, fold: int) -> Path:
    return config.base_checkpoint_dir / model_name / cohort / split / f'fold{fold}'


def full_detections_dir(cohort: str, model_name: str, split: str) -> Path:
    return detections_dir(cohort, model_name, f'{split}__floor-{SCORE_FLOOR}')


def load_unfiltered(run: Path, device: str):
    checkpoint = torch.load(run / BEST_CKPT, map_location=device, weights_only=False)
    model = build_retinanet(fold_model_spec(run))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.score_thresh = SCORE_FLOOR
    model.detections_per_img = DETECTIONS_PER_PATCH
    model.topk_candidates = CANDIDATES_PER_LEVEL
    return model.to(device).eval()


class CapWatch:
    def __init__(self, model):
        self.score = 0.0
        self.handle = model.register_forward_hook(self._look)

    def _look(self, model, inputs, outputs):
        for output in outputs:
            if len(output['scores']) >= model.detections_per_img:
                self.score = max(self.score, float(output['scores'].min()))


def load_coverage(directory: Path) -> Dict[str, float]:
    path = directory / COVERAGE_JSON
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def predict_pools(
        split: str,
        target: Optional[str] = None,
        num_workers: Optional[int] = None,
        device: Optional[str] = None
) -> List[Path]:
    model_name = config.training_config['model_name']
    device = device or config.training_config['device']
    amp = config.get(f'{MODEL_BLOCK}.amp', True) and device.startswith('cuda')
    radius = config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS)

    spec = DetectionSpec.from_config(split=split, num_workers=num_workers, splits_root=config.base_splits_dir)
    plan = load_split(spec.cohort, split, spec.splits_root)
    out_dir = full_detections_dir(spec.cohort, model_name, split)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [clean_run_directory(model_name, spec.cohort, split, fold) for fold in range(plan.spec.k_folds)]
    missing = [str(run) for run in runs if not (run / BEST_CKPT).is_file()]
    if missing:
        raise FileNotFoundError(f'No {BEST_CKPT} in {missing}')

    loaders = {VAL: None, TEST: test_loader(spec, plan)}
    if target:
        loaders[target] = external_part(target, num_workers)
    for part, loaded in loaders.items():
        if loaded:
            stats = loaded[1]
            logger.info(
                f'{part}: {stats["patches"]:,} patches | {stats["cases"]} cases | {stats["mitoses"]} mitoses | {stats["scanners"]}'
            )

    written = []
    for fold, run in enumerate(runs):
        todo = [part for part in loaders if not pool_path(out_dir, fold, part).exists()]
        if not todo:
            logger.info(f'Fold {fold}: every detection file exists, skipped')
            continue

        model = load_unfiltered(run, device)
        for part in todo:
            loader = fold_loaders(spec, fold, plan).val if part == VAL else loaders[part][0]
            watch = CapWatch(model)
            pool = collect(model, loader, device, amp, radius, float('nan'))
            watch.handle.remove()
            path = pool_path(out_dir, fold, part)
            coverage = {**load_coverage(out_dir), path.stem: round(watch.score, 6)}
            (out_dir / COVERAGE_JSON).write_text(json.dumps(coverage, indent=2) + '\n', encoding='utf-8')
            written.append(pool.save(path))
            lowest = f'{pool.scores.min():.4f}' if len(pool.scores) else 'none'
            logger.result(
                f'fold {fold} {part}',
                f'{len(pool.scores):,} detections in {len(pool.cases)} cases, lowest score {lowest}, '
                f'complete above {max(watch.score, SCORE_FLOOR):.4f}', width=32)
    return written
