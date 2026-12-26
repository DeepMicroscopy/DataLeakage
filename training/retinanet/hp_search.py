import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from data.pipelines.midog import DetectionSpec, fold_loaders, test_loader
from preprocessing.midog.splits import load_split
from training.results import HISTORY_JSON
from training.retinanet.case_pool import collect, detections_dir, pool_path
from training.retinanet.external import external_part, load_fold
from training.retinanet.metrics import DEFAULT_RADIUS, counts_at
from training.retinanet.threshold import TEST, VAL
from training.retinanet.trainer import MODEL_BLOCK, run_directory
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

CONFIGS_JSON = 'midog_hp_configs.json'
RUNS = 'hp'

LR_RANGE = (3e-5, 1e-3)
WD_RANGE = (1e-6, 1e-2)

HP_GRID = {
    'scheduler': ['cosine', 'reduce_lr_on_plateau'],
    'batch_size': [4, 8, 16],
    'negative_ratio': [1.0, 3.0, 5.0],
    'colour_jitter': [0.0, 0.15, 0.3],
    'trainable_layers': [3, 4, 5],
}
HP_NAMES = ('lr', 'weight_decay', *HP_GRID)


def default_hparams() -> dict:
    get = config.get
    return {
        'lr': get(f'{MODEL_BLOCK}.optimizer.lr', 1e-4),
        'weight_decay': get(f'{MODEL_BLOCK}.optimizer.weight_decay', 1e-4),
        'scheduler': get(f'{MODEL_BLOCK}.scheduler.type', 'cosine'),
        'batch_size': get('midog.detector.loader.batch_size', 8),
        'negative_ratio': get('midog.detector.data.negative_ratio', 3.0),
        'colour_jitter': get('midog.detector.data.colour_jitter', 0.15),
        'trainable_layers': get('midog.detector.model.trainable_layers', 5),
    }


def sample_configs(n: int, seed: int) -> List[dict]:
    rng = np.random.default_rng(seed)
    log_uniform = lambda low, high: float(f'{10 ** rng.uniform(np.log10(low), np.log10(high)):.3g}')

    configs = [default_hparams()]
    for _ in range(n - 1):
        hp = {'lr': log_uniform(*LR_RANGE), 'weight_decay': log_uniform(*WD_RANGE)}
        hp.update({name: values[rng.integers(len(values))] for name, values in HP_GRID.items()})
        configs.append(hp)
    return configs


def configs_path() -> Path:
    return config.output_dir / CONFIGS_JSON


def write_configs(configs: List[dict], meta: dict) -> Path:
    path = refuse_existing(configs_path(), 'The RetinaNet configuration list')
    payload = {**meta, 'configs': [{'id': index, **hp} for index, hp in enumerate(configs)]}
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return path


def load_configs() -> List[dict]:
    path = configs_path()
    if not path.is_file():
        raise FileNotFoundError(f'No configurations at {path}; run midog-hp-configs first')
    return json.loads(path.read_text(encoding='utf-8'))['configs']


def hp_overrides(hp: dict) -> dict:
    return {
        f'{MODEL_BLOCK}.optimizer.lr': hp['lr'],
        f'{MODEL_BLOCK}.optimizer.weight_decay': hp['weight_decay'],
        f'{MODEL_BLOCK}.scheduler.type': hp['scheduler'],
        f'{MODEL_BLOCK}.checkpointing.save_interval': 0,
        'midog.detector.loader.batch_size': hp['batch_size'],
        'midog.detector.data.negative_ratio': hp['negative_ratio'],
        'midog.detector.data.colour_jitter': hp['colour_jitter'],
        'midog.detector.model.trainable_layers': hp['trainable_layers'],
    }


def hp_run_name(run_name: str, config_id: int) -> str:
    return f'{run_name}/{RUNS}/c{config_id:03d}'


def hp_run(name: str, cohort: str, split: str, fold: int) -> Path:
    return isolated(run_directory(name, cohort, split, fold))


def is_trained(run: Path) -> bool:
    return (run / HISTORY_JSON).is_file()


def predict_configs(
        cohort: str,
        split: str,
        names: Dict[int, str],
        target: Optional[str] = None,
        num_workers: Optional[int] = None,
        device: Optional[str] = None,
        splits_root: Optional[Path] = None,
        label: str = 'config'
) -> List[Path]:
    device = device or config.training_config['device']
    amp = config.get(f'{MODEL_BLOCK}.amp', True) and device.startswith('cuda')
    radius = config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS)

    spec = DetectionSpec.from_config(
        cohort=cohort, split=split, num_workers=num_workers,
        splits_root=splits_root or config.base_splits_dir, persistent_workers=False
    )
    plan = load_split(cohort, split, spec.splits_root)
    loaders = {TEST: test_loader(spec, plan)[0]}
    if target:
        loaders[target] = external_part(target, num_workers)[0]

    written = []
    for config_id, name in names.items():
        out_dir = detections_dir(cohort, name, split)
        for fold in range(plan.spec.k_folds):
            run = hp_run(name, cohort, split, fold)
            if not is_trained(run):
                logger.warning(f'Skipping {label} {config_id} fold {fold}: {run} is not trained to the end')
                continue
            todo = [part for part in (VAL, *loaders) if not pool_path(out_dir, fold, part).exists()]
            if not todo:
                continue

            model, threshold = load_fold(run, device)
            out_dir.mkdir(parents=True, exist_ok=True)
            for part in todo:
                loader = fold_loaders(spec, fold, plan).val if part == VAL else loaders[part]
                pool = collect(model, loader, device, amp, radius, threshold)
                written.append(pool.save(pool_path(out_dir, fold, part)))
                f1 = counts_at(pool.detections(), threshold)['f1']
                logger.result(
                    f'{label} {config_id} fold {fold} {part}',
                    f'F1 {f1:.4f} at the validation threshold {threshold:.2f} ({len(pool.cases)} cases)', width=36
                )
    return written
