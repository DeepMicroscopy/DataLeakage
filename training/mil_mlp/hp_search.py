import copy
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from data.pipelines import MILSpec, bag_index, fold_loaders, pooled_bags, test_loader, to_device
from data.splits import load_split, write_split
from data.splits.grouping import stratified_buckets
from data.splits.manifest import MANIFEST_JSON, split_dir
from data.splits.schemes import GROUP_FIELD
from data.splits.spec import TEST, SplitPlan
from training.mil_mlp.cross_cohort import class_order, cohort_slug, target_bags
from training.mil_mlp.model import MILMLP
from training.mil_mlp.trainer import run_directory
from training.results import reports_dir
from training.utils import load_hyperparams
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

RANDOM, SWEEP = 'random', 'sweep'
PLANS = (RANDOM, SWEEP)

LR_RANGE = (1e-5, 1e-2)
WD_RANGE = (1e-6, 1e-2)
WD_ZERO = 0.2

HP_GRID = {
    'lr': [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    'weight_decay': [0.0, 1e-5, 1e-4, 1e-3, 1e-2],
    'optimizer': ['adam', 'adamw', 'sgd'],
    'batch_size': [16, 32, 64, 128],
    'patience': [3, 5, 10, 20, None],
    'scheduler': ['none', 'reduce_lr_on_plateau', 'cosine'],
    'hidden_dims': [[], [128], [512], [512, 256]],
    'dropout': [0.0, 0.1, 0.25, 0.5],
    'layer_norm': [True, False],
}
HP_NAMES = tuple(HP_GRID)
CONTINUOUS = ('lr', 'weight_decay')


def hp_label(name: str, value) -> str:
    if value is None:
        return 'off' if name == 'patience' else 'n/a'
    if name == 'hidden_dims':
        return '-'.join(map(str, value)) or 'linear'
    if isinstance(value, float):
        return f'{value:g}'
    return str(value)


def _conditional(hp: dict) -> dict:
    return {**hp, 'dropout': hp['dropout'] if hp['hidden_dims'] else None}


def default_hparams() -> dict:
    get = config.get
    return _conditional({
        'lr': get('mil_mlp.optimizer.lr', 3e-4),
        'weight_decay': get('mil_mlp.optimizer.weight_decay', 0.0),
        'optimizer': get('mil_mlp.optimizer.type', 'adamw'),
        'batch_size': get('mil.loader.pooled_batch_size', 64),
        'patience': get('mil_mlp.early_stopping.patience', 10) if get('mil_mlp.early_stopping.enabled', True) else None,
        'scheduler': get('mil_mlp.scheduler.type', 'cosine'),
        'hidden_dims': list(get('mil_mlp.model.hidden_dims', [512])),
        'dropout': get('mil_mlp.model.dropout', 0.25),
        'layer_norm': get('mil_mlp.model.layer_norm', True),
    })


def sample_configs(n: int, seed: int) -> List[dict]:
    rng = np.random.default_rng(seed)
    log_uniform = lambda low, high: float(f'{10 ** rng.uniform(np.log10(low), np.log10(high)):.3g}')
    pick = lambda name: copy.copy(HP_GRID[name][rng.integers(len(HP_GRID[name]))])

    configs = []
    for _ in range(n):
        hp = {name: pick(name) for name in HP_NAMES}
        hp['lr'] = log_uniform(*LR_RANGE)
        hp['weight_decay'] = 0.0 if rng.random() < WD_ZERO else log_uniform(*WD_RANGE)
        configs.append(_conditional(hp))
    return configs


def sweep_configs(names: Sequence[str]) -> List[dict]:
    default = default_hparams()
    configs = [{**default, 'varied': None}]
    for name in names:
        configs += [
            {**_conditional({**default, name: value}), 'varied': name}
            for value in HP_GRID[name] if value != default[name]
        ]
    return configs


def configs_path(plan: str) -> Path:
    return config.output_dir / f'hp_{plan}.json'


def write_configs(plan: str, configs: List[dict], meta: dict) -> Path:
    path = refuse_existing(configs_path(plan), f'The {plan} configuration list')
    payload = {'plan': plan, **meta, 'configs': [{'id': index, **hp} for index, hp in enumerate(configs)]}
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return path


def load_configs(plan: str) -> List[dict]:
    path = configs_path(plan)
    if not path.is_file():
        raise FileNotFoundError(f'No {plan} configurations at {path}; run hp-configs --plan {plan} first')
    return json.loads(path.read_text(encoding='utf-8'))['configs']


def hp_overrides(hp: dict, seed: int) -> dict:
    return {
        'mil_mlp.optimizer.lr': hp['lr'],
        'mil_mlp.optimizer.weight_decay': hp['weight_decay'],
        'mil_mlp.optimizer.type': hp['optimizer'],
        'mil.loader.pooled_batch_size': hp['batch_size'],
        'mil_mlp.early_stopping.enabled': hp['patience'] is not None,
        'mil_mlp.early_stopping.patience': hp['patience'] or config.get('mil_mlp.early_stopping.patience', 10),
        'mil_mlp.scheduler.type': hp['scheduler'],
        'mil_mlp.model.hidden_dims': hp['hidden_dims'],
        'mil_mlp.model.dropout': hp['dropout'] or 0.0,
        'mil_mlp.model.layer_norm': hp['layer_norm'],
        'mil.seed': seed,
        'mil_mlp.checkpointing.save_interval': 0,
        'mil_mlp.checkpointing.save_last': False,
    }


def hp_run_name(run_name: str, plan: str, config_id: int, seed: int) -> str:
    return f'{run_name}/{plan}/c{config_id:03d}/s{seed}'


def hp_runs(name: str, spec: MILSpec, folds: int) -> List[Path]:
    return [isolated(run_directory(name, spec.cohort, spec.encoder, spec.split, fold)) for fold in range(folds)]


def predictions_dir(spec: MILSpec, plan: str) -> Path:
    return reports_dir(cohort=spec.cohort, encoder=spec.encoder) / spec.split / plan


def predictions_path(spec: MILSpec, plan: str, config_id: int, seed: int, target: Optional[str] = None) -> Path:
    suffix = f'__{cohort_slug(target)}' if target else ''
    return isolated(predictions_dir(spec, plan) / f'c{config_id:03d}_s{seed}{suffix}.npz')


def refold(plan: SplitPlan, cohort: str, folds: int) -> SplitPlan:
    spec = replace(plan.spec, k_folds=folds)
    fold_of = stratified_buckets(plan.dev_rows, spec.split_by, folds, spec.stratify_by, spec.seed)
    field = GROUP_FIELD[spec.split_by]
    rows = [row if row['role'] == TEST else {**row, 'fold': fold_of[row[field]]} for row in plan.rows]
    return replace(plan, spec=spec, cohort_name=cohort, rows=rows)


def copy_split(cohort: str, split: str, folds: Optional[int] = None) -> Path:
    directory = isolated(split_dir(cohort, split))
    if (directory / MANIFEST_JSON).is_file():
        logger.warning(f'{cohort} / {split}: already in the study at {directory}, kept as is')
        return directory
    source = config.base_splits_dir / cohort / split
    plan = load_split(cohort, split, config.base_splits_dir)
    if folds and folds != plan.spec.k_folds:
        return write_split(
            refold(plan, cohort, folds), fields=list(plan.rows[0]),
            extra={'copied_from': str(source), 'refolded_from': plan.spec.k_folds}
        )
    shutil.copytree(source, directory, dirs_exist_ok=True)
    return directory


def prepare_cohort(cohort: str, encoder: str, split: str, folds: Optional[int] = None):
    logger.section(f'{cohort} / {encoder} / {split}')
    logger.result('Split', copy_split(cohort, split, folds))
    spec = MILSpec.from_config(cohort=cohort, encoder=encoder, split=split)
    pooled_bags(bag_index(spec), spec)


def _load(model: MILMLP, checkpoint: Path, device: str) -> MILMLP:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state['model_state_dict'])
    return model.to(device).eval()


@torch.no_grad()
def _predict(model: MILMLP, loader, device: str, order: Optional[List[int]] = None):
    bag_ids, labels, probs = [], [], []

    for batch in loader:
        batch = to_device(batch, device)
        logits = model(batch['features'], batch.get('mask'))

        if order is not None:
            logits = logits[:, order]

        probs.append(logits.softmax(-1).float().cpu().numpy())
        labels.append(batch['label'].cpu().numpy())
        bag_ids.extend(batch['bag_id'])

    return np.array(bag_ids), np.concatenate(labels), np.concatenate(probs)


def _save(path: Path, **arrays) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.stem}.partial.npz')
    np.savez_compressed(partial, **arrays)
    partial.replace(path)
    return path


def write_predictions(spec: MILSpec, checkpoints: List[Path], path: Path) -> Path:
    device = config.training_config['device']
    index = bag_index(spec, quiet=True)
    means = pooled_bags(index, spec, quiet=True)
    cases = {bag.bag_id: bag.case_id for bag in index.bags}
    model = MILMLP(means.embed_dim, len(index.classes), config.model_config)
    test = test_loader(index, spec, pooled=means)

    test_probs, oof = [], []
    for fold, checkpoint in enumerate(checkpoints):
        _load(model, checkpoint, device)
        test_ids, test_labels, probs = _predict(model, test, device)
        test_probs.append(probs)
        oof.append((fold, *_predict(model, fold_loaders(index, fold, spec, pooled=means).val, device)))

    return _save(
        path,
        classes=np.array(index.classes),
        test_bag_ids=test_ids,
        test_case_ids=np.array([cases[bag_id] for bag_id in test_ids]),
        test_labels=test_labels,
        test_probs=np.stack(test_probs),
        oof_fold=np.concatenate([np.full(len(ids), fold) for fold, ids, _, _ in oof]),
        oof_bag_ids=np.concatenate([ids for _, ids, _, _ in oof]),
        oof_labels=np.concatenate([labels for _, _, labels, _ in oof]),
        oof_probs=np.concatenate([probs for _, _, _, probs in oof]),
    )


def write_external(encoder: str, checkpoints: List[Path], target: str, target_split: str, path: Path) -> Path:
    device = config.training_config['device']
    index, spec, means = target_bags(target, encoder, target_split)
    source = load_hyperparams(checkpoints[0].parent)
    order = class_order(source['classes'], index.classes)
    cases = {bag.bag_id: bag.case_id for bag in index.bags}
    model = MILMLP(means.embed_dim, len(source['classes']), config.model_config)
    loader = test_loader(index, spec, pooled=means, bags=index.bags)

    probs = []
    for checkpoint in checkpoints:
        _load(model, checkpoint, device)
        bag_ids, labels, fold_probs = _predict(model, loader, device, order)
        probs.append(fold_probs)

    return _save(
        path,
        classes=np.array(index.classes),
        bag_ids=bag_ids,
        case_ids=np.array([cases[bag_id] for bag_id in bag_ids]),
        labels=labels,
        probs=np.stack(probs)
    )
