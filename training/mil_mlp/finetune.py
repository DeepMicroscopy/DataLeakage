import json
from dataclasses import dataclass, replace
from math import comb, prod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data.pipelines import (
    BagIndex, BagRef, Fold, MILSpec, PooledBags, PooledDataset, bag_index, build_loader, class_weights,
    collate_pooled, describe, pooled_bags,
)
from training.mil_mlp.cross_cohort import class_order, target_bags
from training.mil_mlp.hp_search import _save
from training.mil_mlp.model import MILMLP
from training.results import reports_dir
from training.utils import create_optimizer
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

STUDY = 'finetune_leakage'
DESIGN = 'joint-vs-sequential'
PLANS_SUBDIR = 'plans'
PREDICTIONS_SUBDIR = 'predictions'
BASE, TRAINED, TUNED = 'base', 'trained', 'tuned'

FROM_TRAIN, FROM_EXTERNAL = 'train', 'external'
ORIGINS = (FROM_TRAIN, FROM_EXTERNAL)

K_GRID = (5, 10, 20)
DRAWS = 10
LR_SCALE = 0.1
EPOCHS = 10
FOLDS = 3


def base_run_name(run_name: str, seed: int) -> str:
    return f'{run_name}/{BASE}/s{seed}'


def set_run_name(run_name: str, origin: str, k: int, draw: int, seed: int) -> str:
    return f'{run_name}/{origin}/k{k:02d}/d{draw:03d}/s{seed}'


def set_name(origin: str, k: int) -> str:
    return f'{origin}_k{k:02d}'


def plan_path(spec: MILSpec) -> Path:
    return config.output_dir / PLANS_SUBDIR / spec.cohort / spec.encoder / f'{spec.split}.json'


def results_dir(spec: MILSpec) -> Path:
    return reports_dir(cohort=spec.cohort, encoder=spec.encoder) / spec.split


def predictions_dir(spec: MILSpec) -> Path:
    return config.output_dir / PREDICTIONS_SUBDIR / spec.cohort / spec.encoder / spec.split


def predictions_path(spec: MILSpec, name: str, seed: int) -> Path:
    return isolated(predictions_dir(spec) / f'{name}_s{seed}.npz')


def by_case(bags: Sequence[BagRef]) -> Dict[str, List[BagRef]]:
    cases: Dict[str, List[BagRef]] = {}
    for bag in bags:
        cases.setdefault(bag.case_id, []).append(bag)
    return cases


def class_cases(bags: Sequence[BagRef], classes: Sequence[str]) -> Dict[str, List[str]]:
    labels = {case: {bag.label for bag in found} for case, found in by_case(bags).items()}
    return {
        name: sorted(case for case, found in labels.items() if found == {label})
        for label, name in enumerate(classes)
    }


def slide_sets(
        pools: List[Dict[str, List[str]]],
        origin: str,
        folds: int,
        k_grid: Sequence[int],
        draws: int,
        rng: np.random.Generator,
) -> List[dict]:
    smallest = min(len(cases) for pool in pools for cases in pool.values())
    out = []
    for k in sorted(set(k_grid)):
        if not 1 <= k <= smallest:
            raise ValueError(f'k={k} patients per class does not fit the {origin} pool, its smallest class has '
                             f'{smallest} patients')
        wanted = min(draws, min(prod(comb(len(cases), k) for cases in pool.values()) for pool in pools))
        seen = set()
        while len(seen) < wanted:
            cases = tuple(
                tuple(sorted(str(case) for names in pool.values() for case in rng.choice(names, size=k, replace=False)))
                for pool in pools
            )
            if cases in seen:
                continue
            per_fold = [list(pool) for pool in cases] * (folds // len(pools))
            out.append({'origin': origin, 'k': k, 'draw': len(seen), 'cases': per_fold})
            seen.add(cases)
    return out


def build_plan(
        spec: MILSpec,
        target: str,
        target_split: str,
        k_grid: Sequence[int],
        draws: int,
        lr_scale: float,
        epochs: int,
        seed: int,
) -> dict:
    index = bag_index(spec, quiet=True)
    target_index, _, _ = target_bags(target, spec.encoder, target_split)
    class_order(index.classes, target_index.classes)
    folds = index.spec.k_folds

    shared = sibling_plan(spec, target, target_split)
    if shared:
        logger.warning(f"Slide sets and fine-tuning settings taken from the {shared['encoder']} plan, so every "
                       f'encoder works on the same patients')
        plan = {**shared, 'encoder': spec.encoder}
    else:
        pools = {
            FROM_TRAIN: [class_cases(index.fold(fold)[0], index.classes) for fold in range(folds)],
            FROM_EXTERNAL: [class_cases(target_index.bags, target_index.classes)],
        }
        plan = {
            'design': DESIGN,
            'cohort': spec.cohort, 'encoder': spec.encoder, 'split': spec.split,
            'target_cohort': target, 'target_split': target_split,
            'folds': folds, 'draw_seed': seed, 'lr_scale': lr_scale, 'epochs': epochs,
            'draws': [
                draw for position, origin in enumerate(ORIGINS)
                for draw in slide_sets(
                    pools[origin], origin, folds, k_grid, draws,
                    np.random.default_rng([seed, position])
                )
            ],
        }
    slide_bags(index, target_index, plan)
    return {**plan, 'external_slides': len(target_index.bags)}


def _read_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding='utf-8'))
    if plan.get('design') != DESIGN:
        raise ValueError(
            f'{path} was written by an earlier design of this study (keep the fine-tuned model if it scores '
            f'better); move {config.output_dir} away and run ft-prepare again'
        )
    return plan


def sibling_plan(spec: MILSpec, target: str, target_split: str) -> Optional[dict]:
    for path in sorted((config.output_dir / PLANS_SUBDIR / spec.cohort).glob(f'*/{spec.split}.json')):
        plan = _read_plan(path)
        if plan['target_cohort'] == target and plan['target_split'] == target_split:
            return plan
    return None


def write_plan(spec: MILSpec, plan: dict) -> Path:
    path = refuse_existing(plan_path(spec), 'The fine-tuning plan')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    return path


def load_plan(spec: MILSpec) -> dict:
    path = plan_path(spec)
    if not path.is_file():
        raise FileNotFoundError(
            f'No fine-tuning plan at {path}; run ft-prepare --cohort {spec.cohort} --encoder {spec.encoder} '
            f'--split {spec.split} --target-cohort <external cohort> first'
        )
    return _read_plan(path)


def groups(plan: dict) -> List[Tuple[str, int]]:
    found = {(draw['origin'], draw['k']) for draw in plan['draws']}
    return sorted(found, key=lambda group: (ORIGINS.index(group[0]), group[1]))


def group_draws(plan: dict, origin: str, k: int) -> List[dict]:
    return [draw for draw in plan['draws'] if draw['origin'] == origin and draw['k'] == k]


def slide_bags(index: BagIndex, target_index: BagIndex, plan: dict) -> Dict[Tuple[str, int, int], List[List[BagRef]]]:
    folds = index.spec.k_folds
    if folds != plan['folds']:
        raise ValueError(f"The plan was drawn for {plan['folds']} folds, the split has {folds}")
    pools = {
        FROM_TRAIN: [by_case(index.fold(fold)[0]) for fold in range(folds)],
        FROM_EXTERNAL: [by_case(target_index.bags)] * folds,
    }
    where = {FROM_TRAIN: f'the training part of fold {{fold}} of {index.cohort}', FROM_EXTERNAL: target_index.cohort}

    out = {}
    for draw in plan['draws']:
        per_fold = []
        for fold, cases in enumerate(draw['cases']):
            pool = pools[draw['origin']][fold]
            missing = [case for case in cases if case not in pool]
            if missing:
                raise ValueError(
                    f"Patient {missing[0]} of the plan is not in {where[draw['origin']].format(fold=fold)}; the "
                    f'plan does not match the split, or this encoder has no features for them'
                )
            per_fold.append([bag for case in cases for bag in pool[case]])
        out[draw['origin'], draw['k'], draw['draw']] = per_fold
    return out


@dataclass
class Session:
    spec: MILSpec
    plan: dict
    index: BagIndex
    means: PooledBags
    target_index: BagIndex
    target_means: PooledBags
    order: List[int]
    sets: Dict[Tuple[str, int, int], List[List[BagRef]]]

    def pooled(self, origin: str) -> PooledBags:
        return self.means if origin == FROM_TRAIN else self.target_means

    def slides(self, origin: str, k: int, draw: int, fold: int) -> List[BagRef]:
        bags = self.sets[origin, k, draw][fold]
        if origin == FROM_TRAIN:
            return bags
        return [replace(bag, label=self.order[bag.label]) for bag in bags]


def open_session(spec: MILSpec, plan: dict) -> Session:
    index = bag_index(spec, quiet=True)
    means = pooled_bags(index, spec, quiet=True)
    target_index, _, target_means = target_bags(plan['target_cohort'], spec.encoder, plan['target_split'])
    if means.embed_dim != target_means.embed_dim:
        raise ValueError(f'{spec.cohort}: embed_dim {means.embed_dim} != {plan["target_cohort"]} '
                         f'{target_means.embed_dim}')
    return Session(
        spec=spec, plan=plan, index=index, means=means, target_index=target_index, target_means=target_means,
        order=class_order(index.classes, target_index.classes),
        sets=slide_bags(index, target_index, plan),
    )


def fold_data(session: Session, origin: str, k: int, draw: int, fold: int) -> Fold:
    spec = MILSpec.from_config(cohort=session.spec.cohort, encoder=session.spec.encoder, split=session.spec.split)
    spec = replace(spec, num_workers=0, persistent_workers=False)
    train, val = session.index.fold(fold)
    slides = session.slides(origin, k, draw, fold)

    if origin == FROM_TRAIN:
        held_out = {bag.bag_id for bag in slides}
        train = [bag for bag in train if bag.bag_id not in held_out]
        parts = [session.means.select(train)]
    else:
        parts = [session.means.select(train), session.target_means.select(slides)]
        train = train + slides

    dataset = PooledDataset(
        np.concatenate([matrix for matrix, _, _ in parts]),
        [label for _, labels, _ in parts for label in labels],
        [bag_id for _, _, bag_ids in parts for bag_id in bag_ids],
    )
    classes = session.index.classes
    return Fold(
        index=fold,
        train=build_loader(dataset, collate_pooled, spec.pooled_batch_size, shuffle=True, spec=spec),
        val=build_loader(session.means.dataset(val), collate_pooled, spec.pooled_batch_size, shuffle=False, spec=spec),
        classes=classes,
        embed_dim=session.means.embed_dim,
        weights=class_weights(train, len(classes)),
        train_stats=describe(train, classes),
        val_stats=describe(val, classes),
    )


@dataclass
class Vectors:
    features: torch.Tensor
    labels: np.ndarray
    bag_ids: np.ndarray
    case_ids: np.ndarray

    @property
    def targets(self) -> torch.Tensor:
        return torch.from_numpy(self.labels).long().to(self.features.device)


def vectors(means: PooledBags, bags: Sequence[BagRef], device: str) -> Vectors:
    matrix, labels, bag_ids = means.select(bags)
    return Vectors(
        features=torch.from_numpy(np.ascontiguousarray(matrix)).float().to(device),
        labels=np.array(labels, dtype=np.int64),
        bag_ids=np.array(bag_ids),
        case_ids=np.array([bag.case_id for bag in bags]),
    )


def fine_tune(model: MILMLP, tuning: Vectors, hp: dict, plan: dict, generator: torch.Generator) -> MILMLP:
    optimizer = create_optimizer(model, hp['optimizer'], hp['lr'] * plan['lr_scale'], hp['weight_decay'])
    clip = config.training_config['gradient_clip_max_norm']
    targets = tuning.targets

    model.train()
    for _ in range(plan['epochs']):
        permutation = torch.randperm(len(targets), generator=generator).to(targets.device)
        for start in range(0, len(targets), hp['batch_size']):
            rows = permutation[start:start + hp['batch_size']]
            loss = F.cross_entropy(model(tuning.features[rows]), targets[rows])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def _probs(model: MILMLP, features: torch.Tensor, order=None) -> np.ndarray:
    logits = model(features)
    if order is not None:
        logits = logits[:, order]
    return logits.softmax(-1).float().cpu().numpy()


def _state(checkpoint: Path, device: str) -> dict:
    return torch.load(checkpoint, map_location=device, weights_only=False)['model_state_dict']


class Scorer:
    def __init__(self, session: Session):
        self.session = session
        self.device = config.training_config['device']
        index, means = session.index, session.means
        self.test = vectors(means, index.test, self.device)
        self.vals = [vectors(means, index.fold(fold)[1], self.device) for fold in range(index.spec.k_folds)]
        self.external = vectors(session.target_means, session.target_index.bags, self.device)
        self.model = MILMLP(means.embed_dim, len(index.classes), config.model_config).to(self.device)

    def state(self, checkpoint: Path) -> dict:
        return _state(checkpoint, self.device)

    def predict(self, state: dict, fold: int, tuning: Optional[Vectors] = None, hp: Optional[dict] = None,
                generator: Optional[torch.Generator] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.model.load_state_dict(state)
        if tuning is not None:
            fine_tune(self.model, tuning, hp, self.session.plan, generator)
        self.model.eval()
        return (
            _probs(self.model, self.test.features),
            _probs(self.model, self.vals[fold].features),
            _probs(self.model, self.external.features, self.session.order),
        )


def _stacked(prefix: str, outputs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]) -> dict:
    return {
        f'{prefix}_test_probs': np.stack([np.stack([fold[0] for fold in draw]) for draw in outputs]),
        f'{prefix}_oof_probs': np.stack([np.concatenate([fold[1] for fold in draw]) for draw in outputs]),
        f'{prefix}_ext_probs': np.stack([np.stack([fold[2] for fold in draw]) for draw in outputs]),
    }


def write_base(scorer: Scorer, seed: int, checkpoints: List[Path]) -> Path:
    session = scorer.session
    test, vals, external = scorer.test, scorer.vals, scorer.external
    outputs = [scorer.predict(scorer.state(checkpoint), fold) for fold, checkpoint in enumerate(checkpoints)]
    return _save(
        predictions_path(session.spec, BASE, seed),
        classes=np.array(session.index.classes),
        test_bag_ids=test.bag_ids, test_case_ids=test.case_ids, test_labels=test.labels,
        test_probs=np.stack([out[0] for out in outputs]),
        oof_fold=np.concatenate([np.full(len(val.labels), fold) for fold, val in enumerate(vals)]),
        oof_bag_ids=np.concatenate([val.bag_ids for val in vals]),
        oof_labels=np.concatenate([val.labels for val in vals]),
        oof_probs=np.concatenate([out[1] for out in outputs]),
        ext_classes=np.array(session.target_index.classes),
        ext_bag_ids=external.bag_ids, ext_case_ids=external.case_ids, ext_labels=external.labels,
        ext_probs=np.stack([out[2] for out in outputs]),
    )


def write_group(
        scorer: Scorer,
        hp: dict,
        origin: str,
        k: int,
        seed: int,
        base: List[Path],
        trained: Dict[int, List[Path]],
) -> Path:
    session = scorer.session
    draws = group_draws(session.plan, origin, k)
    base_states = [scorer.state(checkpoint) for checkpoint in base]

    slides, trained_outputs, tuned_outputs = [], [], []
    for draw in draws:
        number = draw['draw']
        per_fold = [session.slides(origin, k, number, fold) for fold in range(len(base))]
        from_training, fine_tuned = [], []
        for fold, bags in enumerate(per_fold):
            state = scorer.state(trained[number][fold])
            from_training.append(scorer.predict(state, fold))

            attempt_seed = (seed * 1_000_003 + ORIGINS.index(origin) * 500_009 + k * 10_007 + number * 101 + fold)
            torch.manual_seed(attempt_seed)
            fine_tuned.append(scorer.predict(
                state if origin == FROM_TRAIN else base_states[fold], fold,
                vectors(session.pooled(origin), bags, scorer.device), hp,
                torch.Generator().manual_seed(attempt_seed),
            ))
        slides.append([len(bags) for bags in per_fold])
        trained_outputs.append(from_training)
        tuned_outputs.append(fine_tuned)

    path = _save(
        predictions_path(session.spec, set_name(origin, k), seed),
        draws=np.array([draw['draw'] for draw in draws]),
        slides=np.array(slides),
        **_stacked(TRAINED, trained_outputs),
        **_stacked(TUNED, tuned_outputs),
    )
    logger.result(f'{origin} k={k}', f'{len(draws)} draws x {len(base)} folds, '
                                     f'{np.min(slides)}-{np.max(slides)} slides per set')
    return path
