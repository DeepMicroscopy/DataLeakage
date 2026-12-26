import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from data.pipelines.midog import DetectionSpec, fold_loaders, test_loader
from preprocessing.midog.reroll import refold_plan
from preprocessing.midog.splits import MANIFEST_JSON, load_split, split_dir, write_split
from training.mil_mlp.hp_analysis import write_csv
from training.mil_mlp.val_absorb import (
    CLEAN, CONDITIONS, DEFAULT_ORIGIN, HP_STUDY, POOLS_SUBDIR, REFIT, STUDY, checkpoint_name, print_selection,
    print_summary, refit_epochs, selection_rows, study_output, summary_rows, top_hp_configs, write_condition_plot,
    write_selection_plot,
)
from training.results import load_run, reports_dir
from training.retinanet.case_pool import CasePool, collect, detections_dir, pool_path
from training.retinanet.external import external_part, load_fold
from training.retinanet.hp_analysis import F1, METRICS, drop_partial_external, run_scores
from training.retinanet.hp_search import CONFIGS_JSON, HP_NAMES, default_hparams, hp_overrides, hp_run, is_trained
from training.retinanet.metrics import DEFAULT_RADIUS, counts_at
from training.retinanet.study_ci import interval_row, mean_series, print_intervals, run_samples
from training.retinanet.threshold import TEST, VAL
from training.retinanet.trainer import MODEL_BLOCK
from training.utils import load_hyperparams
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

BASE_SPLIT = 'scanner-wise'
DEFAULT_CONFIG = 0
TOP = 10
FOLDS = 3


def prepare_split(cohort: str, split: str, folds: int) -> Path:
    directory = isolated(split_dir(cohort, split))
    if (directory / MANIFEST_JSON).is_file():
        logger.warning(f'{cohort} / {split}: already in the study at {directory}, kept as is')
        return directory
    base = load_split(cohort, split, config.base_splits_dir)
    plan = base if folds == base.spec.k_folds else refold_plan(base, folds)
    return write_split(plan, extra={
        'copied_from': str(config.base_splits_dir / cohort / split), 'refolded_from': base.spec.k_folds,
    })


def hp_runs_csv(cohort: str, split: str, run_name: str) -> Path:
    return study_output(HP_STUDY) / 'results' / cohort / f'{run_name}_{split}_hp_runs.csv'


def pool_configs(cohort: str, split: str, run_name: str, top: int) -> List[dict]:
    configs_path, runs_csv = study_output(HP_STUDY) / CONFIGS_JSON, hp_runs_csv(cohort, split, run_name)
    if not configs_path.is_file():
        raise FileNotFoundError(f'No hyperparameter configs at {configs_path}')
    if not runs_csv.is_file():
        raise FileNotFoundError(f'No hyperparameter scores at {runs_csv}; run midog-hp-predict and midog-hp-analyze first')
    source = {entry['id']: entry for entry in json.loads(configs_path.read_text(encoding='utf-8'))['configs']}

    default = default_hparams()
    if any(source[DEFAULT_CONFIG][name] != default[name] for name in HP_NAMES):
        raise ValueError(f'Config {DEFAULT_CONFIG} of the {HP_STUDY} study is no longer the config.yaml default')

    ranked = top_hp_configs(runs_csv, len(source), f'val_{F1}')
    scores = dict(ranked)
    if len(scores) < len(source):
        raise ValueError(
            f'Only {len(scores)} of {len(source)} hyperparameter configs are scored in {runs_csv}; '
            f'finish midog-hp-predict and midog-hp-analyze before the pool is picked'
        )

    best = [config_id for config_id, _ in ranked if config_id != DEFAULT_CONFIG][:top]
    return [
        {
            'id': index,
            'origin': DEFAULT_ORIGIN if hp_config == DEFAULT_CONFIG else HP_STUDY,
            'hp_config': hp_config,
            'hp_val_f1': round(scores[hp_config], 6),
            **{name: source[hp_config][name] for name in HP_NAMES},
        }
        for index, hp_config in enumerate([DEFAULT_CONFIG, *best])
    ]


def pool_json(cohort: str, split: str) -> Path:
    return config.output_dir / POOLS_SUBDIR / cohort / f'{split}.json'


def write_pool(cohort: str, split: str, pool: List[dict], meta: dict) -> Path:
    path = refuse_existing(pool_json(cohort, split), 'The configuration pool')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, 'configs': pool}, indent=2) + '\n', encoding='utf-8')
    return path


def load_pool(cohort: str, split: str) -> List[dict]:
    path = pool_json(cohort, split)
    if not path.is_file():
        raise FileNotFoundError(f'No configuration pool at {path}; run midog-va-configs --split {split} first')
    return json.loads(path.read_text(encoding='utf-8'))['configs']


def va_run_name(run_name: str, condition: str, config_id: int, seed: int) -> str:
    return f'{run_name}/{condition}/c{config_id:03d}/s{seed}'


def train_folds(condition: str, folds: int) -> List[int]:
    return [0] if condition == REFIT else list(range(folds))


def va_runs(name: str, condition: str, cohort: str, split: str, folds: int) -> List[Path]:
    return [hp_run(name, cohort, split, 0 if condition == REFIT else fold) for fold in range(folds)]


def clean_setting(runs: List[Path]) -> Tuple[int, float]:
    missing = [str(run) for run in runs if not is_trained(run)]
    if missing:
        raise FileNotFoundError(f'The refit needs every clean fold first, not trained to the end: {missing}')
    results = [load_run(run) for run in runs]
    thresholds = [result.history['val_best_threshold'][result.best_epoch - 1] for result in results]
    return refit_epochs(runs), float(np.median(thresholds))


def overrides(hp: dict, seed: int, condition: str, epochs: Optional[int] = None) -> dict:
    values = {**hp_overrides(hp), 'midog.detector.seed': seed}
    if condition == CLEAN:
        return values
    values['midog.detector.absorb_val'] = True
    if condition == REFIT:
        if epochs is None:
            raise ValueError('The refit needs the epoch count taken from the clean runs')
        values[f'{MODEL_BLOCK}.early_stopping.enabled'] = False
        values[f'{MODEL_BLOCK}.checkpointing.save_best'] = False
        values[f'{MODEL_BLOCK}.num_epochs'] = epochs
    return values


def predict(
        cohort: str,
        split: str,
        condition: str,
        name: str,
        threshold: Optional[float] = None,
        target: Optional[str] = None,
        num_workers: Optional[int] = None,
        device: Optional[str] = None
) -> List[Path]:
    if condition == REFIT and threshold is None:
        raise ValueError('The refit needs the score threshold taken from the clean runs')
    device = device or config.training_config['device']
    amp = config.get(f'{MODEL_BLOCK}.amp', True) and device.startswith('cuda')
    radius = config.get(f'{MODEL_BLOCK}.match_radius', DEFAULT_RADIUS)

    spec = DetectionSpec.from_config(cohort=cohort, split=split, num_workers=num_workers, persistent_workers=False)
    plan = load_split(cohort, split)
    out_dir = detections_dir(cohort, name, split)
    held_out = [TEST] + ([target] if target else [])

    loaders, written = {}, []
    for fold, run in enumerate(va_runs(name, condition, cohort, split, plan.spec.k_folds)):
        todo = [part for part in (VAL, *held_out) if not pool_path(out_dir, fold, part).exists()]
        if not todo:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        model, own_threshold = load_fold(run, device, checkpoint_name(condition))
        cutoff = own_threshold if threshold is None else threshold

        for part in todo:
            path = pool_path(out_dir, fold, part)
            if condition == REFIT and fold and part != VAL:
                written.append(CasePool.load(pool_path(out_dir, 0, part)).save(path))
                continue
            if part == VAL:
                loader = fold_loaders(spec, fold, plan).val
            else:
                if part not in loaders:
                    loaders[part] = (test_loader(spec, plan) if part == TEST else external_part(part, num_workers))[0]
                loader = loaders[part]
            pool = collect(model, loader, device, amp, radius, cutoff)
            written.append(pool.save(path))
            logger.result(
                f'{condition} fold {fold} {part}',
                f"F1 {counts_at(pool.detections(), cutoff)['f1']:.4f} at threshold {cutoff:.2f} "
                f'({len(pool.cases)} cases)', width=36
            )
    return written


def load_runs(cohort: str, split: str, pool: List[dict], run_name: str, target: Optional[str] = None) -> List[dict]:
    folds = load_split(cohort, split).spec.k_folds
    test_seed = config.get('midog.splits.test_seed', 1234)
    configs = {entry['id']: entry for entry in pool}

    rows = []
    for condition in CONDITIONS:
        root = detections_dir(cohort, f'{run_name}/{condition}', split).parent
        for directory in sorted(root.glob(f'c*/s*/{split}')):
            seed, config_id = int(directory.parent.name[1:]), int(directory.parent.parent.name[1:])
            scores = run_scores(directory, folds, test_seed, target, f'{condition} config {config_id} seed {seed}')
            if not scores:
                continue
            hp, epochs = configs[config_id], ''
            if condition == REFIT:
                run = hp_run(va_run_name(run_name, condition, config_id, seed), cohort, split, 0)
                epochs = (load_hyperparams(run) or {}).get('num_epochs', '')
            rows.append({
                'condition': condition, 'config': config_id, 'seed': seed,
                'origin': hp['origin'], 'hp_config': hp['hp_config'],
                **{key: hp[key] for key in HP_NAMES}, 'refit_epochs': epochs, **scores,
            })
    if not rows:
        raise FileNotFoundError(f'No complete runs of {run_name} for {cohort} / {split}; run midog-va-train first')
    return drop_partial_external(rows, target)


def case_intervals(
        rows: List[dict],
        cohort: str,
        split: str,
        run_name: str,
        target: Optional[str],
        resamples: int,
        seed: int
) -> List[dict]:
    directories = {
        (row['condition'], row['config'], row['seed']):
            detections_dir(cohort, va_run_name(run_name, row['condition'], row['config'], row['seed']), split)
        for row in rows
    }
    runs = {condition: {key[1:] for key in directories if key[0] == condition} for condition in CONDITIONS}
    folds = load_split(cohort, split).spec.k_folds

    out = []
    for (metric, side), samples in run_samples(directories, folds, target, resamples, seed).items():
        mean_of = lambda condition, pairs: mean_series(samples, [(condition, *pair) for pair in sorted(pairs)])
        for condition in CONDITIONS:
            if runs[condition]:
                out.append(interval_row(
                    metric, side, condition, len(runs[condition]), mean_of(condition, runs[condition])))
        for condition in CONDITIONS:
            shared = runs[condition] & runs[CLEAN]
            if condition != CLEAN and shared:
                out.append(interval_row(
                    metric, side, f'{condition}-{CLEAN}', len(shared),
                    mean_of(condition, shared) - mean_of(CLEAN, shared)))
    return out


def analyze(
        cohort: str,
        split: str,
        pool: List[dict],
        run_name: str,
        target: Optional[str] = None,
        resamples: int = 1000,
        seed: int = 0
) -> List[Path]:
    rows = load_runs(cohort, split, pool, run_name, target)
    external = target if any(key.startswith('external_') for key in rows[0]) else None
    counts = {condition: sum(row['condition'] == condition for row in rows) for condition in CONDITIONS}
    logger.result('Runs', '  '.join(f'{condition} {count}' for condition, count in counts.items()))
    logger.result('External', external or 'not scored')

    directory = isolated(reports_dir(cohort=cohort) / split)
    stem = f'{run_name}_{STUDY}' + (f'__{external.replace("/", "-")}' if external else '')
    heading = f'{run_name} | {cohort} | {split}'
    rng = np.random.default_rng(seed)
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    summary = [row for metric in METRICS for row in summary_rows(rows, metric, resamples, rng)]
    for metric in METRICS:
        print_summary(summary, metric)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))
    paths.append(write_condition_plot(
        summary, METRICS, f'{heading} | validation vs held out per condition', directory / f'{stem}_conditions.png'
    ))

    selection = [row for metric in METRICS for row in selection_rows(rows, metric)]
    for metric in METRICS:
        print_selection(selection, metric)
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(write_selection_plot(
        selection, METRICS, f'{heading} | picked config, validation vs held out', directory / f'{stem}_selection.png'
    ))

    intervals = case_intervals(rows, cohort, split, run_name, external, resamples, seed)
    print_intervals(intervals)
    paths.append(write_csv(intervals, directory / f'{stem}_ci.csv'))
    return [path for path in paths if path]
