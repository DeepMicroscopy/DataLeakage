import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from data.pipelines.scc import SegmentationSpec
from preprocessing.scc.splits import load_split
from training.mil_mlp.hp_analysis import write_csv
from training.mil_mlp.val_absorb import (
    CLEAN, CONDITIONS, DEFAULT_ORIGIN, FINAL_CKPT, HP_STUDY, LEAKY, POOLS_SUBDIR, REFIT, STUDY, print_selection,
    selection_rows, study_output, summary_rows, write_condition_plot, write_selection_plot,
)
from training.results import reports_dir
from training.unet.hp_analysis import METRIC, foreground_dice
from training.unet.hp_search import CONFIGS_JSON, HP_NAMES, RUNS, best_checkpoints, default_hparams, hp_run
from training.unet.study_eval import (
    Counts, Pair, fold_counts, load_catch_counts, load_test_counts, other_study_catch_dir, run_slides_dir,
    study_catch_dir, write_catch_ci, write_test_ci,
)
from utils.config import config
from utils.logger import logger
from utils.study import isolated, refuse_existing

ABSORBED = 'absorb'
DEFAULT_CONFIG = 0
TOP = 9
FOLDS = 3


def hp_predictions_dir(cohort: str, split: str) -> Path:
    return study_output(HP_STUDY) / 'results' / cohort / split / RUNS


def hp_predictions_path(cohort: str, split: str, hp_config: int) -> Path:
    return hp_predictions_dir(cohort, split) / f'c{hp_config:03d}.npz'


def fold_mean_dice(matrices: np.ndarray) -> float:
    return float(np.mean([foreground_dice(matrix) for matrix in matrices]))


def condition_scores(record: Dict[str, np.ndarray]) -> dict:
    return {
        f'val_{METRIC}': fold_mean_dice(record['val_confusion']),
        f'test_{METRIC}': fold_mean_dice(record['test_fold_confusion'].sum(axis=1)),
        f'ensemble_{METRIC}': foreground_dice(record['test_confusion'].sum(axis=0)),
    }


def hp_val_scores(cohort: str, split: str) -> Dict[int, float]:
    directory = hp_predictions_dir(cohort, split)
    scores = {
        int(path.stem[1:]): fold_mean_dice(np.load(path)['val_confusion'])
        for path in sorted(directory.glob('c*.npz')) if not path.stem.endswith('.partial')
    }
    if not scores:
        raise FileNotFoundError(
            f'No hyperparameter predictions under {directory}; run scc-hp-predict in the {HP_STUDY} study first')
    return {config_id: score for config_id, score in scores.items() if np.isfinite(score)}


def check_same_folds(cohort: str, split: str):
    key = lambda plan: sorted((row['slide_key'], row['role'], row['fold']) for row in plan.rows)
    own = load_split(cohort, split)
    clean = load_split(cohort, split, config.base_splits_dir / HP_STUDY)
    if key(own) != key(clean):
        raise ValueError(
            f'{cohort} / {split} is dealt differently in {STUDY} and {HP_STUDY}; the clean runs would not match')


def pool_configs(cohort: str, split: str, top: int) -> List[dict]:
    path = study_output(HP_STUDY) / CONFIGS_JSON
    if not path.is_file():
        raise FileNotFoundError(f'No hyperparameter configs at {path}')
    source = {entry['id']: entry for entry in json.loads(path.read_text(encoding='utf-8'))['configs']}

    default = default_hparams()
    if any(source[DEFAULT_CONFIG][name] != default[name] for name in HP_NAMES):
        raise ValueError(f'Config {DEFAULT_CONFIG} of the {HP_STUDY} study is no longer the config.yaml default')
    check_same_folds(cohort, split)

    scores = hp_val_scores(cohort, split)
    if DEFAULT_CONFIG not in scores:
        raise FileNotFoundError(f'The default config has no predictions in the {HP_STUDY} study yet')
    ranked = sorted((config_id for config_id in scores if config_id != DEFAULT_CONFIG), key=lambda i: -scores[i])

    pool = []
    for hp_config in [DEFAULT_CONFIG, *ranked[:top]]:
        pool.append({
            'id': len(pool),
            'origin': DEFAULT_ORIGIN if hp_config == DEFAULT_CONFIG else HP_STUDY,
            'hp_config': hp_config,
            'hp_val_dice': round(scores[hp_config], 6),
            **{name: source[hp_config][name] for name in HP_NAMES},
        })
    return pool


def pool_path(spec: SegmentationSpec) -> Path:
    return config.output_dir / POOLS_SUBDIR / spec.cohort / f'{spec.split}.json'


def write_pool(spec: SegmentationSpec, pool: List[dict], meta: dict) -> Path:
    path = refuse_existing(pool_path(spec), 'The configuration pool')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, 'configs': pool}, indent=2) + '\n', encoding='utf-8')
    return path


def load_pool(spec: SegmentationSpec) -> List[dict]:
    path = pool_path(spec)
    if not path.is_file():
        raise FileNotFoundError(f'No configuration pool at {path}; run scc-va-configs first')
    return json.loads(path.read_text(encoding='utf-8'))['configs']


def va_run_name(run_name: str, config_id: int) -> str:
    return f'{run_name}/{ABSORBED}/c{config_id:03d}'


def absorbed_spec(spec: SegmentationSpec, hp: dict, fold: int) -> SegmentationSpec:
    return replace(
        spec, absorb_val=True, oversample_foreground=hp['oversample_foreground'], seed=spec.seed + fold
    )


def checkpoints(condition: str, name: str, spec: SegmentationSpec, folds: int) -> List[Path]:
    if condition == LEAKY:
        return best_checkpoints(name, spec, folds)
    if condition == REFIT:
        return [hp_run(name, spec, fold) / FINAL_CKPT for fold in range(folds)]
    raise ValueError(f'{condition!r} has no runs in {STUDY}; the clean runs are read from {HP_STUDY}')


def predictions_dir(spec: SegmentationSpec) -> Path:
    return reports_dir(cohort=spec.cohort) / spec.split


def predictions_path(spec: SegmentationSpec, condition: str, config_id: int) -> Path:
    return isolated(predictions_dir(spec) / f'{condition}_c{config_id:03d}.npz')


def record_path(spec: SegmentationSpec, condition: str, entry: dict) -> Path:
    if condition == CLEAN:
        return hp_predictions_path(spec.cohort, spec.split, entry['hp_config'])
    return predictions_path(spec, condition, entry['id'])


def run_label(condition: str, config_id: int) -> str:
    return f'{condition}_c{config_id:03d}'


def catch_directory(spec: SegmentationSpec, run_name: str) -> Path:
    return study_catch_dir(run_name, spec.split)


def catch_slides_dir(spec: SegmentationSpec, run_name: str, condition: str, entry: dict) -> Path:
    if condition == CLEAN:
        clean = other_study_catch_dir(study_output(HP_STUDY), run_name, spec.split, RUNS)
        return run_slides_dir(clean, f"c{entry['hp_config']:03d}")
    return run_slides_dir(catch_directory(spec, run_name), run_label(condition, entry['id']))


def condition_counts(counts: Counts, pool: List[dict]) -> Tuple[Counts, Dict[str, dict], List[Pair]]:
    folds = fold_counts(counts)
    shared = [entry for entry in pool
              if all(run_label(condition, entry['id']) in folds for condition in CONDITIONS)]
    if len(shared) < len(pool):
        logger.warning(f'Condition means use {len(shared)} of {len(pool)} configs, the ones scored in all of '
                       f'{", ".join(CONDITIONS)}')
    if not shared:
        raise FileNotFoundError(f'No config is scored in all of {", ".join(CONDITIONS)} yet')

    result, tags = {}, {}
    for condition in CONDITIONS:
        result[condition] = np.concatenate([folds[run_label(condition, entry['id'])] for entry in shared])
        tags[condition] = {'condition': condition, 'config': 'mean', 'configs': len(shared)}
    for entry in shared:
        for condition in CONDITIONS:
            label = run_label(condition, entry['id'])
            result[label] = folds[label]
            tags[label] = {'condition': condition, 'config': entry['id'], 'configs': 1}

    sides = [(CLEAN, LEAKY), (CLEAN, REFIT), (REFIT, LEAKY)]
    pairs = sides + [(run_label(a, entry['id']), run_label(b, entry['id'])) for entry in shared for a, b in sides]
    return result, tags, pairs


def analyze_catch(spec: SegmentationSpec, pool: List[dict], run_name: str, resamples: int = 1000) -> List[Path]:
    _, counts = load_catch_counts({
        run_label(condition, entry['id']): catch_slides_dir(spec, run_name, condition, entry)
        for entry in pool for condition in CONDITIONS
    })
    result, tags, pairs = condition_counts(counts, pool)
    return write_catch_ci(
        result, tags, pairs, catch_directory(spec, run_name) / f'{run_name}_{STUDY}_catch_ci',
        f'{run_name} | val absorb', resamples
    )


def load_runs(spec: SegmentationSpec, pool: List[dict]) -> List[dict]:
    rows = []
    for entry in pool:
        for condition in CONDITIONS:
            path = record_path(spec, condition, entry)
            if not path.is_file():
                logger.warning(f'No {condition} predictions for config {entry["id"]} at {path}')
                continue
            rows.append({
                'condition': condition, 'config': entry['id'], 'seed': 0,
                'origin': entry['origin'], 'hp_config': entry['hp_config'],
                **{name: entry[name] for name in HP_NAMES},
                **{key: round(value, 6) for key, value in condition_scores(dict(np.load(path))).items()},
            })
    if not rows:
        raise FileNotFoundError(f'No predictions under {predictions_dir(spec)}; run scc-va-predict first')
    return rows


def print_summary(summary: List[dict]):
    logger.section(f'{METRIC} per condition (mean over configs, fold-model mean)')
    for row in summary:
        delta = ''
        if row.get('delta_test_mean') is not None:
            delta = (f"  test vs clean {row['delta_test_mean']:+.4f} "
                     f"[{row['delta_test_lo']:+.4f}, {row['delta_test_hi']:+.4f}]")
        logger.result(
            f"{row['condition']} ({row['runs']} configs)",
            f"val {row['val_mean']:.4f}  test {row['test_mean']:.4f}  "
            f"optimism {row['optimism_test_mean']:+.4f}{delta}", width=24
        )


def analyze(
        spec: SegmentationSpec,
        pool: List[dict],
        run_name: str,
        resamples: int = 1000,
        seed: int = 0
) -> List[Path]:
    directory = predictions_dir(spec)
    stem = f'{run_name}_{STUDY}'
    heading = f'{run_name} | {spec.cohort} | {spec.split}'
    rng = np.random.default_rng(seed)

    rows = load_runs(spec, pool)
    counts = {condition: sum(row['condition'] == condition for row in rows) for condition in CONDITIONS}
    logger.result('Runs', '  '.join(f'{condition} {count}' for condition, count in counts.items()))
    paths = [write_csv(rows, directory / f'{stem}_runs.csv')]

    summary = summary_rows(rows, METRIC, resamples, rng)
    print_summary(summary)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))
    paths.append(write_condition_plot(
        summary, [METRIC], f'{heading} | validation vs test per condition', directory / f'{stem}_conditions.png'
    ))

    selection = selection_rows(rows, METRIC)
    print_selection(selection, METRIC)
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(write_selection_plot(
        selection, [METRIC], f'{heading} | picked config, validation vs test', directory / f'{stem}_selection.png'
    ))

    records = {
        run_label(condition, entry['id']): record_path(spec, condition, entry)
        for entry in pool for condition in CONDITIONS
    }
    _, counts = load_test_counts({label: path for label, path in records.items() if path.is_file()})
    result, tags, pairs = condition_counts(counts, pool)
    paths += write_test_ci(result, tags, pairs, directory / f'{stem}_test_ci', f'{run_name} | val absorb', resamples)
    return [path for path in paths if path]
