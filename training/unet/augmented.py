import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from data.splits.augmented import aug_grid, aug_split_name
from preprocessing.scc import load_split
from preprocessing.scc.catch import CATCH, TISSUE_INDICES, CatchCohort
from preprocessing.scc.tiling import TileSpec
from training.results import reports_dir
from training.unet import UNetPlan
from training.unet.catch import (
    MAX_TILES, POST, RAW, SplitModel, catch_dir, catch_tables, per_class, predict_slide, read_slides, save_slide,
    slides_dir,
)
from training.unet.predict import RESULTS_FILENAME, InferenceSettings, available_folds
from training.unet.test_ci import interval_rows
from training.unet.trainer import plan_directory
from utils.logger import logger
from utils.study import isolated

SUMMARY_METRICS = ('dice', 'iou', 'pixel_acc')
TREND_METRICS = {'dice': 'Dice', 'iou': 'IoU'}
POSTPROCESSED = 'postprocessed'


def scc_aug_grid(base: str, augs: Sequence[str], levels: Sequence[int]) -> Dict[str, Tuple[str, int]]:
    return {aug_split_name(base, aug, level): (aug, level) for aug, level in aug_grid(augs, levels)}


def ready_splits(cohort: str, model_name: str, splits: Sequence[str]) -> Dict[str, int]:
    ready = {}
    for split in splits:
        try:
            k_folds = load_split(cohort, split).fold_count
        except FileNotFoundError:
            logger.warning(f'Skipping {split}: split not built')
            continue
        folds = available_folds(model_name, cohort, split, k_folds)
        if len(folds) < k_folds:
            logger.warning(f'Skipping {split}: only folds {folds} of {k_folds} are trained')
            continue
        if not (plan_directory(model_name, cohort) / split / RESULTS_FILENAME).is_file():
            logger.warning(f'Skipping {split}: no {RESULTS_FILENAME}, run scc-aug-predict first '
                           f'(it picks the postprocessing)')
            continue
        ready[split] = k_folds
    return ready


def scc_aug_rows(cohort: str, base: str, model_name: str, augs: List[str], levels: List[int]) -> List[dict]:
    rows = []
    for aug, level in aug_grid(augs, levels):
        split = aug_split_name(base, aug, level)
        path = plan_directory(model_name, cohort) / split / RESULTS_FILENAME
        if not path.is_file():
            continue
        results = json.loads(path.read_text(encoding='utf-8'))
        raw = results['raw']

        row = {'base': base, 'aug': aug, 'level': level, 'split': split, 'folds': len(results['folds'])}
        row.update({key: round(value, 6) for key, value in raw.items()
                    if key in SUMMARY_METRICS or key.startswith('dice_')})
        if POSTPROCESSED in results:
            row.update(
                {f'{POSTPROCESSED}_{metric}': round(results[POSTPROCESSED][metric], 6) for metric in SUMMARY_METRICS}
            )
        rows.append(row)
    return rows


def _write(rows: Sequence[dict], path: Path) -> Path:
    path = isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_scc_aug_summary(rows: List[dict], cohort: str, base: str, model_name: str) -> Path:
    return _write(rows, reports_dir(cohort=cohort) / f'{model_name}_aug_{base}.csv')


def print_scc_aug_summary(rows: List[dict], base: str):
    logger.section(f'Augmented copies of test slides in dev: {base} (test, fold ensemble)')
    for row in rows:
        cells = '  '.join(f'{metric} {row[metric]:.4f}' for metric in SUMMARY_METRICS if metric in row)
        logger.result(f"{row['aug']:<8} {row['level']:>3}%", cells)


def _tagged(rows: Sequence[dict], grid: Dict[str, Tuple[str, int]], base: str, key: str = 'split') -> List[dict]:
    return [{'base': base, 'aug': grid[row[key]][0], 'level': grid[row[key]][1], **row} for row in rows]


def _print_intervals(title: str, rows: Sequence[dict]):
    logger.section(title)
    shown = {}
    for row in rows:
        if row['variant'] == RAW:
            shown.setdefault((row['aug'], row['level']), []).append(
                f"{row['metric']} {row['estimate']:.4f} [{row['lo']:.4f}, {row['hi']:.4f}]")
    for (aug, level), cells in shown.items():
        logger.result(f'{aug:<8} {level:>3}%', '  '.join(cells))


def write_scc_aug_trend(rows: Sequence[dict], title: str, path: Path) -> Optional[Path]:
    from training.mil_mlp.hp_analysis import _pyplot, _save_figure

    raw = [row for row in rows if row['variant'] == RAW]
    augs = list(dict.fromkeys(row['aug'] for row in raw if row['level']))
    plt = _pyplot() if augs else None
    if plt is None:
        return None
    figure, axes = plt.subplots(1, len(TREND_METRICS), figsize=(5.8 * len(TREND_METRICS), 4.6), squeeze=False)
    for axis, (metric, label) in zip(axes[0], TREND_METRICS.items()):
        scored = [row for row in raw if row['metric'] == metric]
        clean = [row for row in scored if not row['level']]
        for aug in augs:
            points = sorted(clean + [row for row in scored if row['aug'] == aug and row['level']],
                            key=lambda row: row['level'])
            estimate = np.array([row['estimate'] for row in points])
            spread = [estimate - [row['lo'] for row in points], [row['hi'] for row in points] - estimate]
            axis.errorbar([row['level'] for row in points], estimate, yerr=np.clip(spread, 0, None),
                          marker='o', markersize=4, capsize=3, label=aug)
        axis.set(title=label, xlabel='Test slides copied into dev (%)')
    axes[0][0].legend(frameon=False)
    figure.suptitle(title)
    figure.tight_layout()
    return _save_figure(plt, figure, isolated(path))


def analyze_scc_aug_test(
        cohort: str,
        base: str,
        model_name: str,
        augs: Sequence[str],
        levels: Sequence[int],
        resamples: int = 1000,
        seed: int = 42
) -> List[Path]:
    grid = scc_aug_grid(base, augs, levels)
    rows = _tagged(interval_rows(model_name, list(grid), resamples, seed, cohort), grid, base)
    if not rows:
        return []

    _print_intervals(f'Own test set: {base} + copies (raw) | 95% sample-level bootstrap CI, {resamples} resamples', rows)
    stem = reports_dir(cohort=cohort) / f'{model_name}_aug_{base}_test_ci'
    paths = [
        _write(rows, stem.with_name(f'{stem.name}.csv')),
        write_scc_aug_trend(rows, f'{model_name} | {cohort} own test | {base} + copies (95% CI, sample bootstrap)',
                            stem.with_name(f'{stem.name}_trend.png')),
    ]
    return [path for path in paths if path]


def aug_slide_path(model_name: str, split: str, key: str) -> Path:
    return isolated(slides_dir(model_name) / split / f'{key}.npz')


def _predict_group(
        cohort: CatchCohort,
        slides: Sequence,
        model_name: str,
        plan: UNetPlan,
        group: Dict[str, int],
        spec: TileSpec,
        max_tiles: int,
        seed: int,
        settings: InferenceSettings
):
    pending = [slide for slide in slides
               if not all(aug_slide_path(model_name, split, slide.key).exists() for split in group)]
    if not pending:
        logger.info(f'{", ".join(group)}: all {len(slides)} CATCH slides scored, skipped')
        return

    models = [SplitModel(split, model_name, plan, settings, k_folds) for split, k_folds in group.items()]
    logger.section(f'CATCH external test: {len(pending)} of {len(slides)} slides, {len(models)} splits '
                   f'({", ".join(group)}), up to {max_tiles} tiles/slide')
    for position, slide in enumerate(pending, start=1):
        missing = [model for model in models if not aug_slide_path(model_name, model.split, slide.key).exists()]
        result = predict_slide(cohort, slide, missing, spec, max_tiles, seed)
        for index, model in enumerate(missing):
            path = aug_slide_path(model_name, model.split, slide.key)
            path.parent.mkdir(parents=True, exist_ok=True)
            one = slice(index, index + 1)
            save_slide({**result, 'splits': result['splits'][one], RAW: result[RAW][one], POST: result[POST][one]}, path)
        dice = per_class(result[RAW].sum(axis=0))['dice'][list(TISSUE_INDICES)]
        logger.progress(f'[{position}/{len(pending)}] {slide.key}  {int(result["tiles"])} of '
                        f'{int(result["candidates"])} tiles  pooled tissue dice {np.nanmean(dice):.3f}')


def predict_scc_aug_catch(
        cohort: CatchCohort,
        model_name: str,
        plan: UNetPlan,
        groups: Sequence[Dict[str, int]],
        max_tiles: int = MAX_TILES,
        seed: int = 42,
        settings: Optional[InferenceSettings] = None,
        limit: Optional[int] = None
) -> Path:
    settings = settings or InferenceSettings.from_config()
    spec = TileSpec.from_config()
    slides = cohort.slides[:limit] if limit else cohort.slides
    for group in groups:
        _predict_group(cohort, slides, model_name, plan, group, spec, max_tiles, seed, settings)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return isolated(slides_dir(model_name))


def load_scc_aug_catch(model_name: str, splits: Sequence[str]) -> Tuple[List[str], Dict[str, dict]]:
    found = {split: read_slides(slides_dir(model_name) / split) for split in splits}
    found = {split: slides for split, slides in found.items() if slides}
    if not found:
        raise FileNotFoundError(
            f'No CATCH predictions under {slides_dir(model_name)}; run scc-aug-catch-predict first')

    keys = set(max(found.values(), key=len))
    complete = []
    for split, slides in found.items():
        if set(slides) == keys:
            complete.append(split)
        else:
            logger.warning(f'Skipping {split}: {len(slides)} of {len(keys)} CATCH slides scored')

    merged = {}
    for key in sorted(keys):
        parts = [found[split][key] for split in complete]
        if len({int(part['tiles']) for part in parts}) > 1:
            raise ValueError(f'{key} was scored on different tile draws across the splits; '
                             f'use one --max-tiles and one seed for every split')
        merged[key] = {**parts[0], 'splits': np.array(complete),
                       RAW: np.concatenate([part[RAW] for part in parts]),
                       POST: np.concatenate([part[POST] for part in parts])}
    return complete, merged


def analyze_scc_aug_catch(
        cohort: str,
        base: str,
        model_name: str,
        augs: Sequence[str],
        levels: Sequence[int],
        resamples: int = 1000,
        seed: int = 42
) -> List[Path]:
    grid = scc_aug_grid(base, augs, levels)
    splits, slides = load_scc_aug_catch(model_name, list(grid))
    clean = next((position for position, split in enumerate(splits) if grid[split][1] == 0), None)
    if clean is None:
        logger.warning('The level-0 split is not scored on every slide, so the deltas against it are left out')
    pairs = [] if clean is None else [(clean, position) for position in range(len(splits)) if position != clean]

    rows, deltas, classes, types = catch_tables(splits, slides, resamples, seed, pairs)
    tables = {
        'ci': _tagged(rows, grid, base),
        'ci_delta': _tagged(deltas, grid, base, key='to'),
        'classes': _tagged(classes, grid, base),
        'tumour_types': _tagged(types, grid, base),
    }

    _print_intervals(f'{CATCH} external test: {base} + copies (raw) | 95% patient-level bootstrap CI, '
                     f'{resamples} resamples', tables['ci'])
    for row in tables['ci_delta']:
        if row['variant'] == RAW and row['metric'] == 'dice':
            mark = '' if row['excludes_zero'] else '  (CI includes 0)'
            logger.result(f"{row['aug']:<8} {row['level']:>3}% - clean dice",
                          f"{row['delta']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]{mark}")

    stem = catch_dir(model_name) / f'{model_name}_aug_{base}_catch'
    paths = [_write(table, stem.with_name(f'{stem.name}_{name}.csv')) for name, table in tables.items() if table]
    paths.append(write_scc_aug_trend(
        tables['ci'], f'{model_name} | {cohort} -> {CATCH} | {base} + copies (95% CI, patient bootstrap)',
        stem.with_name(f'{stem.name}_trend.png')))
    return [path for path in paths if path]
