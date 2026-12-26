from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from data.pipelines import BagIndex, MILSpec, PooledBags, bag_index, pooled_bags
from data.pipelines.index import save_index
from data.pipelines.pooling import pooled_meta, save_pooled
from data.splits import load_split, write_split
from data.splits.manifest import MANIFEST_JSON, split_dir
from data.splits.reroll import SPLIT_MARKER, distinct_assignments, reroll_plan, reroll_split_name
from data.splits.spec import SplitPlan
from training.comparison import METRIC_LABELS
from training.metrics import _rankdata
from training.mil_mlp.augmented import TREND_CONDITION_COLOURS
from training.mil_mlp.cross_cohort import cohort_slug
from training.mil_mlp.hp_analysis import (
    EXTERNAL, N_GRID, SCORE_METRICS, SEALED, TUNE, _pyplot, _save_figure, run_scores, score, tune_cases, write_csv,
)
from training.mil_mlp.trainer import run_directory
from training.results import reports_dir
from utils.config import config
from utils.logger import logger
from utils.study import isolated

FOLDS = 3
SEEDS = 100
TRAIN_SEED = 0

VAL, TEST = 'val', 'test'
SELECTORS = {VAL: 'Picked on validation (CV score)', TEST: 'Picked on test (tuning half)'}
SELECTOR_COLOURS = {VAL: TREND_CONDITION_COLOURS[0], TEST: TREND_CONDITION_COLOURS[1]}
SIDE_LABELS = {TEST: 'Test', EXTERNAL: 'External cohort'}


def seed_spec(spec: MILSpec, folds: int, seed: int) -> MILSpec:
    return replace(spec, split=reroll_split_name(spec.split, folds, seed))


def write_plans(spec: MILSpec, folds: int, seeds: Sequence[int]) -> List[SplitPlan]:
    base = load_split(spec.cohort, spec.split, config.base_splits_dir)
    plans = [reroll_plan(base, folds, seed, cohort=spec.cohort) for seed in seeds]

    distinct = distinct_assignments(plans)
    if distinct < len(plans):
        logger.warning(
            f'Only {distinct} distinct fold assignments among {len(plans)} seeds: the fold builder places groups '
            f'largest first, so a {base.spec.split_by}-wise base with few large groups leaves the seed little to shuffle'
        )

    source = config.base_splits_dir / spec.cohort / spec.split
    written = 0
    for seed, plan in zip(seeds, plans):
        directory = isolated(split_dir(spec.cohort, plan.spec.name))
        if (directory / MANIFEST_JSON).is_file():
            continue
        write_split(
            plan, fields=list(base.rows[0]),
            extra={'rerolled_from': str(source), 'base_seed': base.spec.seed, 'base_folds': base.spec.k_folds}
        )
        written += 1
    logger.result('Splits', f'{written} written, {len(plans) - written} already in the study ({distinct} distinct)')
    return plans


def refold_index(donor: BagIndex, plan: SplitPlan) -> BagIndex:
    fold_of = {row['bag_id']: int(row['fold']) for row in plan.rows}
    missing = [bag.bag_id for bag in donor.bags if bag.bag_id not in fold_of]
    if missing:
        raise KeyError(f'{len(missing)} donor bag(s) are not in {plan.spec.name}, first is {missing[0]!r}')
    return BagIndex(
        spec=plan.spec, cohort=donor.cohort, encoder=donor.encoder, classes=donor.classes,
        embed_dim=donor.embed_dim, bags=[replace(bag, fold=fold_of[bag.bag_id]) for bag in donor.bags],
        dropped=dict(donor.dropped)
    )


def build_caches(spec: MILSpec, folds: int, seeds: Sequence[int], plans: Sequence[SplitPlan]):
    donor: Optional[Tuple[BagIndex, PooledBags]] = None
    derived = 0
    for seed, plan in zip(seeds, plans):
        target = seed_spec(spec, folds, seed)
        if donor is None:
            index = bag_index(target, quiet=True)
            donor = (index, pooled_bags(index, target, quiet=True))
            logger.result('Donor', f'{len(index.bags):,} bags x {donor[1].embed_dim}-d from {target.split}')
            continue
        if target.index_path.is_file() and target.pooled_path.is_file():
            continue
        index = refold_index(donor[0], plan)
        save_index(index, isolated(target.index_path), plan.cohort_hash)
        save_pooled(donor[1], isolated(target.pooled_path), pooled_meta(index, target))
        derived += 1
    logger.result('Caches', f'{derived} seed splits derived from the donor, the rest were already cached')


def reroll_runs(run_name: str, target: MILSpec, folds: int) -> List[Path]:
    return [isolated(run_directory(run_name, target.cohort, target.encoder, target.split, fold)) for fold in
            range(folds)]


def predictions_dir(spec: MILSpec, folds: int) -> Path:
    return reports_dir(cohort=spec.cohort, encoder=spec.encoder) / spec.split / f'{SPLIT_MARKER}-k{folds}'


def predictions_path(spec: MILSpec, folds: int, seed: int) -> Path:
    return isolated(predictions_dir(spec, folds) / f's{seed:03d}.npz')


def external_path(spec: MILSpec, folds: int, seed: int, target: str) -> Path:
    return isolated(predictions_dir(spec, folds) / f's{seed:03d}__{cohort_slug(target)}.npz')


def train_overrides(train_seed: int) -> dict:
    return {
        'mil.seed': train_seed,
        'mil_mlp.checkpointing.save_interval': 0,
        'mil_mlp.checkpointing.save_last': False,
    }


def load_runs(spec: MILSpec, folds: int, target: Optional[str] = None) -> Tuple[List[dict], set]:
    directory = predictions_dir(spec, folds)
    paths = sorted(
        path for path in directory.glob('s*.npz')
        if '__' not in path.stem and not path.stem.endswith('.partial')
    )
    if not paths:
        raise FileNotFoundError(f'No predictions under {directory}; run reroll-train first')

    test_seed = config.get('splits.test_seed', 1234)
    rows, tune = [], None
    for path in paths:
        seed = int(path.stem[1:])
        record = dict(np.load(path))
        if tune is None:
            tune = tune_cases(record['test_case_ids'], record['test_labels'], test_seed)
        external = None
        if target:
            external_file = external_path(spec, folds, seed, target)
            if not external_file.is_file():
                logger.warning(f'No {target} predictions for seed {seed}, external left empty')
            else:
                external = dict(np.load(external_file))
        row = {'seed': seed, **run_scores(record, tune, external)}
        for metric in SCORE_METRICS:
            row[f'ensemble_{metric}'] = score(record['test_probs'].mean(0), record['test_labels'], metric)
        rows.append(row)

    if target:
        rows = [row for row in rows if row.get(f'{EXTERNAL}_{SCORE_METRICS[0]}') is not None]
        if not rows:
            raise FileNotFoundError(
                f'No {target} predictions under {directory}; run reroll-train --target-cohort first')
    return rows, tune


def sides(rows: List[dict]) -> List[str]:
    return [TEST] + ([EXTERNAL] if any(key.startswith(f'{EXTERNAL}_') for key in rows[0]) else [])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float('nan')
    return float(np.corrcoef(_rankdata(x), _rankdata(y))[0, 1])


def _column(rows: List[dict], name: str) -> np.ndarray:
    return np.array([row[name] for row in rows], dtype=float)


def _stats(prefix: str, values: np.ndarray) -> dict:
    return {
        f'{prefix}_mean': round(float(values.mean()), 6),
        f'{prefix}_sd': round(float(values.std(ddof=1)), 6) if len(values) > 1 else 0.0,
        f'{prefix}_min': round(float(values.min()), 6),
        f'{prefix}_max': round(float(values.max()), 6),
    }


def summary_row(rows: List[dict], metric: str) -> dict:
    seeds = [row['seed'] for row in rows]
    val, tune = _column(rows, f'{VAL}_{metric}'), _column(rows, f'{TUNE}_{metric}')
    sealed = _column(rows, f'{SEALED}_{metric}')
    by_val, by_tune = int(np.argmax(val)), int(np.argmax(tune))

    row = {'metric': metric, 'seeds': len(rows), **_stats(VAL, val)}
    for side in sides(rows):
        held_out = _column(rows, f'{side}_{metric}')
        row.update(_stats(side, held_out))
        row[f'spearman_val_{side}'] = round(spearman(val, held_out), 6)
    row.update({'best_val_seed': seeds[by_val], 'best_val_val': round(float(val[by_val]), 6)})
    for side in sides(rows):
        held_out = _column(rows, f'{side}_{metric}')
        row[f'best_val_{side}'] = round(float(held_out[by_val]), 6)
        row[f'best_val_{side}_rank'] = int((held_out > held_out[by_val]).sum() + 1)
    row.update({
        'best_tune_seed': seeds[by_tune],
        'best_tune_tune': round(float(tune[by_tune]), 6),
        'best_tune_sealed': round(float(sealed[by_tune]), 6),
        'sealed_mean': round(float(sealed.mean()), 6),
    })
    if EXTERNAL in sides(rows):
        row['best_tune_external'] = round(float(_column(rows, f'{EXTERNAL}_{metric}')[by_tune]), 6)
    return row


def selection_curve(rows: List[dict], metric: str, resamples: int, rng: np.random.Generator) -> List[dict]:
    test = _column(rows, f'{TEST}_{metric}')
    external = _column(rows, f'{EXTERNAL}_{metric}') if EXTERNAL in sides(rows) else None
    picks = {
        VAL: (_column(rows, f'{VAL}_{metric}'), test),
        TEST: (_column(rows, f'{TUNE}_{metric}'), _column(rows, f'{SEALED}_{metric}')),
    }
    total = len(rows)
    out = []
    for n in sorted({n for n in N_GRID if n <= total} | {total}):
        draws = [rng.choice(total, n, replace=False) for _ in range(resamples if n < total else 1)]
        for selector, (picked_on, held_out) in picks.items():
            chosen = np.array([draw[np.nanargmax(picked_on[draw])] for draw in draws])
            row = {'metric': metric, 'n': n, 'selected_by': selector}
            for name, values in (('reported', picked_on[chosen]), ('held_out', held_out[chosen])):
                lo, hi = np.percentile(values, [2.5, 97.5])
                row.update({
                    f'{name}_mean': round(float(values.mean()), 6),
                    f'{name}_lo': round(float(lo), 6), f'{name}_hi': round(float(hi), 6),
                })
            row['test_mean'] = round(float(test[chosen].mean()), 6)
            row['optimism'] = round(row['reported_mean'] - row['held_out_mean'], 6)
            row['held_out_gain'] = round(row['held_out_mean'] - float(held_out.mean()), 6)
            if external is not None:
                row['external_mean'] = round(float(external[chosen].mean()), 6)
                row['external_gain'] = round(row['external_mean'] - float(external.mean()), 6)
            out.append(row)
    return out


def write_selection_plot(rows: List[dict], metrics: Sequence[str], title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator

    with_external = 'external_mean' in rows[0]
    reported, test, external = TREND_CONDITION_COLOURS[0], TREND_CONDITION_COLOURS[1], TREND_CONDITION_COLOURS[2]
    figure, axes = plt.subplots(1, len(metrics), figsize=(5.8 * len(metrics), 4.8), squeeze=False)
    for axis, metric in zip(axes[0], metrics):
        points = [row for row in rows if row['metric'] == metric and row['selected_by'] == VAL]
        n = [row['n'] for row in points]
        axis.plot(n, [row['reported_mean'] for row in points], color=reported, marker='o', markersize=4)
        axis.plot(n, [row['held_out_mean'] for row in points], color=test, linestyle='--', marker='o', markersize=4)
        if with_external:
            axis.plot(n, [row['external_mean'] for row in points], color=external, linestyle='-.', marker='s',
                      markersize=3.5)
        axis.set_xscale('log')
        axis.set_xticks(n)
        axis.set_xticklabels([str(value) for value in n])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set(xlim=(n[0] / 1.3, n[-1] * 1.3), title=METRIC_LABELS.get(metric, metric),
                 xlabel='Fold assignments tried (N)')

    handles = [
        Line2D([], [], color=reported, linewidth=2.5, label='Validation (CV)'),
        Line2D([], [], color=test, linestyle='--', linewidth=2, label=SIDE_LABELS[TEST]),
    ]
    if with_external:
        handles.append(Line2D([], [], color=external, linestyle='-.', linewidth=2, label=SIDE_LABELS[EXTERNAL]))
    figure.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False)
    figure.suptitle(f'{title} (best on validation)')
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    return _save_figure(plt, figure, path)


def write_scatter_plot(
        rows: List[dict],
        summary: List[dict],
        metrics: Sequence[str],
        title: str,
        path: Path
) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None

    shown = sides(rows)
    figure, axes = plt.subplots(len(shown), len(metrics), figsize=(5.2 * len(metrics), 4.4 * len(shown)), squeeze=False)
    for row_axes, side in zip(axes, shown):
        for axis, metric in zip(row_axes, metrics):
            val, held_out = _column(rows, f'{VAL}_{metric}'), _column(rows, f'{side}_{metric}')
            stats = next(row for row in summary if row['metric'] == metric)
            axis.scatter(val, held_out, s=18, color=TREND_CONDITION_COLOURS[0], alpha=0.7, label='Fold assignment')
            best = int(np.argmax(val))
            axis.scatter(
                [val[best]], [held_out[best]], s=140, marker='*', color=TREND_CONDITION_COLOURS[1], zorder=3,
                label=f'Best on validation (seed {stats["best_val_seed"]})'
            )
            axis.axhline(held_out.mean(), color='0.45', linestyle=':', linewidth=1.5, label='Seed mean')
            axis.set(
                title=f'{METRIC_LABELS.get(metric, metric)}  (Spearman {stats[f"spearman_val_{side}"]:+.2f})',
                xlabel='Validation (CV)', ylabel=SIDE_LABELS[side]
            )
            axis.legend(frameon=False, fontsize=9)
    figure.suptitle(title)
    figure.tight_layout()
    return _save_figure(plt, figure, path)


def print_summary(row: dict):
    metric = row['metric']
    logger.section(f'{row["seeds"]} fold assignments, {METRIC_LABELS.get(metric, metric)}')
    logger.result('CV score',
                  f"{row['val_mean']:.4f} ± {row['val_sd']:.4f}  [{row['val_min']:.4f}, {row['val_max']:.4f}]")
    for side in (TEST, EXTERNAL):
        if f'{side}_mean' in row:
            logger.result(
                SIDE_LABELS[side],
                f"{row[f'{side}_mean']:.4f} ± {row[f'{side}_sd']:.4f}  [{row[f'{side}_min']:.4f}, {row[f'{side}_max']:.4f}]"
                f"  Spearman with CV {row[f'spearman_val_{side}']:+.3f}"
            )
    held_out = '  '.join(
        f"{side} {row[f'best_val_{side}']:.4f} (rank {row[f'best_val_{side}_rank']} of {row['seeds']})"
        for side in (TEST, EXTERNAL) if f'best_val_{side}' in row
    )
    logger.result('Best CV seed', f"seed {row['best_val_seed']}: CV {row['best_val_val']:.4f}, {held_out}")
    external = f", external {row['best_tune_external']:.4f}" if 'best_tune_external' in row else ''
    logger.result(
        'Best test-half seed',
        f"seed {row['best_tune_seed']}: tuning half {row['best_tune_tune']:.4f}, sealed half {row['best_tune_sealed']:.4f} "
        f"(sealed mean {row['sealed_mean']:.4f}){external}"
    )


def print_selection(rows: List[dict], metric: str):
    logger.section(f'Best of N fold assignments, {METRIC_LABELS.get(metric, metric)}: reported vs held out')
    for row in rows:
        if row['metric'] == metric:
            external = f"  external {row['external_mean']:.4f}" if 'external_mean' in row else ''
            logger.result(
                f"N={row['n']:<4} {SELECTORS[row['selected_by']]}",
                f"reported {row['reported_mean']:.4f}  held out {row['held_out_mean']:.4f}  "
                f"optimism {row['optimism']:+.4f}  held-out gain {row['held_out_gain']:+.4f}{external}", width=48
            )


def analyze(
        spec: MILSpec,
        folds: int,
        run_name: str,
        target: Optional[str] = None,
        resamples: int = 1000,
        metrics: Optional[Sequence[str]] = None,
        seed: int = 0
) -> List[Path]:
    metrics = list(metrics or SCORE_METRICS)
    directory = predictions_dir(spec, folds)
    stem = f'{run_name}_{SPLIT_MARKER}_k{folds}' + (f'__{cohort_slug(target)}' if target else '')
    heading = f'{run_name} | {spec.cohort} | {spec.encoder} | {spec.split} | {folds} folds'
    rng = np.random.default_rng(seed)

    rows, tune = load_runs(spec, folds, target)
    logger.result('Seeds', f'{len(rows)} fold assignments with predictions')
    logger.result('Test halves', f'{len(tune)} tuning patients, the rest sealed')
    if target:
        logger.result('External cohort', target)
    paths = [write_csv(rows, directory / f'{stem}_seeds.csv')]

    summary = [summary_row(rows, metric) for metric in metrics]
    for row in summary:
        print_summary(row)
    paths.append(write_csv(summary, directory / f'{stem}_summary.csv'))

    selection = [row for metric in metrics for row in selection_curve(rows, metric, resamples, rng)]
    for metric in metrics:
        print_selection(selection, metric)
    paths.append(write_csv(selection, directory / f'{stem}_selection.csv'))
    paths.append(write_selection_plot(selection, metrics, f'{heading} | best of N fold assignments',
                                      directory / f'{stem}_selection.png'))
    paths.append(write_scatter_plot(rows, summary, metrics, f'{heading} | one point per fold assignment',
                                    directory / f'{stem}_scatter.png'))
    return [path for path in paths if path]
