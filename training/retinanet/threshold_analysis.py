from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from data.utils.cohort import write_csv
from training.results import reports_dir, spread
from training.retinanet.case_pool import CasePool, pool_path
from training.retinanet.external import bootstrap_f1, case_weights
from training.retinanet.metrics import average_precision
from training.retinanet.threshold import GRID, full_detections_dir, load_coverage
from utils.logger import logger
from utils.study import isolated

VAL = 'val'
TEST = 'test'
SOURCES = (VAL, TEST)

TUNE = 'tune'
SEALED = 'sealed'
EXTERNAL = 'external'
SIDES = (TUNE, SEALED, EXTERNAL)

CI_SEED = 0

SIZES = (1, 2, 3, 5, 8, 10, 15, 20, 30, 50)


def table_stem(run_name: str, split: str, target: Optional[str]) -> str:
    return f'{run_name}_{split}_threshold__{target or "no-external"}'


@dataclass
class CaseTable:
    cases: np.ndarray
    domains: np.ndarray
    ground_truth: np.ndarray
    hits: np.ndarray
    kept: np.ndarray

    @classmethod
    def from_pool(cls, pool: CasePool) -> 'CaseTable':
        owner = np.searchsorted(pool.cases, pool.case)
        size = len(pool.cases)
        hits = np.zeros((size, len(GRID)))
        kept = np.zeros((size, len(GRID)))
        for column, threshold in enumerate(GRID):
            above = pool.scores >= threshold
            kept[:, column] = np.bincount(owner[above], minlength=size)
            hits[:, column] = np.bincount(owner[above & pool.matched], minlength=size)
        return cls(pool.cases, pool.domains, pool.ground_truth, hits, kept)

    @property
    def everyone(self) -> np.ndarray:
        return np.arange(len(self.cases))

    def f1(self, members: Optional[np.ndarray] = None) -> np.ndarray:
        members = self.everyone if members is None else members
        hits = self.hits[members].sum(axis=0)
        total = self.kept[members].sum(axis=0) + self.ground_truth[members].sum()
        return np.divide(2 * hits, total, out=np.zeros(len(GRID)), where=total > 0)


@dataclass
class FoldTables:
    fold: int
    threshold: float
    column: int
    val: CaseTable
    test: CaseTable
    external: Optional[CaseTable]
    test_ap: float
    external_ap: float
    pools: Dict[str, CasePool]


def load_folds(directory: Path, target: Optional[str]) -> List[FoldTables]:
    numbers = sorted(int(path.name.split('__')[0][len('fold'):]) for path in directory.glob(f'fold*__{TEST}.npz'))
    folds = []
    for fold in numbers:
        val_path = pool_path(directory, fold, VAL)
        if not val_path.is_file():
            logger.warning(f'Skipping fold {fold}: no {val_path.name}')
            continue

        test = CasePool.load(pool_path(directory, fold, TEST))
        external = CasePool.load(pool_path(directory, fold, target)) if target else None
        val = CaseTable.from_pool(CasePool.load(val_path))
        column = int(np.argmax(val.f1()))
        folds.append(FoldTables(
            fold=fold,
            threshold=GRID[column],
            column=column,
            val=val,
            test=CaseTable.from_pool(test),
            external=CaseTable.from_pool(external) if external else None,
            test_ap=average_precision(test.detections()),
            external_ap=average_precision(external.detections()) if external else float('nan'),
            pools={TEST: test, **({EXTERNAL: external} if external else {})},
        ))

    return folds


def fold_rows(folds: Sequence[FoldTables]) -> List[dict]:
    rows = []
    for fold in folds:
        test_f1 = fold.test.f1()
        tuned = int(np.argmax(test_f1))
        row = {
            'fold': fold.fold,
            'val_threshold': fold.threshold,
            'test_threshold': GRID[tuned],
            'test_cases': len(fold.test.cases),
            'test_mitoses': int(fold.test.ground_truth.sum()),
            'test_f1_val_threshold': test_f1[fold.column],
            'test_f1_test_threshold': test_f1[tuned],
            'test_inflation': test_f1[tuned] - test_f1[fold.column],
            'test_ap': fold.test_ap,
        }
        if fold.external is not None:
            external_f1 = fold.external.f1()
            row.update({
                'external_cases': len(fold.external.cases),
                'external_mitoses': int(fold.external.ground_truth.sum()),
                'external_f1_val_threshold': external_f1[fold.column],
                'external_f1_test_threshold': external_f1[tuned],
                'external_gain': external_f1[tuned] - external_f1[fold.column],
                'external_ap': fold.external_ap,
            })
        rows.append(row)

    summary = {'mean': 0, 'sd': 1}
    for label, position in summary.items():
        rows.append({'fold': label, **{
            key: spread([row[key] for row in rows[:len(folds)]])[position]
            for key in rows[0] if key != 'fold'
        }})
    return rows


def source_rows(folds: Sequence[FoldTables], orders: Sequence[np.ndarray], n_tune: int) -> List[dict]:
    scores = defaultdict(list)
    cuts = defaultdict(list)

    for fold in folds:
        test, column = fold.test, fold.column
        external_f1 = fold.external.f1() if fold.external is not None else None
        draws = defaultdict(list)

        for order in orders:
            tune, sealed = order[:n_tune], order[n_tune:]
            tune_f1, sealed_f1 = test.f1(tune), test.f1(sealed)
            tuned = int(np.argmax(tune_f1))

            draws[VAL, TUNE].append(tune_f1[column])
            draws[VAL, SEALED].append(sealed_f1[column])
            draws[TEST, TUNE].append(tune_f1[tuned])
            draws[TEST, SEALED].append(sealed_f1[tuned])
            if external_f1 is not None:
                draws[VAL, EXTERNAL].append(external_f1[column])
                draws[TEST, EXTERNAL].append(external_f1[tuned])

            cuts[TEST].append(GRID[tuned])

        cuts[VAL].append(fold.threshold)
        for key, values in draws.items():
            scores[key].append(float(np.mean(values)))

    rows = []
    for source in SOURCES:
        for side in SIDES:
            if (source, side) not in scores:
                continue
            values = np.array(scores[source, side])
            gains = values - np.array(scores[VAL, side])
            rows.append({
                'threshold_from': source, 'scored_on': side,
                'f1_mean': spread(values)[0], 'f1_sd': spread(values)[1],
                'gain_over_val_mean': spread(gains)[0], 'gain_over_val_sd': spread(gains)[1],
                'threshold_mean': float(np.mean(cuts[source])), 'threshold_sd': float(np.std(cuts[source])),
                'folds': len(values), 'repeats': len(orders),
            })
    return rows


def size_rows(folds: Sequence[FoldTables], orders: Sequence[np.ndarray], n_tune: int) -> List[dict]:
    sizes = [size for size in SIZES if size < n_tune] + [n_tune]
    means = {size: defaultdict(list) for size in sizes}
    cuts = {size: [] for size in sizes}
    counted = {size: 0 for size in sizes}

    for fold in folds:
        test, column = fold.test, fold.column
        external_f1 = fold.external.f1() if fold.external is not None else None
        sealed_curves = [test.f1(order[n_tune:]) for order in orders]

        for size in sizes:
            draws = defaultdict(list)
            for order, sealed_f1 in zip(orders, sealed_curves):
                subset = order[:size]
                if not test.ground_truth[subset].sum():
                    continue
                subset_f1 = test.f1(subset)
                tuned = int(np.argmax(subset_f1))
                draws['reported'].append(subset_f1[tuned])
                draws['same_cases_val'].append(subset_f1[column])
                draws['sealed_tuned'].append(sealed_f1[tuned])
                draws['sealed_val'].append(sealed_f1[column])
                if external_f1 is not None:
                    draws['external_tuned'].append(external_f1[tuned])
                    draws['external_val'].append(external_f1[column])
                cuts[size].append(GRID[tuned])

            counted[size] += len(draws['reported'])
            for name, values in draws.items():
                means[size][name].append(float(np.mean(values)))

    rows = []
    for size in sizes:
        fold_means = {name: np.array(values) for name, values in means[size].items()}
        if not fold_means:
            continue
        row = {
            'tune_cases': size, 'draws': counted[size],
            'threshold_mean': float(np.mean(cuts[size])), 'threshold_sd': float(np.std(cuts[size])),
        }
        for prefix, tuned, clean in (
                ('reported', 'reported', 'same_cases_val'),
                ('sealed', 'sealed_tuned', 'sealed_val'),
                ('external', 'external_tuned', 'external_val')
        ):
            if tuned not in fold_means:
                continue
            gains = fold_means[tuned] - fold_means[clean]
            row.update({
                f'{prefix}_f1_tuned': spread(fold_means[tuned])[0],
                f'{prefix}_f1_val': spread(fold_means[clean])[0],
                f'{prefix}_gain_mean': spread(gains)[0],
                f'{prefix}_gain_sd': spread(gains)[1],
            })
        rows.append(row)
    return rows


def external_rows(folds: Sequence[FoldTables]) -> List[dict]:
    if not folds or folds[0].external is None:
        return []

    rows = []
    for domain in sorted(set(folds[0].external.domains)):
        at_val, at_test = [], []
        for fold in folds:
            external = fold.external
            members = np.flatnonzero(external.domains == domain)
            domain_f1 = external.f1(members)
            at_val.append(domain_f1[fold.column])
            at_test.append(domain_f1[int(np.argmax(fold.test.f1()))])

        members = np.flatnonzero(folds[0].external.domains == domain)
        gains = np.array(at_test) - np.array(at_val)
        rows.append({
            'domain': domain, 'cases': len(members),
            'mitoses': int(folds[0].external.ground_truth[members].sum()),
            'f1_val_threshold_mean': spread(at_val)[0], 'f1_val_threshold_sd': spread(at_val)[1],
            'f1_test_threshold_mean': spread(at_test)[0], 'f1_test_threshold_sd': spread(at_test)[1],
            'gain_mean': spread(gains)[0], 'gain_sd': spread(gains)[1],
        })
    return rows


def interval_rows(folds: Sequence[FoldTables], resamples: int, seed: int) -> List[dict]:
    tuned = {TEST: [GRID[int(np.argmax(fold.test.f1()))] for fold in folds], VAL: [fold.threshold for fold in folds]}
    rows = []
    for side in folds[0].pools:
        pools = [fold.pools[side] for fold in folds]
        if any(not np.array_equal(pool.cases, pools[0].cases) for pool in pools):
            raise ValueError(f'The folds were scored on different {side} cases; no case bootstrap possible')
        weights = np.vstack([np.ones(len(pools[0].cases)), case_weights(pools[0], resamples, seed)])
        mean_f1 = {
            source: np.mean([
                bootstrap_f1(replace(pool, val_threshold=threshold), weights)
                for pool, threshold in zip(pools, tuned[source])
            ], axis=0) for source in SOURCES
        }
        series = {
            ('f1', VAL): mean_f1[VAL],
            ('f1', TEST): mean_f1[TEST],
            ('f1_gain', f'{TEST}-{VAL}'): mean_f1[TEST] - mean_f1[VAL],
        }
        for (metric, source), values in series.items():
            low, high = np.percentile(values[1:], [2.5, 97.5])
            rows.append({
                'scored_on': side, 'metric': metric, 'threshold_from': source, 'mean': values[0],
                'ci_lo': low, 'ci_hi': high, 'folds': len(folds), 'cases': len(pools[0].cases), 'resamples': resamples,
            })
    return rows


def _write(rows: Sequence[dict], path: Path) -> Path:
    fields = list(rows[0])
    shown = lambda value: round(float(value), 6) if isinstance(value, (float, np.floating)) else value
    write_csv(path, fields, [[shown(row.get(field, '')) for field in fields] for row in rows])
    return path


def print_summary(
        folds_table: Sequence[dict],
        sources: Sequence[dict],
        sizes: Sequence[dict],
        intervals: Sequence[dict],
        split: str
):
    mean = next(row for row in folds_table if row['fold'] == 'mean')
    logger.section(f'Detection threshold tuned on the test set: {split} ({len(folds_table) - 2} folds)')
    logger.result('Validation threshold', f'{mean["val_threshold"]:.3f}')
    logger.result('Test-tuned threshold', f'{mean["test_threshold"]:.3f}')
    logger.result('Test F1, validation threshold', f'{mean["test_f1_val_threshold"]:.4f}')
    logger.result('Test F1, test threshold', f'{mean["test_f1_test_threshold"]:.4f}')
    logger.result('Inflation', f'{mean["test_inflation"]:+.4f}')
    logger.result('Test AP (no threshold)', f'{mean["test_ap"]:.4f}')
    if 'external_gain' in mean:
        logger.result('External F1, validation threshold', f'{mean["external_f1_val_threshold"]:.4f}')
        logger.result('External F1, test threshold', f'{mean["external_f1_test_threshold"]:.4f}')

    logger.subsection(f'95% CI from {intervals[0]["resamples"]} case resamples per scanner (whole test set)')
    for row in intervals:
        source = f' ({row["threshold_from"]} threshold)' if row['metric'] == 'f1' else ''
        logger.result(
            f'{row["scored_on"]} {row["metric"]}{source}',
            f'{row["mean"]:.4f} [{row["ci_lo"]:.4f}, {row["ci_hi"]:.4f}]', width=36)

    logger.subsection('Threshold source x scored on (repeated tune / sealed halves)')
    for row in sources:
        logger.result(
            f'{row["threshold_from"]} -> {row["scored_on"]}',
            f'F1 {row["f1_mean"]:.4f} ± {row["f1_sd"]:.4f} | gain over val {row["gain_over_val_mean"]:+.4f}')

    logger.subsection('Cases used for tuning')
    for row in sizes:
        logger.result(
            f'{row["tune_cases"]} case(s)',
            f'reported {row["reported_gain_mean"]:+.4f} | sealed {row["sealed_gain_mean"]:+.4f}'
            + (f' | external {row["external_gain_mean"]:+.4f}' if 'external_gain_mean' in row else ''))


def analyze_thresholds(
        cohort: str,
        run_name: str,
        split: str,
        target: Optional[str] = None,
        repeats: int = 1000,
        seed: int = 42
) -> List[Path]:
    directory = full_detections_dir(cohort, run_name, split)
    folds = load_folds(directory, target)
    if not folds:
        raise FileNotFoundError(f'No detection files under {directory}; run midog-thr-predict first')

    floored = [
        f'fold {fold.fold} ({source})' for fold in folds
        for source, table in ((VAL, fold.val), (TEST, fold.test)) if int(np.argmax(table.f1())) == 0
    ]
    if floored:
        logger.warning(f'Threshold tuned to the lowest saved score {GRID[0]}, the optimum may lie below it: {floored}')

    lowest = min(min(fold.threshold, GRID[int(np.argmax(fold.test.f1()))]) for fold in folds)
    capped = {name: score for name, score in load_coverage(directory).items() if score > lowest}
    if capped:
        logger.warning(f'The per-patch cap cut detections above the lowest tuned threshold {lowest}: {capped}')

    cases = folds[0].test.cases
    if any(not np.array_equal(fold.test.cases, cases) for fold in folds):
        raise ValueError('The folds do not share one test set')

    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(cases)) for _ in range(repeats)]
    n_tune = len(cases) // 2

    tables = {
        'folds': fold_rows(folds),
        'sources': source_rows(folds, orders, n_tune),
        'tune_size': size_rows(folds, orders, n_tune),
        'external': external_rows(folds),
        'ci': interval_rows(folds, repeats, CI_SEED),
    }
    print_summary(tables['folds'], tables['sources'], tables['tune_size'], tables['ci'], split)

    out_dir = isolated(reports_dir(cohort=cohort))
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        _write(rows, out_dir / f'{table_stem(run_name, split, target)}_{name}.csv')
        for name, rows in tables.items() if rows
    ]
