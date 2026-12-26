from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from preprocessing.scc.catch import CATCH, CatchCohort
from preprocessing.scc.tiling import TileSpec
from training.mil_mlp.hp_analysis import _pyplot, _save_figure, write_csv
from training.unet import SlidingWindowPredictor, UNetPlan, load_fold_networks
from training.unet.catch import LEVEL, MAX_TILES, METRICS, RAW, catch_dir, predict_slide, read_slides, save_slide
from training.unet.catch import scores as catch_scores
from training.unet.predict import InferenceSettings
from training.unet.test_ci import scores as test_scores
from utils.config import config
from utils.logger import logger
from utils.study import isolated

RUNS_PER_GROUP = 6
SLIDES_SUBDIR = 'slides'
ENSEMBLE = 'ensemble'
VAL_PICK, TEST_PICK = 'val', 'test'
CI_SEED = 42

Counts = Dict[str, np.ndarray]
Pair = Tuple[str, str]


@dataclass(frozen=True)
class StudyRun:
    label: str
    checkpoints: Tuple[Path, ...]
    plan: UNetPlan


class FoldPredictor:
    def __init__(self, predictor: SlidingWindowPredictor):
        self.predictor = predictor
        self.last: Optional[torch.Tensor] = None

    def predict_logits(self, image: torch.Tensor) -> torch.Tensor:
        self.last = self.predictor.predict_logits(image)
        return self.last


class EnsemblePredictor:
    def __init__(self, folds: Sequence[FoldPredictor]):
        self.folds = folds

    def predict_logits(self, image: torch.Tensor) -> torch.Tensor:
        return torch.stack([fold.last for fold in self.folds]).mean(dim=0)


@dataclass
class Member:
    split: str
    patch_size: Tuple[int, ...]
    predictor: object
    postprocessing: None = None


def run_members(run: StudyRun, settings: InferenceSettings) -> List[Member]:
    folds = [
        FoldPredictor(SlidingWindowPredictor(
            [network], run.plan,
            device=settings.device,
            tile_step_size=settings.tile_step_size,
            use_gaussian=settings.use_gaussian,
            use_mirroring=settings.use_mirroring,
            amp=settings.amp,
        ))
        for network in load_fold_networks(run.checkpoints, run.plan, device=settings.device)
    ]
    patch = tuple(int(size) for size in run.plan.patch_size)
    members = [Member(f'fold{fold}', patch, predictor) for fold, predictor in enumerate(folds)]
    return members + [Member(ENSEMBLE, patch, EnsemblePredictor(folds))]


def study_catch_dir(model_name: str, *parts: str) -> Path:
    return isolated(catch_dir(model_name).joinpath(*parts))


def other_study_catch_dir(root: Path, model_name: str, *parts: str) -> Path:
    return Path(root) / catch_dir(model_name).relative_to(config.output_dir).joinpath(*parts)


def run_slides_dir(directory: Path, label: str) -> Path:
    return Path(directory) / SLIDES_SUBDIR / label


def _predict_group(
        cohort: CatchCohort,
        slides: Sequence,
        runs: Sequence[StudyRun],
        directory: Path,
        spec: TileSpec,
        max_tiles: int,
        seed: int,
        settings: InferenceSettings
):
    target = lambda run, slide: isolated(run_slides_dir(directory, run.label) / f'{slide.key}.npz')
    names = ', '.join(run.label for run in runs)
    pending = [slide for slide in slides if not all(target(run, slide).exists() for run in runs)]
    if not pending:
        logger.info(f'{names}: all {len(slides)} CATCH slides scored, skipped')
        return

    members = {run.label: run_members(run, settings) for run in runs}
    logger.section(f'CATCH external test: {len(pending)} of {len(slides)} slides, {len(runs)} runs ({names}), '
                   f'up to {max_tiles} tiles/slide')
    for position, slide in enumerate(pending, start=1):
        missing = [run for run in runs if not target(run, slide).exists()]
        models = [member for run in missing for member in members[run.label]]
        result = predict_slide(cohort, slide, models, spec, max_tiles, seed)
        start = 0
        for run in missing:
            rows = slice(start, start + len(members[run.label]))
            start = rows.stop
            path = target(run, slide)
            path.parent.mkdir(parents=True, exist_ok=True)
            save_slide({
                RAW: result[RAW][rows], 'members': result['splits'][rows],
                **{key: result[key] for key in ('patient', 'tumour_type', 'tiles', 'candidates')},
                'max_tiles': np.array(max_tiles), 'seed': np.array(seed),
            }, path)
        logger.progress(f'[{position}/{len(pending)}] {slide.key}  {int(result["tiles"])} of '
                        f'{int(result["candidates"])} tiles')


def predict_study_catch(
        cohort: CatchCohort,
        runs: Sequence[StudyRun],
        directory: Path,
        max_tiles: int = MAX_TILES,
        seed: int = CI_SEED,
        settings: Optional[InferenceSettings] = None,
        limit: Optional[int] = None,
        exclude_patients: Sequence[str] = ()
) -> Path:
    settings = settings or InferenceSettings.from_config()
    spec = TileSpec.from_config()
    excluded = set(exclude_patients)
    slides = [slide for slide in cohort.slides if slide.sample_id not in excluded]
    if excluded:
        logger.result('CATCH slides left out', f'{len(cohort.slides) - len(slides)} from {len(excluded)} patients')
    slides = slides[:limit] if limit else slides
    for start in range(0, len(runs), RUNS_PER_GROUP):
        _predict_group(cohort, slides, runs[start:start + RUNS_PER_GROUP], directory, spec, max_tiles, seed, settings)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return directory


def load_catch_counts(
        directories: Dict[str, Path],
        exclude_patients: Sequence[str] = ()
) -> Tuple[List[str], Counts]:
    found = {label: read_slides(directory) for label, directory in directories.items()}
    absent = [label for label, slides in found.items() if not slides]
    if absent:
        logger.warning(f'No CATCH predictions yet for {len(absent)} of {len(found)} runs: {", ".join(absent)}')
    found = {label: slides for label, slides in found.items() if slides}
    if not found:
        raise FileNotFoundError(f'No CATCH predictions under {next(iter(directories.values())).parent}')

    keys = sorted(set().union(*found.values()))
    complete = {}
    for label, slides in found.items():
        if len(slides) == len(keys):
            complete[label] = slides
        else:
            logger.warning(f'Skipping {label}: {len(slides)} of {len(keys)} CATCH slides scored')
    if not complete:
        raise ValueError(f'No run is scored on all {len(keys)} CATCH slides yet')

    first = next(iter(complete.values()))
    patients = sorted({str(first[key]['patient']) for key in keys})
    leaked = sorted(set(patients) & set(exclude_patients))
    if leaked:
        raise ValueError(f'CATCH patients used for training are in the predictions: {leaked[:5]}')
    row_of = {patient: row for row, patient in enumerate(patients)}

    counts = {}
    for label, slides in complete.items():
        shape = slides[keys[0]][RAW].shape
        total = np.zeros((shape[0], len(patients), *shape[1:]), dtype=np.int64)
        for key in keys:
            for field in ('tiles', 'max_tiles', 'seed'):
                if int(slides[key][field]) != int(first[key][field]):
                    raise ValueError(f'{key} was scored on a different tile draw in {label} ({field}); '
                                     f'use one --max-tiles and one seed for every run')
            total[:, row_of[str(slides[key]['patient'])]] += slides[key][RAW]
        counts[label] = total
    logger.result('CATCH', f'{len(keys)} slides from {len(patients)} patients, {len(counts)} of {len(directories)} runs')
    return patients, counts


def fold_counts(counts: Counts) -> Counts:
    return {label: matrices[:-1] for label, matrices in counts.items()}


def ensemble_counts(counts: Counts) -> Counts:
    return {label: matrices[-1:] for label, matrices in counts.items()}


def load_test_counts(paths: Dict[str, Path]) -> Tuple[List[str], Counts]:
    samples, counts = None, {}
    for label, path in paths.items():
        record = np.load(path)
        names = [str(sample) for sample in record['test_samples']]
        if samples is None:
            samples = names
        if names != samples:
            raise ValueError(f'{path} was scored on other test samples than the runs before it')
        counts[label] = np.concatenate([record['test_fold_confusion'], record['test_confusion'][None]])
    if not counts:
        raise FileNotFoundError('No own-test predictions to score')
    return samples, counts


def pick_runs(paths: Dict[str, Path]) -> Dict[str, str]:
    val, test = {}, {}
    for label, path in paths.items():
        record = np.load(path)
        val[label] = test_scores(record['val_confusion'].sum(axis=0))['dice']
        test[label] = test_scores(record['test_confusion'].sum(axis=0))['dice']
    return {VAL_PICK: max(val, key=val.get), TEST_PICK: max(test, key=test.get)}


def pick_tags(labels: Sequence[str], picks: Dict[str, str]) -> Dict[str, dict]:
    return {label: {'picked_by': '|'.join(side for side, chosen in picks.items() if chosen == label)}
            for label in labels}


def pick_pairs(picks: Dict[str, str]) -> List[Pair]:
    if picks[VAL_PICK] == picks[TEST_PICK]:
        logger.info(f'Validation and test pick the same run ({picks[VAL_PICK]}), so there is no pick delta')
        return []
    return [(picks[VAL_PICK], picks[TEST_PICK])]


def _mean_scores(matrices: np.ndarray, score: Callable) -> np.ndarray:
    return np.mean([[score(matrix)[metric] for metric in METRICS] for matrix in matrices], axis=0)


def _interval(values: np.ndarray) -> Tuple[float, float]:
    tail = (100.0 - LEVEL) / 2
    lo, hi = np.nanpercentile(values, [tail, 100.0 - tail])
    return round(float(lo), 6), round(float(hi), 6)


def interval_tables(
        counts: Counts,
        score: Callable,
        unit: str,
        tags: Dict[str, dict],
        pairs: Sequence[Pair],
        resamples: int = 1000,
        seed: int = CI_SEED
) -> Tuple[List[dict], List[dict]]:
    size = next(iter(counts.values())).shape[1]
    draws = np.random.default_rng(seed).integers(size, size=(resamples, size))
    weights = np.stack([np.bincount(draw, minlength=size) for draw in draws])

    point, boot, rows = {}, {}, []
    for label, matrices in counts.items():
        point[label] = _mean_scores(matrices.sum(axis=1), score)
        resampled = np.tensordot(weights, matrices, axes=(1, 1))
        boot[label] = np.array([_mean_scores(draw, score) for draw in resampled])
        for m, metric in enumerate(METRICS):
            lo, hi = _interval(boot[label][:, m])
            rows.append({'run': label, **tags.get(label, {}), 'metric': metric, unit: size, 'models': len(matrices),
                         'resamples': resamples, 'estimate': round(float(point[label][m]), 6), 'lo': lo, 'hi': hi})

    deltas = []
    for a, b in dict.fromkeys(pairs):
        if a not in counts or b not in counts:
            continue
        for m, metric in enumerate(METRICS):
            lo, hi = _interval(boot[b][:, m] - boot[a][:, m])
            deltas.append({'from': a, 'to': b, 'metric': metric, 'paired': True,
                           'delta': round(float(point[b][m] - point[a][m]), 6), 'lo': lo, 'hi': hi,
                           'excludes_zero': lo > 0 or hi < 0})
    return rows, deltas


def write_interval_plot(rows: Sequence[dict], title: str, path: Path) -> Optional[Path]:
    plt = _pyplot()
    if plt is None:
        return None
    dice = [row for row in rows if row['metric'] == 'dice'][::-1]
    estimate = np.array([row['estimate'] for row in dice])
    spread = [estimate - [row['lo'] for row in dice], [row['hi'] for row in dice] - estimate]
    figure, axis = plt.subplots(figsize=(7.0, 1.4 + 0.26 * len(dice)))
    axis.errorbar(estimate, range(len(dice)), xerr=np.clip(spread, 0, None), fmt='o', markersize=4, capsize=3)
    axis.set_yticks(range(len(dice)), [row['run'] for row in dice])
    axis.set(title=title, xlabel=f'Dice ({LEVEL:.0f}% CI)')
    figure.tight_layout()
    return _save_figure(plt, figure, isolated(path))


def _report(title: str, stem: Path, rows: List[dict], deltas: List[dict]) -> List[Path]:
    logger.section(title)
    for row in (row for row in rows if row['metric'] == 'dice'):
        picked = f"  picked by {row['picked_by']}" if row.get('picked_by') else ''
        logger.result(row['run'], f"dice {row['estimate']:.4f} [{row['lo']:.4f}, {row['hi']:.4f}]{picked}", width=28)
    for row in (row for row in deltas if row['metric'] == 'dice'):
        mark = '' if row['excludes_zero'] else '  (CI includes 0)'
        logger.result(f"{row['from']} -> {row['to']}",
                      f"{row['delta']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]{mark}", width=44)

    paths = [write_csv(rows, stem.with_name(f'{stem.name}.csv'))]
    if deltas:
        paths.append(write_csv(deltas, stem.with_name(f'{stem.name}_delta.csv')))
    paths.append(write_interval_plot(rows, title, stem.with_name(f'{stem.name}.png')))
    return [path for path in paths if path]


def write_test_ci(
        counts: Counts, tags: Dict[str, dict], pairs: Sequence[Pair], stem: Path, heading: str, resamples: int
) -> List[Path]:
    rows, deltas = interval_tables(counts, test_scores, 'samples', tags, pairs, resamples)
    return _report(f'{heading} | own test, sample bootstrap', stem, rows, deltas)


def write_catch_ci(
        counts: Counts, tags: Dict[str, dict], pairs: Sequence[Pair], stem: Path, heading: str, resamples: int
) -> List[Path]:
    rows, deltas = interval_tables(counts, catch_scores, 'patients', tags, pairs, resamples)
    return _report(f'{heading} | {CATCH}, patient bootstrap', stem, rows, deltas)
