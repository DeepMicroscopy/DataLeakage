import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from preprocessing.scc.cohort import BACKGROUND, INDEX_NAMES, NUM_CLASSES
from preprocessing.scc.tiling import read_index, slide_paths
from utils.logger import logger

FINGERPRINT_FILENAME = 'nnunet_fingerprint.json'
SAMPLES_PER_CASE = 10000
MAX_SAMPLED_SLIDES = 32


@dataclass
class IntensityProperties:
    mean: float
    std: float
    minimum: float
    maximum: float
    percentile_00_5: float
    percentile_99_5: float

    @classmethod
    def from_samples(cls, samples: np.ndarray) -> 'IntensityProperties':
        return cls(
            mean=float(np.mean(samples)),
            std=float(np.std(samples)),
            minimum=float(np.min(samples)),
            maximum=float(np.max(samples)),
            percentile_00_5=float(np.percentile(samples, 0.5)),
            percentile_99_5=float(np.percentile(samples, 99.5)),
        )


@dataclass
class DatasetFingerprint:
    num_cases: int
    num_channels: int
    num_classes: int
    spacings: List[List[float]]
    shapes: List[List[int]]
    class_pixel_counts: Dict[int, int]
    foreground_intensity_properties_per_channel: Dict[int, IntensityProperties] = field(default_factory=dict)
    median_relative_size_after_cropping: float = 1.0
    cohort: str = ''
    target_mpp: float = 0.0

    @property
    def median_spacing(self) -> List[float]:
        return list(np.median(np.vstack(self.spacings), axis=0))

    @property
    def median_shape(self) -> List[int]:
        return [int(value) for value in np.median(np.vstack(self.shapes), axis=0)]

    @property
    def approximate_n_voxels_dataset(self) -> float:
        return float(np.prod(self.median_shape, dtype=np.float64) * self.num_cases)

    @property
    def class_ratios(self) -> Dict[int, float]:
        total = sum(self.class_pixel_counts.values())
        if not total:
            return {index: 0.0 for index in self.class_pixel_counts}
        return {index: count / total for index, count in self.class_pixel_counts.items()}

    def use_mask_for_norm(self) -> bool:
        return self.median_relative_size_after_cropping < 3 / 4

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload['class_pixel_counts'] = {str(k): int(v) for k, v in self.class_pixel_counts.items()}
        payload['foreground_intensity_properties_per_channel'] = {
            str(k): asdict(v) if not isinstance(v, dict) else v
            for k, v in self.foreground_intensity_properties_per_channel.items()}
        return payload

    @classmethod
    def from_dict(cls, values: dict) -> 'DatasetFingerprint':
        return cls(
            num_cases=int(values['num_cases']),
            num_channels=int(values['num_channels']),
            num_classes=int(values['num_classes']),
            spacings=[[float(v) for v in row] for row in values['spacings']],
            shapes=[[int(v) for v in row] for row in values['shapes']],
            class_pixel_counts={int(k): int(v) for k, v in values['class_pixel_counts'].items()},
            foreground_intensity_properties_per_channel={
                int(k): IntensityProperties(**v) for k, v in
                values.get('foreground_intensity_properties_per_channel', {}).items()
            },
            median_relative_size_after_cropping=float(values.get('median_relative_size_after_cropping', 1.0)),
            cohort=str(values.get('cohort', '')),
            target_mpp=float(values.get('target_mpp', 0.0)),
        )

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / FINGERPRINT_FILENAME
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')
        return path

    @classmethod
    def load(cls, directory: Path) -> 'DatasetFingerprint':
        path = Path(directory)
        if path.is_dir():
            path = path / FINGERPRINT_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f'No dataset fingerprint at {path}. Run "python main.py scc-plan" first.')
        return cls.from_dict(json.loads(path.read_text(encoding='utf-8')))

    def report(self) -> List[str]:
        shape = 'x'.join(str(value) for value in self.median_shape)
        spacing = ' '.join(f'{value:.4f}' for value in self.median_spacing)
        lines = [
            f'{"cases":<28} {self.num_cases:,}',
            f'{"channels":<28} {self.num_channels}',
            f'{"classes":<28} {self.num_classes} (incl. background)',
            f'{"median shape":<28} {shape}',
            f'{"median spacing (mpp)":<28} {spacing}',
            f'{"approx. voxels in dataset":<28} {self.approximate_n_voxels_dataset:,.0f}',
            f'{"normalisation":<28} z-score per channel per case'
            f'{" inside nonzero mask" if self.use_mask_for_norm() else ""}',
            '',
            f'{"class":<20} {"pixels":>16} {"share":>9}',
            '-' * 47,
        ]
        ratios = self.class_ratios
        for index in sorted(self.class_pixel_counts):
            lines.append(f'{INDEX_NAMES.get(index, index):<20} '
                         f'{self.class_pixel_counts[index]:>16,} '
                         f'{ratios[index]:>8.2%}')
        if self.foreground_intensity_properties_per_channel:
            lines += ['', f'{"channel":<10} {"mean":>9} {"std":>9} {"0.5%":>9} {"99.5%":>9}',
                      '-' * 49]
            for channel in sorted(self.foreground_intensity_properties_per_channel):
                stats = self.foreground_intensity_properties_per_channel[channel]
                lines.append(f'{channel:<10} {stats.mean:>9.2f} {stats.std:>9.2f} '
                             f'{stats.percentile_00_5:>9.2f} {stats.percentile_99_5:>9.2f}')
        return lines


def _sample_foreground_intensities(
        tiles: Sequence[dict],
        tiles_dir: Path,
        rng: np.random.Generator,
        max_slides: int = MAX_SAMPLED_SLIDES,
        samples_per_case: int = SAMPLES_PER_CASE,
) -> Dict[int, IntensityProperties]:
    by_slide: Dict[str, List[dict]] = {}
    for tile in tiles:
        by_slide.setdefault(tile['slide_key'], []).append(tile)

    keys = sorted(by_slide)
    if len(keys) > max_slides:
        keys = [keys[index] for index in rng.choice(len(keys), size=max_slides, replace=False)]

    per_channel: Dict[int, List[np.ndarray]] = {}
    for slide_key in keys:
        image_path, mask_path = slide_paths(tiles_dir, slide_key)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        foreground = np.argwhere(mask != BACKGROUND)
        if not len(foreground):
            continue
        take = min(samples_per_case, len(foreground))
        picked = foreground[rng.choice(len(foreground), size=take, replace=False)]
        values = image[picked[:, 0], picked[:, 1]]
        for channel in range(values.shape[1]):
            per_channel.setdefault(channel, []).append(values[:, channel].astype(np.float32))

    return {
        channel: IntensityProperties.from_samples(np.concatenate(samples)) for channel, samples in per_channel.items()
    }


def extract_fingerprint(
        tiles_dir: Path,
        cohort: str = '',
        target_mpp: float = 0.0,
        sample_intensities: bool = True,
        seed: int = 42,
        tiles: Optional[Sequence[dict]] = None,
) -> DatasetFingerprint:
    tiles_dir = Path(tiles_dir)
    tiles = list(tiles) if tiles is not None else read_index(tiles_dir)
    if not tiles:
        raise ValueError(f'No tiles indexed under {tiles_dir}')

    spacing = float(target_mpp) if target_mpp else 1.0
    spacings, shapes = [], []
    counts: Counter = Counter()
    for tile in tiles:
        size = int(tile['size'])
        shapes.append([size, size])
        spacings.append([spacing, spacing])
        for index, count in tile.get('counts', {}).items():
            counts[int(index)] += int(count)

    for index in range(NUM_CLASSES):
        counts.setdefault(index, 0)

    intensities: Dict[int, IntensityProperties] = {}
    if sample_intensities:
        logger.info(f'Sampling foreground intensities from up to {MAX_SAMPLED_SLIDES} slides')
        intensities = _sample_foreground_intensities(
            tiles, tiles_dir, np.random.default_rng(seed))

    return DatasetFingerprint(
        num_cases=len(tiles),
        num_channels=3,
        num_classes=NUM_CLASSES,
        spacings=spacings,
        shapes=shapes,
        class_pixel_counts=dict(counts),
        foreground_intensity_properties_per_channel=intensities,
        median_relative_size_after_cropping=1.0,
        cohort=cohort,
        target_mpp=float(target_mpp),
    )
