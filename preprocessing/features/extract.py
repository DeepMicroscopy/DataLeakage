import time
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Dict, List, Optional

import torch
from tqdm import tqdm

from data.utils.cohort import project_label, write_csv
from data.utils.cptac_clinical import read_excluded_cases
from data.utils.cptac_cohort import SLIDE_MODALITY
from data.utils.loader import load_cohort
from preprocessing.features.augment import DEFAULT_SEED, augmentation
from preprocessing.features.encoders import DEFAULT_ENCODER, DEFAULT_WEIGHTS, build_encoder
from preprocessing.features.slide import DTYPES, extract_slide
from preprocessing.readers import slide_exists
from utils.config import config
from utils.logger import logger

REPORT_CSV = 'feature_report.csv'
REPORT_FIELDS = (
    'file_id', 'file_name', 'project_id',
    'status', 'n_patches', 'embed_dim',
    'patch_size_level0', 'slide_mpp', 'seconds'
)

SKIPPED_CSV = 'skipped_slides.csv'
PROTOCOL_TXT = 'feature_protocol.txt'
SKIPPED_FIELDS = ('file_id', 'file_name', 'project_id', 'status', 'reason', 'n_patches')
SKIP_REASONS = {
    'missing_file': 'slide not downloaded to the cohort directory',
    'missing_coords': 'tiling produced no coords file for this slide',
    'no_geometry': 'coords file lacks patch_size_level0, tile geometry unknown',
    'no_tiles': 'coords file is empty',
    'failed': 'reader or encoder raised, see the run log',
}


@dataclass(frozen=True)
class FeatureSpec:
    encoder: str = DEFAULT_ENCODER
    weights: str = DEFAULT_WEIGHTS
    input_size: int = 224
    batch_size: int = 256
    num_workers: int = 8
    device: str = 'cuda'
    amp: bool = True
    dtype: str = 'float32'

    def __post_init__(self):
        if self.dtype not in DTYPES: raise ValueError(f"Unknown dtype '{self.dtype}'; expected one of {sorted(DTYPES)}")
        if self.input_size < 1: raise ValueError(f"input_size must be >= 1, got {self.input_size}")
        if self.batch_size < 1: raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")

    @classmethod
    def from_config(cls) -> 'FeatureSpec':
        get = lambda key, default: config.get(f'preprocessing.features.{key}', default)
        return cls(
            encoder=get('encoder', DEFAULT_ENCODER),
            weights=get('weights', DEFAULT_WEIGHTS),
            input_size=get('input_size', 224),
            batch_size=get('batch_size', 256),
            num_workers=get('num_workers', 8),
            device=get('device', 'cuda'),
            amp=get('amp', True),
            dtype=get('dtype', 'float32'),
        )

    def resolved_device(self) -> str:
        if not torch.cuda.is_available():
            raise ValueError(f"Device '{self.device}' requested but CUDA is not available")
        return self.device


class FeatureRunner:

    def __init__(
            self,
            cohort: str,
            spec: Optional[FeatureSpec] = None,
            limit: Optional[int] = None,
            slide_filters: Optional[List[str]] = None,
            force: bool = False,
            patches_root: Optional[Path] = None,
            out_root: Optional[Path] = None,
            specimen: Optional[str] = None,
            tissue: Optional[str] = None,
            exclude_cases: Optional[Path] = None,
            augment: Optional[str] = None,
            augment_seed: int = DEFAULT_SEED,
            file_ids: Optional[Collection[str]] = None,
    ):
        if augment and out_root is None:
            raise ValueError('Augmented features need an explicit out_root')
        if augment and force:
            raise ValueError('--force is refused for augmented features')

        self.cohort_name = cohort
        self.specimen = specimen or config.get('preprocessing.tiling.specimen', None)
        self.tissue = tissue or config.get('preprocessing.tiling.tissue', None)
        self.dropped_cases = read_excluded_cases(exclude_cases)
        self.cohort = load_cohort(
            config.dataset_root / cohort, read_headers=True,
            specimen=self.specimen, tissue=self.tissue,
            modalities=(SLIDE_MODALITY,),
            exclude_cases=self.dropped_cases
        )
        self.spec = spec or FeatureSpec.from_config()
        self.limit = limit
        self.slide_filters = [f.lower() for f in (slide_filters or [])]
        self.force = force
        self.augment_name = augment
        self.augment = augmentation(augment) if augment else None
        self.augment_seed = augment_seed
        self.file_ids = set(file_ids) if file_ids is not None else None
        self.device = self.spec.resolved_device()

        self.amp = self.spec.amp and self.device.startswith('cuda')

        self.patches_dir = (Path(patches_root) if patches_root else config.cache_dir / 'patches' / cohort)
        self.out_dir = (Path(out_root) if out_root else config.cache_dir / 'features' / cohort / self.spec.encoder)

        self.encoder = None

    def _selected(self) -> List[dict]:
        slides = self.cohort.slides
        if self.file_ids is not None:
            slides = [s for s in slides if self.cohort.slide_record(s)['file_id'] in self.file_ids]
        if self.slide_filters:
            slides = [s for s in slides if self._matches(s)]
        return slides[:self.limit] if self.limit else slides

    def _matches(self, slide: dict) -> bool:
        record = self.cohort.slide_record(slide)
        haystack = f"{record['file_name']} {record['file_id']}".lower()
        return any(f in haystack for f in self.slide_filters)

    def _paths(self, slide: dict):
        key = self.cohort.slide_key(slide)
        source = self.cohort.slide_path(slide)
        coords = self.patches_dir / f'{key}.h5'
        out = self.out_dir / f'{key}.h5'
        return source, coords, out

    def run(self) -> List[dict]:
        slides = self._selected()

        logger.header(f'Extracting features for {len(slides)} slide(s) from {self.cohort_name}')
        self.encoder = build_encoder(self.spec.encoder, self.spec.weights)
        self.encoder.model.to(self.device)

        logger.result('Encoder', f'{self.encoder.label} -> {self.encoder.embed_dim}-d')
        logger.result('Input', f'{self.spec.input_size} px')
        logger.result('Device', f'{self.device} (amp={self.amp})')
        logger.result('Batch / workers', f'{self.spec.batch_size} / {self.spec.num_workers}')
        dropped = getattr(self.cohort, 'dropped_modality', 0)
        if dropped:
            logger.result('Non-slide series', f'{dropped} dropped (not {SLIDE_MODALITY})')
        if self.tissue:
            logger.result('Tissue', self.tissue)
        if self.dropped_cases:
            logger.result('Clinical exclusions', f'{len(self.dropped_cases)} case(s)')
        if self.augment_name:
            logger.result('Augmentation', f'{self.augment_name} (seed {self.augment_seed})')
        logger.result('Coords', self.patches_dir)
        logger.result('Output', self.out_dir)

        rows = []
        for slide in tqdm(slides, unit='slide'):
            rows.append(self._run_one(slide))

        self._report(rows)
        return rows

    def _run_one(self, slide: dict) -> dict:
        source, coords, out = self._paths(slide)
        record = self.cohort.slide_record(slide)
        row = {
            **record, 'n_patches': 0,
            'embed_dim': '', 'patch_size_level0': '', 'slide_mpp': '', 'seconds': ''
        }

        if not coords.exists(): return {**row, 'status': 'missing_coords'}
        if not slide_exists(source): return {**row, 'status': 'missing_file'}
        if out.exists() and not self.force: return {**row, 'status': 'cached'}

        start = time.time()
        try:
            stats = extract_slide(
                source, coords, out, self.encoder,
                input_size=self.spec.input_size,
                batch_size=self.spec.batch_size,
                num_workers=self.spec.num_workers,
                device=self.device,
                amp=self.spec.amp,
                dtype=self.spec.dtype,
                extra_attrs=self._attrs(record),
                augment=self.augment,
                augment_seed=self.augment_seed,
            )
        except Exception as exc:
            logger.error(f"{record['file_name']}: {exc}")
            return {**row, 'status': 'failed'}

        return {**row, **stats, 'seconds': round(time.time() - start, 1)}

    def _attrs(self, record: dict) -> dict:
        if not self.augment_name:
            return record
        return {**record, 'augmentation': self.augment_name, 'augment_seed': self.augment_seed}

    def _report(self, rows: List[dict]):
        report = self.out_dir / REPORT_CSV
        write_csv(
            report,
            REPORT_FIELDS, [
                [
                    row.get(field, '') for field in REPORT_FIELDS
                ] for row in rows
            ]
        )

        by_status: Dict[str, List[dict]] = {}
        for row in rows:
            by_status.setdefault(row['status'], []).append(row)

        logger.subsection('Feature extraction summary')
        for status, group in sorted(by_status.items()):
            logger.result(status, len(group))

        embedded = by_status.get('ok', [])
        if embedded:
            counts = sorted(row['n_patches'] for row in embedded)
            logger.result('patches min/median/max', f'{counts[0]:,} / {counts[len(counts) // 2]:,} / {counts[-1]:,}')
            logger.result('tiles embedded', f'{sum(counts):,}')

        skipped = [row for status in SKIP_REASONS for row in by_status.get(status, [])]
        for row in skipped:
            logger.warning(f"{row['file_name']}: {row['status']}")

        logger.result('Report', report)
        logger.result('Skipped', self._write_skipped(skipped))
        logger.result('Protocol', self._write_protocol(rows, by_status, skipped))

    def _write_protocol(self, rows: List[dict], by_status: dict, skipped: List[dict]) -> Path:
        total = len(rows) or 1
        lines = [
            'Feature extraction protocol',
            '=' * 60,
            f'Cohort           : {self.cohort_name}',
            f'Encoder          : {self.encoder.label}'
            f' -> {self.encoder.embed_dim}-d, {self.spec.input_size} px input',
            f'Precision        : stored {self.spec.dtype},'
            f' amp={self.amp} on {self.device}',
            f'Augmentation     : {self.augment_name or "none"}'
            + (f' (seed {self.augment_seed})' if self.augment_name else ''),
            f'Coords           : {self.patches_dir}',
            f'Output           : {self.out_dir}',
            '',
            f'Slides processed : {len(rows)}',
        ]
        for status, group in sorted(by_status.items()):
            lines.append(f'  {status:<14} {len(group):>5}  ({len(group) / total:6.1%})')

        embedded = by_status.get('ok', [])
        if embedded:
            counts = sorted(row['n_patches'] for row in embedded)
            lines += [
                '',
                f'Tiles embedded: {sum(counts):,} total',
                f'  per slide: min {counts[0]:,} / median '
                f'{counts[len(counts) // 2]:,} / max {counts[-1]:,}',
            ]

        lines += ['', f'Skipped: {len(skipped)} of {len(rows)}  ({len(skipped) / total:.1%})']
        for status in SKIP_REASONS:
            group = by_status.get(status, [])
            if not group:
                continue
            lines.append(f'  {status:<14} {len(group):>5}  -- {SKIP_REASONS[status]}')
            by_project: Dict[str, int] = {}
            for row in group:
                label = project_label(row['project_id'])
                by_project[label] = by_project.get(label, 0) + 1
            lines.append('  ' + ' ' * 14 + '         by class: '
                         + ', '.join(f'{k} {v}' for k, v in sorted(by_project.items())))
        if skipped:
            lines.append(f'  slide list     -> {SKIPPED_CSV}')

        path = self.out_dir / PROTOCOL_TXT
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return path

    def _write_skipped(self, skipped: List[dict]) -> Path:
        path = self.out_dir / SKIPPED_CSV
        write_csv(
            path,
            SKIPPED_FIELDS,
            [
                [
                    SKIP_REASONS[row['status']] if field == 'reason' else row.get(field, '')
                    for field in SKIPPED_FIELDS
                ]
                for row in sorted(skipped, key=lambda r: (r['status'], r['file_name']))
            ]
        )
        return path
