from pathlib import Path
from typing import Dict, List, Optional, Tuple

from data.splits.manifest import write_split
from data.splits.report import print_ladder, print_plan, write_reports
from data.splits.schemes import (
    DEFAULT_LOOKUP,
    HEADER_LABELS,
    INSTITUTION,
    LABEL,
    PATIENT,
    SLIDE,
    TILE,
    Institutions,
    Labels,
    slide_records,
)
from data.splits.methods import CohortSplitter
from data.splits.spec import SplitPlan, SplitSpec
from data.utils.loader import load_cohort
from utils.config import config
from utils.logger import logger
from utils.paths import PathManager

DEFAULT_COHORT = 'TCGA/NSCLC'

DEFAULT_EXPERIMENTS = (
    {'name': 'tile-wise', 'split_by': TILE},
    {'name': 'slide-wise', 'split_by': SLIDE},
    {'name': 'patient-wise', 'split_by': PATIENT},
    {'name': 'institution-wise', 'split_by': INSTITUTION},
)


def institution_lookup() -> Optional[Path]:
    configured = config.get('splits.institution_lookup', DEFAULT_LOOKUP)
    return config.dataset_root / configured if configured else None


def label_table(cohort: str) -> Optional[Path]:
    configured = (config.get('splits.labels', {}) or {}).get(cohort)
    return PathManager.resolve(configured) if configured else None


def specs_from_config(overrides: Optional[Dict] = None) -> List[SplitSpec]:
    block = dict(config.get('splits', {}) or {})
    block.pop('institution_lookup', None)
    block.pop('labels', None)
    experiments = block.pop('experiments', None) or list(DEFAULT_EXPERIMENTS)
    applied = {key: value for key, value in (overrides or {}).items() if value is not None}

    specs = [SplitSpec.from_dict({**block, **experiment, **applied}) for experiment in experiments]

    names = [spec.name for spec in specs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate split names in config: {', '.join(duplicates)}")
    return specs


class SplitBuilder:
    def __init__(
            self,
            cohort: str = DEFAULT_COHORT,
            specs: Optional[List[SplitSpec]] = None,
            out_root: Optional[Path] = None,
            report_dir: Optional[Path] = None
    ):
        self.cohort_name = cohort
        self.cohort_dir = config.dataset_root / cohort
        self.specs = specs if specs is not None else specs_from_config()
        self.out_root = Path(out_root) if out_root else None
        self.report_dir = Path(report_dir) if report_dir else None
        self.slides: List[dict] = []
        self.has_institutions = True
        self.labels_path = label_table(cohort)

    def _needs_headers(self) -> bool:
        wanted = {spec.label_by for spec in self.specs} | {spec.stratify_by for spec in self.specs}
        return bool(wanted & set(HEADER_LABELS))

    @property
    def reports_at(self) -> Path:
        return self.report_dir or (config.output_dir / 'analysis' / self.cohort_name / 'splits')

    def load_slides(self):
        logger.step(1, 4, f"Loading cohort from {self.cohort_dir}")
        if not self.cohort_dir.is_dir():
            raise FileNotFoundError(f"Cohort directory not found: {self.cohort_dir}")

        headers = self._needs_headers()
        if headers:
            logger.result('Reading slide headers', 'the label is a DICOM field, so every series is probed')
        cohort = load_cohort(self.cohort_dir, read_headers=headers)
        self.has_institutions = cohort.has_institutions

        institutions = Institutions()
        if cohort.has_institutions:
            lookup = institution_lookup()
            institutions = Institutions.load(lookup)
            if not institutions:
                logger.warning(
                    f"No institution lookup at {lookup}; grouping on raw TSS codes, which "
                    f"TCGA assigns per study ==> institution-wise splits will be misleading"
                )

        self.slides = slide_records(cohort, institutions, self._load_labels())
        if self.labels_path:
            self._drop_unlabelled()

        sites = (f" and {len({s['institution'] for s in self.slides}):,} institutions "
                 f"({len({s['tss'] for s in self.slides}):,} TSS codes)"
                 if self.has_institutions else '')
        logger.success(
            f"Loaded {len(self.slides):,} slides across "
            f"{len({s['case_id'] for s in self.slides}):,} patients{sites}")

    def _load_labels(self) -> Optional[Labels]:
        wants_labels = any(LABEL in (spec.label_by, spec.stratify_by) for spec in self.specs)
        if not self.labels_path:
            if wants_labels:
                raise ValueError(
                    f"--label-by/--stratify-by {LABEL} needs a per-patient table; "
                    f"add {self.cohort_name} under splits.labels in config.yaml")
            return None
        if not self.labels_path.is_file():
            raise FileNotFoundError(
                f"No label table at {self.labels_path}; build it first "
                f"(for NLST: python scripts/nlst_labels.py)")

        labels = Labels.load(self.labels_path)
        logger.result('Label table', f'{self.labels_path} ({len(labels):,} patients)')
        if not wants_labels:
            logger.warning(
                f"{self.cohort_name} has a label table but the class is not '{LABEL}'; "
                f"pass --label-by {LABEL} --stratify-by {LABEL} to train on it")
        return labels

    def _drop_unlabelled(self):
        kept = [slide for slide in self.slides if slide[LABEL]]
        dropped = [slide for slide in self.slides if not slide[LABEL]]
        if dropped:
            logger.warning(
                f"Dropping {len(dropped):,} slides of {len({s['case_id'] for s in dropped}):,} "
                f"patients with no label in {self.labels_path.name}")
        if not kept:
            raise ValueError(f"No slide of {self.cohort_name} has a label in {self.labels_path}")
        self.slides = kept

    def build(self) -> List[SplitPlan]:
        return [plan for plan, _ in self._build()]

    def _supported_specs(self) -> List[SplitSpec]:
        if self.has_institutions:
            return self.specs

        dropped = [spec.name for spec in self.specs if spec.split_by == INSTITUTION]
        if dropped:
            logger.warning(
                f"{self.cohort_name} records no submitting institution, so "
                f"{', '.join(dropped)} is skipped; the ladder stops at patient-wise")
        return [spec for spec in self.specs if spec.split_by != INSTITUTION]

    def _build(self, specs: Optional[List[SplitSpec]] = None) -> List[Tuple[SplitPlan, List[str]]]:
        specs = self._supported_specs() if specs is None else specs
        if not specs:
            raise ValueError(
                f"Every configured split needs a field {self.cohort_name} does not "
                f"record; configure at least one of tile-, slide- or patient-wise")

        built = []
        for spec in specs:
            splitter = CohortSplitter(self.slides, spec, self.cohort_name)
            try:
                built.append((splitter.build(), splitter.notes()))
            except ValueError as error:
                logger.warning(
                    f"Skipping '{spec.name}': {error} "
                    f"(lower --folds, or raise splits.test_fraction so "
                    f"round(1/test_fraction) fits the cohort)")

        if not built:
            raise ValueError(
                f"No split scheme is feasible for {self.cohort_name}: every "
                f"configured unit has fewer groups than buckets to fill")
        return built

    def run(self) -> List[SplitPlan]:
        logger.header(f"Cohort Splits: {self.cohort_name}")

        self.load_slides()

        specs = self._supported_specs()
        logger.step(2, 4, f"Building {len(specs)} split scheme(s)")
        built = self._build(specs)
        plans = [plan for plan, _ in built]
        for plan, notes in built:
            print_plan(plan, notes)

        logger.step(3, 4, "Writing split definitions")
        for plan in plans:
            logger.result(plan.spec.name, write_split(plan, self.out_root), width=20)

        logger.step(4, 4, "Writing count reports")
        for path in write_reports(plans, self.reports_at):
            logger.result(path.name, f'{path.stat().st_size:,} bytes', width=20)

        print_ladder(plans)
        logger.success("Splits written")
        return plans
