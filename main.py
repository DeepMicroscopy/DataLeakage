import argparse
import sys
from pathlib import Path
from dataclasses import replace

from data.analysis import DatasetAnalyzer
from utils import logger, config


def info_command(args):
    logger.header("Project Configuration")
    logger.result("Project root", config.project_root)
    logger.result("Config file", config.config_file)
    logger.result("data root", config.dataset_root)
    logger.result("Output dir", config.output_dir)
    logger.result("Splits dir", config.data_splits_dir)
    logger.result("Cache dir", config.cache_dir)

    model_name = getattr(args, 'model', None)
    if model_name:
        config.set_active_model(model_name)
        logger.subsection(f"Active model: {model_name}")
        for key, value in config.training_config.items():
            logger.result(key, value)


def dataset_analysis_command(args):
    cohort = getattr(args, 'cohort', None) or config.get('dataset.cohort')
    DatasetAnalyzer(cohort=cohort).run()


def annotation_filter_command(args):
    from data.utils.annotation_filter import run_annotation_filter

    cohort = getattr(args, 'cohort', None) or config.get('dataset.cohort')
    run_annotation_filter(
        cohort=cohort,
        source=args.source,
        out_dir=args.out_dir,
        report_only=args.report_only,
        keep_categories=args.keep_category,
    )


def subsample_command(args):
    from data.utils.cohort_subsample import run_subsample

    cohort = getattr(args, 'cohort', None) or config.get('dataset.cohort')
    run_subsample(
        cohort=cohort,
        out_cohort=args.out_cohort,
        per_class=args.per_class,
        seed=args.seed if args.seed is not None else 42,
    )


def splits_command(args):
    from data.splits import SplitBuilder, specs_from_config

    cohort = getattr(args, 'cohort', None) or config.get('dataset.cohort')
    specs = specs_from_config({
        'k_folds': args.folds,
        'seed': args.seed,
        'test_fraction': args.test_fraction,
        'stratify_by': args.stratify_by,
        'label_by': args.label_by,
    })

    if args.split_by:
        specs = [spec for spec in specs if spec.split_by == args.split_by]
        if not specs:
            raise ValueError(f"No configured split uses split_by '{args.split_by}'")

    SplitBuilder(cohort=cohort, specs=specs, out_root=args.splits_dir).run()


def cptac_audit_command(args):
    from data.analysis import CptacAuditor

    cohorts = [name for value in args.cohorts for name in value.split(',') if name]
    if not cohorts:
        cohorts = [getattr(args, 'cohort', None) or config.get('dataset.cohort')]
    CptacAuditor(cohorts=cohorts, out_dir=args.out_dir).run()


def cptac_clinical_command(args):
    from data.utils.cptac_clinical import CptacClinical

    cohorts = [name for value in args.cohorts for name in value.split(',') if name]
    if not cohorts:
        cohorts = [getattr(args, 'cohort', None) or config.get('dataset.cohort')]

    CptacClinical(cohorts=cohorts, out_dir=args.out_dir, refresh=args.refresh).run()


def cptac_prune_command(args):
    from data.utils.cptac_prune import CptacPruner

    cohorts = [name for value in args.cohorts for name in value.split(',') if name]
    if not cohorts:
        cohorts = [getattr(args, 'cohort', None) or config.get('dataset.cohort')]
    drop = [name for value in args.drop for name in value.split(',') if name]

    CptacPruner(cohorts=cohorts, drop=drop, apply=args.apply, out_dir=args.out_dir,
                exclude_cases=args.exclude_cases).run()


def probe_command(args):
    from data.utils.loader import load_cohort
    from preprocessing.readers import describe_series, format_series

    if args.series:
        directories = [Path(args.series)]
    else:
        cohort_name = getattr(args, 'cohort', None) or config.get('dataset.cohort')
        cohort = load_cohort(config.dataset_root / cohort_name)
        slides = cohort.slides
        if args.slide:
            keys = [f.lower() for f in args.slide]
            slides = [s for s in slides
                      if any(k in str(cohort.slide_record(s)).lower() for k in keys)]
        directories = [cohort.slide_path(s) for s in slides[:args.limit or 1]]

    if not directories:
        logger.warning('No slide matched')
        return

    for directory in directories:
        logger.newline()
        lines = format_series(describe_series(directory), directory.name)
        logger.print('\n'.join(lines))


def tiling_command(args):
    from preprocessing import TilingRunner

    cohort = getattr(args, 'cohort', None) or config.get('dataset.cohort')
    TilingRunner(
        cohort=cohort,
        limit=args.limit,
        slide_filters=args.slide,
        force=args.force,
        out_root=args.patches_dir,
        specimen=args.specimen,
        tissue=args.tissue,
        exclude_cases=args.exclude_cases,
    ).run()


def features_command(args):
    from preprocessing import FeatureRunner, FeatureSpec

    cohort = getattr(args, 'cohort', None) or config.get('dataset.cohort')
    defaults = FeatureSpec.from_config()
    overrides = {
        'encoder': args.encoder,
        'weights': args.weights,
        'input_size': args.input_size,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'device': args.device,
        'dtype': args.dtype,
    }
    spec = replace(defaults, **{k: v for k, v in overrides.items() if v is not None})

    FeatureRunner(
        cohort=cohort,
        spec=spec,
        limit=args.limit,
        slide_filters=args.slide,
        force=args.force,
        patches_root=args.patches_dir,
        out_root=args.features_dir,
        specimen=args.specimen,
        tissue=args.tissue,
        exclude_cases=args.exclude_cases,
    ).run()


def midog_tiling_command(args):
    from preprocessing.midog import MidogTilingRunner, TileSpec

    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    defaults = TileSpec.from_config()

    spec = TileSpec(
        patch_size=args.patch_size if args.patch_size is not None else defaults.patch_size,
        stride=(
            args.stride if args.stride is not None
            else (args.patch_size if args.patch_size is not None else defaults.stride)
        ),
        min_box_visibility=(
            args.min_box_visibility if args.min_box_visibility is not None
            else defaults.min_box_visibility
        ),
        keep_empty=defaults.keep_empty,
    )

    MidogTilingRunner(
        cohort=cohort,
        spec=spec,
        scanners=args.scanner or None,
        case_ids=args.case or None,
        limit=args.limit,
        out_root=args.patches_dir,
    ).run()


def midog_splits_command(args):
    from preprocessing.midog import MidogSplitBuilder, specs_from_config

    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    specs = specs_from_config({
        'k_folds': args.folds,
        'seed': args.seed,
        'test_fraction': args.test_fraction,
    })

    if args.split_by:
        specs = [spec for spec in specs if spec.split_by == args.split_by]
        if not specs:
            raise ValueError(f"No configured MIDOG split uses split_by '{args.split_by}'")
    if args.held_out_scanner:
        specs = [
            replace(spec, held_out_scanner=args.held_out_scanner)
            if spec.split_by == 'scanner' else spec for spec in specs
        ]

    MidogSplitBuilder(
        cohort=cohort,
        specs=specs,
        patches_root=args.patches_dir,
        out_root=args.splits_dir,
    ).run()


def scc_splits_command(args):
    from preprocessing.scc import SccSplitBuilder, specs_from_config

    cohort = getattr(args, 'cohort', None) or config.get('scc.cohort', 'CanineSCC')
    specs = specs_from_config({
        'k_folds': args.folds,
        'seed': args.seed,
        'test_fraction': args.test_fraction,
    })

    if args.split_by:
        specs = [spec for spec in specs if spec.split_by == args.split_by]
        if not specs:
            raise ValueError(f"No configured CanineSCC split uses split_by '{args.split_by}'")
    if args.held_out_scanner:
        specs = [
            replace(spec, held_out_scanner=args.held_out_scanner)
            if spec.split_by == 'scanner' else spec for spec in specs
        ]

    SccSplitBuilder(
        cohort=cohort,
        specs=specs,
        out_root=args.splits_dir,
        scanners=args.scanner or None,
    ).run()


def scc_tiling_command(args):
    from preprocessing.scc import SccTilingRunner, TileSpec

    cohort = getattr(args, 'cohort', None) or config.get('scc.cohort', 'CanineSCC')
    spec = TileSpec.from_config(
        patch_size=args.patch_size,
        stride=args.stride,
        target_mpp=args.target_mpp,
    )
    SccTilingRunner(
        cohort=cohort,
        spec=spec,
        scanners=args.scanner or None,
        samples=args.sample or None,
        limit=args.limit,
        out_root=args.tiles_dir,
    ).run()


def scc_train_command(args):
    from data.pipelines.scc import SegmentationSpec

    model_name = getattr(args, 'model', None) or 'scc_unet'
    config.set_active_model(model_name)
    logger.info(f'Using model configuration: {model_name}')

    if args.all_folds and args.resume:
        raise ValueError('--all-folds cannot be combined with --resume. '
                         'Resume one fold at a time')

    spec = SegmentationSpec.from_config(
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        tiles_root=args.tiles_dir,
    )
    tcfg = config.training_config

    from training.unet.trainer import build_plan, planner_config
    plan, _ = build_plan(
        spec, tcfg['model_name'],
        settings=planner_config(batch_size_override=args.batch_size,
                                vram_target_gb=getattr(args, 'vram_target_gb', None)),
        force=getattr(args, 'replan', False))

    if args.all_folds:
        from preprocessing.scc import load_split
        folds = range(load_split(spec.cohort, spec.split, spec.splits_root).fold_count)
    else:
        folds = [args.fold]

    for fold in folds:
        _train_scc_fold(args, tcfg, spec, plan, fold, resume_from=getattr(args, 'resume', None))


def _train_scc_fold(args, tcfg, spec, plan, fold, resume_from=None, init_weights=None):
    from training import train_scc_segmenter

    train_scc_segmenter(
        num_epochs=tcfg['epochs'],
        learning_rate=tcfg['learning_rate'],
        weight_decay=tcfg['weight_decay'],
        optimizer_type=tcfg['optimizer_type'],
        scheduler_type=tcfg['scheduler_type'],
        scheduler_factor=tcfg['scheduler_factor'],
        scheduler_patience=tcfg['scheduler_patience'],
        min_lr=tcfg['min_lr'],
        gradient_clip_max_norm=tcfg['gradient_clip_max_norm'],
        early_stopping_patience=tcfg['early_stopping_patience'],
        early_stopping_warmup=tcfg['early_stopping_warmup'],
        early_stopping_enabled=tcfg['early_stopping_enabled'],
        max_consecutive_nan_batches=tcfg['max_consecutive_nan_batches'],
        log_interval=tcfg['log_interval'],
        save_interval=tcfg['save_interval'],
        model_name=tcfg['model_name'],
        device=args.device or tcfg['device'],
        resume_from=resume_from,
        split=spec.split,
        fold=fold,
        spec=spec,
        plan=plan,
        init_weights=str(init_weights) if init_weights else None,
    )


def scc_plan_command(args):
    from data.pipelines.scc import SegmentationSpec
    from training.unet.trainer import build_plan, planner_config

    model_name = getattr(args, 'model', None) or 'scc_unet'
    config.set_active_model(model_name)

    spec = SegmentationSpec.from_config(split=args.split, tiles_root=args.tiles_dir)
    settings = planner_config(
        vram_target_gb=getattr(args, 'vram_target_gb', None),
        patch_size_override=(tuple(args.patch_size_override)
                             if getattr(args, 'patch_size_override', None) else None),
        batch_size_override=getattr(args, 'batch_size', None),
    )
    build_plan(spec, config.training_config['model_name'], settings=settings,
               force=not getattr(args, 'reuse', False),
               sample_intensities=not getattr(args, 'skip_intensities', False))


def scc_predict_command(args):
    from data.pipelines.scc import SegmentationSpec
    from training.unet import UNetPlan
    from training.unet.predict import (
        InferenceSettings,
        cross_validate,
        load_postprocessing,
        predict_test,
        save_postprocessing,
    )
    from training.unet.trainer import plan_directory

    model_name = getattr(args, 'model', None) or 'scc_unet'
    config.set_active_model(model_name)
    tcfg = config.training_config

    spec = SegmentationSpec.from_config(
        split=args.split,
        num_workers=args.num_workers,
        tiles_root=args.tiles_dir
    )
    plan = UNetPlan.load(plan_directory(tcfg['model_name'], spec.cohort))
    spec = spec.with_plan(plan)

    settings = InferenceSettings.from_config(
        device=args.device,
        tile_step_size=getattr(args, 'tile_step_size', None),
        use_mirroring=False if getattr(args, 'no_tta', False) else None,
        use_gaussian=False if getattr(args, 'no_gaussian', False) else None,
    )
    k_folds = config.get('scc.splits.k_folds', 5)

    postprocessing = None
    if config.get('scc_unet.inference.postprocessing', True) and not args.no_postprocessing:
        postprocessing = load_postprocessing(tcfg['model_name'], spec.cohort, spec.split)
        if postprocessing is None or args.recross:
            postprocessing, _ = cross_validate(
                spec, plan, tcfg['model_name'],
                k_folds=k_folds, settings=settings
            )
            save_postprocessing(postprocessing, tcfg['model_name'], spec.cohort, spec.split)

    if not args.cv_only:
        predict_test(
            spec, plan, tcfg['model_name'], k_folds=k_folds,
            postprocessing=postprocessing, settings=settings
        )


def _train_fold(args, tcfg, split, fold, cohort=None, encoder=None, resume_from=None, data=None):
    from training import train_mil_mlp

    return train_mil_mlp(
        num_epochs=tcfg['epochs'],
        learning_rate=tcfg['learning_rate'],
        weight_decay=tcfg['weight_decay'],
        optimizer_type=tcfg['optimizer_type'],
        scheduler_type=tcfg['scheduler_type'],
        min_lr=tcfg['min_lr'],
        gradient_clip_max_norm=tcfg['gradient_clip_max_norm'],
        early_stopping_patience=tcfg['early_stopping_patience'],
        early_stopping_warmup=tcfg['early_stopping_warmup'],
        early_stopping_enabled=tcfg['early_stopping_enabled'],
        max_consecutive_nan_batches=tcfg['max_consecutive_nan_batches'],
        log_interval=tcfg['log_interval'],
        save_interval=tcfg['save_interval'],
        model_name=tcfg['model_name'],
        device=tcfg['device'],
        resume_from=resume_from,
        split=split,
        fold=fold,
        cohort=cohort,
        encoder=encoder,
        pooled=not args.no_pooled,
        data=data,
    )


def train_command(args):
    model_name = getattr(args, 'model', None) or 'mil_mlp'
    config.set_active_model(model_name)
    logger.info(f"Using model configuration: {model_name}")

    if args.all_folds and args.resume:
        raise ValueError('--all-folds cannot be combined with --resume. Resume one fold at a time')

    tcfg = config.training_config
    folds = range(config.get('splits.k_folds', 5)) if args.all_folds else [args.fold]

    for fold in folds:
        _train_fold(
            args, tcfg, args.split, fold,
            cohort=getattr(args, 'cohort', None),
            encoder=getattr(args, 'encoder', None),
            resume_from=getattr(args, 'resume', None),
        )


def midog_train_command(args):
    from data.pipelines.midog import DetectionSpec

    model_name = getattr(args, 'model', None) or 'midog_retinanet'
    config.set_active_model(model_name)
    logger.info(f'Using model configuration: {model_name}')

    if args.all_folds and args.resume:
        raise ValueError('--all-folds cannot be combined with --resume. Resume one fold at a time')

    spec = DetectionSpec.from_config(
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        negative_ratio=args.negative_ratio,
    )
    tcfg = config.training_config
    folds = range(config.get('midog.splits.k_folds', 5)) if args.all_folds else [args.fold]

    for fold in folds:
        _train_midog_fold(args, tcfg, spec, fold, resume_from=getattr(args, 'resume', None))


def _train_midog_fold(args, tcfg, spec, fold, resume_from=None, init_weights=None):
    from training import train_midog_detector

    train_midog_detector(
        num_epochs=tcfg['epochs'],
        learning_rate=tcfg['learning_rate'],
        weight_decay=tcfg['weight_decay'],
        optimizer_type=tcfg['optimizer_type'],
        scheduler_type=tcfg['scheduler_type'],
        scheduler_factor=tcfg['scheduler_factor'],
        scheduler_patience=tcfg['scheduler_patience'],
        min_lr=tcfg['min_lr'],
        gradient_clip_max_norm=tcfg['gradient_clip_max_norm'],
        early_stopping_patience=tcfg['early_stopping_patience'],
        early_stopping_warmup=tcfg['early_stopping_warmup'],
        early_stopping_enabled=tcfg['early_stopping_enabled'],
        max_consecutive_nan_batches=tcfg['max_consecutive_nan_batches'],
        log_interval=tcfg['log_interval'],
        save_interval=tcfg['save_interval'],
        model_name=tcfg['model_name'],
        device=args.device or tcfg['device'],
        resume_from=resume_from,
        fold=fold,
        spec=spec,
        init_weights=str(init_weights) if init_weights else None,
    )


def results_command(args):
    from data.pipelines import MILSpec
    from training import report

    model_name = getattr(args, 'model', None) or 'mil_mlp'
    config.set_active_model(model_name)
    spec = MILSpec.from_config(cohort=getattr(args, 'cohort', None), encoder=getattr(args, 'encoder', None))
    report(model_name=config.training_config['model_name'],
           root=Path(args.checkpoints) if args.checkpoints else None,
           cohort=spec.cohort, encoder=spec.encoder)


def test_eval_command(args):
    from data.pipelines import MILSpec
    from data.splits import LADDER
    from training.mil_mlp.evaluation import (
        BEST_CKPT, evaluate_mil_mlp, print_slide_losses, print_test_report, write_slide_losses, write_test_report,
    )
    from training.mil_mlp.trainer import run_directory

    model_name = getattr(args, 'model', None) or 'mil_mlp'
    config.set_active_model(model_name)
    run_name = config.training_config['model_name']
    spec = MILSpec.from_config(cohort=args.cohort, encoder=args.encoder, split=args.split)
    splits = [f'{scheme.unit}-wise' for scheme in LADDER] if args.all_splits else [spec.split]

    for split in splits:
        checkpoint = run_directory(run_name, spec.cohort, spec.encoder, split, 0) / BEST_CKPT
        if not checkpoint.is_file():
            logger.warning(f'Skipping {split}: no {checkpoint}')
            continue
        rows, slides = evaluate_mil_mlp(spec.cohort, spec.encoder, split, pooled=not args.no_pooled)
        print_test_report(rows, split)
        print_slide_losses(slides)
        logger.result('Saved', write_test_report(rows, spec.cohort, spec.encoder, split, run_name))
        logger.result('Slides', write_slide_losses(slides, spec.cohort, spec.encoder, split, run_name))


def midog_test_command(args):
    from preprocessing.midog import specs_from_config
    from training.retinanet.evaluation import (
        BEST_CKPT, evaluate_midog, print_midog_test_report, write_midog_test_ladder, write_midog_test_report,
    )
    from training.retinanet.trainer import MODEL_BLOCK, run_directory

    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = config.get('midog.cohort', 'MIDOG2021')
    default = args.split or config.get('midog.detector.split', 'case-wise')
    splits = [spec.name for spec in specs_from_config()] if args.all_splits else [default]

    for split in splits:
        checkpoint = run_directory(config.training_config['model_name'], cohort, split, 0) / BEST_CKPT
        if not checkpoint.is_file():
            logger.warning(f'Skipping {split}: no {checkpoint}')
            continue
        rows = evaluate_midog(split, num_workers=args.num_workers)
        print_midog_test_report(rows, split)
        logger.result('Saved', write_midog_test_report(rows, split))

    logger.result('Ladder', write_midog_test_ladder())


def midog_results_command(args):
    from training import detection_report

    model_name = getattr(args, 'model', None) or 'midog_retinanet'
    config.set_active_model(model_name)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')

    detection_report(
        model_name=config.training_config['model_name'],
        root=Path(args.checkpoints) if args.checkpoints else None,
        cohort=cohort,
        splits_root=Path(args.splits_dir) if args.splits_dir else None,
    )


def scc_results_command(args):
    from training import segmentation_report

    model_name = getattr(args, 'model', None) or 'scc_unet'
    config.set_active_model(model_name)
    cohort = getattr(args, 'cohort', None) or config.get('scc.cohort', 'CanineSCC')

    segmentation_report(
        model_name=config.training_config['model_name'],
        root=Path(args.checkpoints) if args.checkpoints else None,
        cohort=cohort,
        splits_root=Path(args.splits_dir) if args.splits_dir else None,
        class_logs=Path(args.class_logs) if args.class_logs else None,
    )


def compare_command(args):
    from data.pipelines import MILSpec
    from training import compare

    model_name = getattr(args, 'model', None) or 'mil_mlp'
    config.set_active_model(model_name)
    spec = MILSpec.from_config(cohort=getattr(args, 'cohort', None))
    encoders = [name for value in args.encoders for name in value.split(',') if name]

    compare(
        model_name=config.training_config['model_name'],
        root=Path(args.checkpoints) if args.checkpoints else None,
        cohort=spec.cohort,
        encoders=encoders or None,
        metrics=args.metric or None,
        digits=args.digits,
        test=args.test
    )


AUG_STUDY = 'aug_leakage'
SYNTHETIC_STUDY = 'synthetic_leakage'


def _enter_aug_study(args, study=AUG_STUDY):
    from data.pipelines import MILSpec
    from utils.study import enter_study

    if not args.base_split:
        raise ValueError(
            '--base-split is required: the clean split the augmented copies are drawn from, e.g. institution-wise')
    enter_study(study)
    return MILSpec.from_config(cohort=getattr(args, 'cohort', None), encoder=getattr(args, 'encoder', None))


def _aug_names(args, default):
    return [name for value in args.aug for name in value.split(',') if name] or list(default)


def _aug_levels(args):
    from data.splits import AUG_LEVELS
    return args.level or list(AUG_LEVELS)


def _aug_splits(args, conditions, base=None):
    from data.splits import aug_grid, aug_split_name

    return [aug_split_name(base or args.base_split, aug, level)
            for aug, level in aug_grid(_aug_names(args, conditions), _aug_levels(args))]


def _aug_seed(args):
    from preprocessing.features.augment import DEFAULT_SEED
    return DEFAULT_SEED if args.aug_seed is None else args.aug_seed


def aug_splits_command(args):
    from data.splits import AugSplitBuilder
    from preprocessing.features.augment import CONDITIONS

    spec = _enter_aug_study(args)
    AugSplitBuilder(spec.cohort, args.base_split, _aug_names(args, CONDITIONS), _aug_levels(args),
                    _aug_seed(args)).run()


def aug_features_command(args):
    from data.pipelines import augmented_dir
    from data.splits import base_test_ids
    from preprocessing import FeatureRunner, FeatureSpec
    from preprocessing.features.augment import ENCODED
    from utils.study import isolated

    spec = _enter_aug_study(args)
    overrides = {
        'encoder': args.encoder,
        'weights': args.weights,
        'input_size': args.input_size,
        'batch_size': args.batch_size,
        'num_workers': args.num_workers,
        'device': args.device,
        'dtype': args.dtype,
    }
    features = replace(FeatureSpec.from_config(), **{k: v for k, v in overrides.items() if v is not None})
    file_ids = base_test_ids(args.split_cohort or spec.cohort, args.base_split)

    for aug in _aug_names(args, ENCODED):
        if aug not in ENCODED:
            logger.warning(f'{aug}: nothing to encode, its copies read the clean features')
            continue
        FeatureRunner(
            cohort=spec.cohort,
            spec=features,
            limit=args.limit,
            slide_filters=args.slide,
            force=args.force,
            patches_root=args.patches_dir,
            out_root=isolated(augmented_dir(spec.cohort, features.encoder, aug, config.study_cache_dir)),
            specimen=args.specimen,
            tissue=args.tissue,
            exclude_cases=args.exclude_cases,
            augment=aug,
            augment_seed=_aug_seed(args),
            file_ids=file_ids,
        ).run()


def _study_train(args, study, conditions):
    from data.splits import load_split
    from training.mil_mlp.trainer import run_directory
    from utils.study import isolated

    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    tcfg = config.training_config

    if args.resume:
        if args.all_folds:
            raise ValueError('--all-folds cannot be combined with --resume. Resume one fold at a time')
        _train_fold(args, tcfg, None, args.fold, resume_from=str(isolated(Path(args.resume))))
        return

    for split in _aug_splits(args, conditions):
        plan = load_split(spec.cohort, split)
        for fold in (range(plan.spec.k_folds) if args.all_folds else [args.fold]):
            run = isolated(run_directory(tcfg['model_name'], spec.cohort, spec.encoder, split, fold))
            if run.exists():
                logger.warning(f'Skipping {split} fold {fold}: {run} exists (continue it with --resume {run})')
                continue
            _train_fold(args, tcfg, split, fold, cohort=spec.cohort, encoder=spec.encoder)


def _study_eval(args, study, conditions):
    from training.mil_mlp.evaluation import (
        BEST_CKPT, evaluate_mil_mlp, print_slide_losses, print_test_report, write_slide_losses, write_test_report,
    )
    from training.mil_mlp.trainer import run_directory
    from training.results import reports_dir
    from utils.study import isolated

    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']

    for split in _aug_splits(args, conditions):
        checkpoint = run_directory(run_name, spec.cohort, spec.encoder, split, 0) / BEST_CKPT
        report = isolated(reports_dir(cohort=spec.cohort, encoder=spec.encoder) / f'{run_name}_test_{split}.csv')
        if not checkpoint.is_file():
            logger.warning(f'Skipping {split}: no {checkpoint}')
            continue
        if report.exists():
            logger.warning(f'Skipping {split}: {report} exists, delete it by hand to re-evaluate')
            continue
        rows, slides = evaluate_mil_mlp(spec.cohort, spec.encoder, split, pooled=not args.no_pooled)
        print_test_report(rows, split)
        print_slide_losses(slides)
        logger.result('Saved', write_test_report(rows, spec.cohort, spec.encoder, split, run_name))
        logger.result('Slides', write_slide_losses(slides, spec.cohort, spec.encoder, split, run_name))


def _study_results(args, study, conditions):
    from training.mil_mlp.augmented import aug_rows, print_aug_summary, write_aug_summary

    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']

    rows = aug_rows(spec.cohort, spec.encoder, args.base_split, run_name,
                    _aug_names(args, conditions), _aug_levels(args))
    if not rows:
        logger.warning(
            f'No augmented-copy test reports for {spec.cohort} / {spec.encoder} / {args.base_split}; run aug-eval first')
        return
    print_aug_summary(rows, args.base_split)
    logger.result('Saved', write_aug_summary(rows, spec.cohort, spec.encoder, args.base_split, run_name))


def _study_compare(args, study, conditions):
    from training.comparison import configured_encoders
    from training.mil_mlp.augmented import aug_table, write_aug_table

    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']
    encoders = ([name for value in args.encoders for name in value.split(',') if name]
                or configured_encoders(spec.cohort) or ['resnet50_trunc', 'uni', 'kimianet'])

    levels = sorted({0, *_aug_levels(args)})
    for aug in _aug_names(args, conditions):
        table = aug_table(spec.cohort, encoders, args.base_split, run_name, [aug], levels, args.metric or None,
                          args.digits)
        for path in write_aug_table(table, spec.cohort, args.base_split, run_name, aug):
            logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _study_plot(args, study, conditions):
    from training.comparison import configured_encoders
    from training.mil_mlp.augmented import write_aug_trends

    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']
    encoders = (
            [name for value in args.encoders for name in value.split(',') if name]
            or configured_encoders(spec.cohort) or ['resnet50_trunc', 'uni', 'kimianet']
    )

    augs = _aug_names(args, conditions)
    plots = [([aug], None) for aug in augs] + [(augs, 'all')] * (len(augs) > 1)
    for group, name in plots:
        path = write_aug_trends(
            spec.cohort, encoders,
            args.base_split,
            run_name, group,
            _aug_levels(args),
            args.metric or None, name
        )
        if path:
            logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _aug_conditions():
    from preprocessing.features.augment import CONDITIONS
    return CONDITIONS


def _synthetic_conditions():
    from preprocessing.features.synthetic import SYNTHETIC
    return SYNTHETIC


def aug_train_command(args):
    _study_train(args, AUG_STUDY, _aug_conditions())


def aug_eval_command(args):
    _study_eval(args, AUG_STUDY, _aug_conditions())


def aug_results_command(args):
    _study_results(args, AUG_STUDY, _aug_conditions())


def aug_compare_command(args):
    _study_compare(args, AUG_STUDY, _aug_conditions())


def aug_plot_command(args):
    _study_plot(args, AUG_STUDY, _aug_conditions())


def _study_cross(args, study, conditions):
    from data.splits import aug_grid, aug_split_name
    from preprocessing.features.augment import NONE
    from training.mil_mlp.augmented import write_aug_summary
    from training.mil_mlp.cross_cohort import (
        COHORT, STUDY_SUFFIXES, cross_dir, cross_evaluate, cross_rows, print_cross_summary, source_checkpoints,
        target_loaders,
    )
    from training.mil_mlp.evaluation import print_slide_losses, print_test_report, write_slide_losses, write_test_report
    from utils.study import isolated

    if not args.target_cohort or not args.target_split:
        raise ValueError('--target-cohort and --target-split are required: the cohort the models are run on and its '
                         'base split, e.g. --target-cohort CPTAC/NSCLC --target-split patient-wise')
    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']
    augs, levels = _aug_names(args, conditions), sorted({0, *_aug_levels(args)})
    directory = isolated(cross_dir(spec.cohort, args.target_cohort, spec.encoder))
    target_split = aug_split_name(args.target_split, NONE, 0)

    target = None
    for aug, level in aug_grid(augs, levels):
        split = aug_split_name(args.base_split, aug, level)
        reports = {
            scope: directory / f'{run_name}_test_{split}{suffix}.csv'
            for scope, suffix in STUDY_SUFFIXES.items()
        }
        pending = [scope for scope, report in reports.items() if not report.exists()]
        if not pending:
            logger.warning(f'Skipping {split}: its reports exist under {directory}, delete them by hand to re-evaluate')
            continue
        checkpoints = source_checkpoints(run_name, spec.cohort, spec.encoder, split)
        if checkpoints is None:
            continue
        if target is None:
            target = target_loaders(args.target_cohort, spec.encoder, target_split, pooled=not args.no_pooled)
        index, loaders = target
        for scope in pending:
            rows, slides = cross_evaluate(index, loaders[scope], checkpoints)
            name = f'{split}{STUDY_SUFFIXES[scope]}'
            print_test_report(rows, f'{split} on {args.target_cohort} {scope}')
            if scope == COHORT:
                print_slide_losses(slides)
            logger.result('Saved', write_test_report(rows, spec.cohort, spec.encoder, name, run_name, directory))
            logger.result('Slides', write_slide_losses(slides, spec.cohort, spec.encoder, name, run_name, directory))

    rows = cross_rows(spec.cohort, args.target_cohort, spec.encoder, args.base_split, run_name, augs, levels)
    if not rows:
        logger.warning(f'No cross-cohort reports for {spec.cohort} / {spec.encoder} / {args.base_split}')
        return
    print_cross_summary(rows, spec.cohort, args.target_cohort, args.base_split)
    logger.result('Summary', write_aug_summary(rows, spec.cohort, spec.encoder, args.base_split, run_name, directory))


def _cross_curves(args, study, conditions):
    from training.comparison import configured_encoders
    from training.mil_mlp.cross_cohort import cross_curves

    if not args.target_cohort:
        raise ValueError(
            '--target-cohort is required: the cohort the --cohort models were run on, e.g. CPTAC/NSCLC'
        )
    spec = _enter_aug_study(args, study)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']
    encoders = ([name for value in args.encoders for name in value.split(',') if name]
                or configured_encoders(spec.cohort) or ['resnet50_trunc', 'uni', 'kimianet'])
    augs, levels = _aug_names(args, conditions), sorted({0, *_aug_levels(args)})
    curves = cross_curves(spec.cohort, args.target_cohort, encoders, args.base_split, run_name, augs, levels)
    return spec, run_name, curves, augs, levels


def _study_cross_compare(args, study, conditions):
    from training.mil_mlp.augmented import SUMMARY_METRICS
    from training.mil_mlp.cross_cohort import cross_table, write_cross_table

    spec, run_name, curves, augs, _ = _cross_curves(args, study, conditions)
    for metric in args.metric or SUMMARY_METRICS:
        table = cross_table(curves, augs, metric, args.digits)
        for path in write_cross_table(table, spec.cohort, args.target_cohort, args.base_split, run_name, metric):
            logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _study_cross_plot(args, study, conditions):
    from training.mil_mlp.augmented import SUMMARY_METRICS
    from training.mil_mlp.cross_cohort import write_cross_trends

    spec, run_name, curves, augs, levels = _cross_curves(args, study, conditions)
    for path in write_cross_trends(curves, spec.cohort, args.target_cohort, args.base_split, run_name, augs, levels,
                                   args.metric or list(SUMMARY_METRICS)):
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def aug_cross_command(args):
    _study_cross(args, AUG_STUDY, _aug_conditions())


def aug_cross_compare_command(args):
    _study_cross_compare(args, AUG_STUDY, _aug_conditions())


def aug_cross_plot_command(args):
    _study_cross_plot(args, AUG_STUDY, _aug_conditions())


def aug_ci_command(args):
    from data.splits import aug_grid, aug_split_name
    from training.comparison import configured_encoders
    from training.mil_mlp.bootstrap import bootstrap, ci_dir, print_ci, split_files, write_ci
    from utils.study import isolated

    spec = _enter_aug_study(args)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    run_name = config.training_config['model_name']
    splits = [aug_split_name(args.base_split, aug, level)
              for aug, level in aug_grid(_aug_names(args, _aug_conditions()), sorted({0, *_aug_levels(args)}))]
    clean = splits[0]
    encoders = ([name for value in args.encoders for name in value.split(',') if name]
                or ([args.encoder] if args.encoder else configured_encoders(spec.cohort))
                or ['resnet50_trunc', 'uni', 'kimianet'])
    seed = args.seed if args.seed is not None else 42

    for encoder in encoders:
        for target in [None] + ([args.target_cohort] if args.target_cohort else []):
            isolated(ci_dir(spec.cohort, encoder, target))
            files = split_files(spec.cohort, encoder, run_name, splits, target, keep_order=True,
                                steps=('aug-eval', 'aug-cross'))
            if clean not in files:
                logger.warning(f'Skipping {encoder}: no clean run {clean} to compare the copies with')
                continue
            rows, deltas = bootstrap(files, paired=True, resamples=args.resamples, seed=seed, baseline=clean)
            where = f'{spec.cohort} models on {target}' if target else f'{spec.cohort} own test set'
            print_ci(rows, deltas, f'{where} | {encoder} | {args.base_split} copies')
            for path in write_ci(rows, deltas, spec.cohort, encoder, run_name, target,
                                 stem=f'{run_name}_aug_{args.base_split}'):
                logger.result('Saved', path)


CROSS_TARGET_SPLIT = 'patient-wise'


def _cross_ladder(args):
    from data.pipelines import MILSpec
    from data.splits import list_splits

    if not args.target_cohort:
        raise ValueError('--target-cohort is required: the cohort the --cohort models are run on, e.g. CPTAC/NSCLC')
    spec = MILSpec.from_config(cohort=getattr(args, 'cohort', None), encoder=getattr(args, 'encoder', None))
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    splits = [args.split] if args.split else list_splits(spec.cohort)
    return spec, config.training_config['model_name'], splits, args.target_split or CROSS_TARGET_SPLIT


def cross_eval_command(args):
    from training.mil_mlp.cross_cohort import (
        COHORT, SCOPES, cross_dir, cross_evaluate, scope_split, source_checkpoints, target_loaders,
    )
    from training.mil_mlp.cross_ladder import ladder_order, ladder_rows, print_ladder_summary, write_ladder_summary
    from training.mil_mlp.evaluation import print_slide_losses, print_test_report, write_slide_losses, write_test_report

    spec, run_name, splits, target_split = _cross_ladder(args)
    directory = cross_dir(spec.cohort, args.target_cohort, spec.encoder)

    target = None
    for split in ladder_order(splits):
        reports = {scope: directory / f'{run_name}_test_{scope_split(split, scope)}.csv' for scope in SCOPES}
        pending = [scope for scope, report in reports.items() if not report.exists()]
        if not pending:
            logger.warning(f'Skipping {split}: its reports exist under {directory}, delete them by hand to re-evaluate')
            continue
        checkpoints = source_checkpoints(run_name, spec.cohort, spec.encoder, split)
        if checkpoints is None:
            continue
        if target is None:
            target = target_loaders(args.target_cohort, spec.encoder, target_split, pooled=not args.no_pooled)
        index, loaders = target
        for scope in pending:
            rows, slides = cross_evaluate(index, loaders[scope], checkpoints)
            name = scope_split(split, scope)
            print_test_report(rows, f'{split} on {args.target_cohort} {scope}')
            if scope == COHORT:
                print_slide_losses(slides)
            logger.result('Saved', write_test_report(rows, spec.cohort, spec.encoder, name, run_name, directory))
            logger.result('Slides', write_slide_losses(slides, spec.cohort, spec.encoder, name, run_name, directory))

    rows = ladder_rows(spec.cohort, args.target_cohort, spec.encoder, run_name, target_split, splits)
    if not rows:
        logger.warning(f'No cross-cohort reports for {spec.cohort} / {spec.encoder} on {args.target_cohort}')
        return
    print_ladder_summary(rows, spec.cohort, args.target_cohort)
    logger.result('Summary', write_ladder_summary(rows, spec.cohort, args.target_cohort, spec.encoder, run_name))


def cross_results_command(args):
    from training.comparison import configured_encoders
    from training.mil_mlp.augmented import SUMMARY_METRICS
    from training.mil_mlp.cross_ladder import ladder_curves, ladder_table, write_ladder_plot, write_ladder_table

    spec, run_name, splits, target_split = _cross_ladder(args)
    encoders = ([name for value in args.encoders for name in value.split(',') if name]
                or configured_encoders(spec.cohort) or ['resnet50_trunc', 'uni', 'kimianet'])
    curves = ladder_curves(spec.cohort, args.target_cohort, encoders, run_name, target_split, splits)
    metrics = args.metric or list(SUMMARY_METRICS)

    paths = [path for metric in metrics
             for path in write_ladder_table(ladder_table(curves, args.target_cohort, metric, args.digits),
                                            spec.cohort, args.target_cohort, run_name, metric)]
    paths.append(write_ladder_plot(curves, spec.cohort, args.target_cohort, run_name, metrics))
    for path in filter(None, paths):
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def mil_ci_command(args):
    from data.pipelines import MILSpec
    from data.splits import list_splits
    from training.comparison import configured_encoders
    from training.mil_mlp.bootstrap import bootstrap, print_ci, split_files, write_ci

    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    spec = MILSpec.from_config(cohort=args.cohort, encoder=args.encoder)
    run_name = config.training_config['model_name']
    splits = [args.split] if args.split else list_splits(spec.cohort)
    encoders = ([name for value in args.encoders for name in value.split(',') if name]
                or ([args.encoder] if args.encoder else configured_encoders(spec.cohort))
                or ['resnet50_trunc', 'uni', 'kimianet'])
    seed = args.seed if args.seed is not None else 42

    for encoder in encoders:
        for target in [None] + ([args.target_cohort] if args.target_cohort else []):
            files = split_files(spec.cohort, encoder, run_name, splits, target)
            if not files:
                continue
            rows, deltas = bootstrap(files, paired=target is not None, resamples=args.resamples, seed=seed)
            where = f'{spec.cohort} models on {target}' if target else f'{spec.cohort} own test sets'
            print_ci(rows, deltas, f'{where} | {encoder}')
            for path in write_ci(rows, deltas, spec.cohort, encoder, run_name, target):
                logger.result('Saved', path)


def synthetic_splits_command(args):
    from data.splits import AugSplitBuilder, synthetic_plan

    spec = _enter_aug_study(args, SYNTHETIC_STUDY)
    AugSplitBuilder(spec.cohort, args.base_split, _aug_names(args, _synthetic_conditions()), _aug_levels(args),
                    _aug_seed(args), planner=synthetic_plan).run()


def synthetic_features_command(args):
    from data.pipelines.synthetic import SyntheticFeatureBuilder

    spec = _enter_aug_study(args, SYNTHETIC_STUDY)
    SyntheticFeatureBuilder(spec.cohort, args.base_split, spec.encoder,
                            _aug_names(args, _synthetic_conditions()), _aug_seed(args)).run()


def synthetic_train_command(args):
    _study_train(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_eval_command(args):
    _study_eval(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_results_command(args):
    _study_results(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_compare_command(args):
    _study_compare(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_plot_command(args):
    _study_plot(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_cross_command(args):
    _study_cross(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_cross_compare_command(args):
    _study_cross_compare(args, SYNTHETIC_STUDY, _synthetic_conditions())


def synthetic_cross_plot_command(args):
    _study_cross_plot(args, SYNTHETIC_STUDY, _synthetic_conditions())


HP_STUDY = 'hp_leakage'


def _enter_hp_study(args):
    from data.pipelines import MILSpec
    from utils.study import enter_study

    if args.no_pooled:
        raise ValueError('hp-* trains on the pooled vectors only')
    enter_study(HP_STUDY)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    return MILSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        encoder=getattr(args, 'encoder', None),
        split=args.split
    )


def hp_prepare_command(args):
    from training.mil_mlp.hp_search import prepare_cohort

    spec = _enter_hp_study(args)
    prepare_cohort(spec.cohort, spec.encoder, spec.split, args.folds)
    if args.target_cohort:
        prepare_cohort(args.target_cohort, spec.encoder, args.target_split or CROSS_TARGET_SPLIT)


def hp_configs_command(args):
    from training.mil_mlp.hp_search import HP_NAMES, RANDOM, sample_configs, sweep_configs, write_configs

    _enter_hp_study(args)
    if args.plan == RANDOM:
        n_configs = args.n_configs or 100
        configs = sample_configs(n_configs, args.config_seed)
        meta = {'n_configs': n_configs, 'config_seed': args.config_seed}
    else:
        names = [name for value in args.hp for name in value.split(',') if name] or list(HP_NAMES)
        unknown = sorted(set(names) - set(HP_NAMES))
        if unknown:
            raise ValueError(f'Unknown hyperparameter(s) {unknown}; choose from {list(HP_NAMES)}')
        configs = sweep_configs(names)
        meta = {'hparams': names}
    logger.result('Configurations', f'{len(configs)} -> {write_configs(args.plan, configs, meta)}')


def hp_train_command(args):
    from data.splits import load_split
    from training.mil_mlp.evaluation import BEST_CKPT
    from training.mil_mlp.hp_search import (
        hp_overrides, hp_run_name, hp_runs, load_configs, predictions_path, write_external, write_predictions,
    )
    from training.results import HISTORY_JSON, LATEST_CKPT
    from training.utils import seed_everything

    spec = _enter_hp_study(args)
    configs = load_configs(args.plan)
    run_name = config.training_config['model_name']
    folds = load_split(spec.cohort, spec.split).spec.k_folds
    target_split = args.target_split or CROSS_TARGET_SPLIT

    for config_id in args.hp_config or [entry['id'] for entry in configs]:
        for seed in args.hp_seed or [0]:
            name = hp_run_name(run_name, args.plan, config_id, seed)
            runs = hp_runs(name, spec, folds)
            logger.header(
                f'{args.plan} config {config_id} | seed {seed} | {spec.cohort} / {spec.encoder} / {spec.split}'
            )

            with config.overridden(hp_overrides(configs[config_id], seed)):
                tcfg = {**config.training_config, 'model_name': name}
                for fold, run in enumerate(runs):
                    if (run / HISTORY_JSON).is_file():
                        logger.warning(f'Skipping fold {fold}: {run} is complete')
                        continue
                    seed_everything(seed)
                    resume = run / LATEST_CKPT
                    _train_fold(
                        args, tcfg, spec.split, fold,
                        cohort=spec.cohort,
                        encoder=spec.encoder,
                        resume_from=str(resume) if resume.is_file() else None
                    )

                checkpoints = [run / BEST_CKPT for run in runs]
                internal = predictions_path(spec, args.plan, config_id, seed)
                if not internal.exists():
                    logger.result('Predictions', write_predictions(spec, checkpoints, internal))
                    for run in runs:
                        for stale in ('latest.ckpt', 'final.ckpt'):
                            (run / stale).unlink(missing_ok=True)
                if args.target_cohort:
                    external = predictions_path(spec, args.plan, config_id, seed, args.target_cohort)
                    if not external.exists():
                        logger.result(
                            'External',
                            write_external(spec.encoder, checkpoints, args.target_cohort, target_split, external)
                        )


def hp_analyze_command(args):
    from training.mil_mlp.hp_analysis import SCORE_METRICS, analyze
    from training.mil_mlp.hp_search import load_configs

    spec = _enter_hp_study(args)
    metrics = args.metric or list(SCORE_METRICS)
    unsupported = sorted(set(metrics) - set(SCORE_METRICS))
    if unsupported:
        raise ValueError(f'hp-analyze scores {list(SCORE_METRICS)} only, not {unsupported}')
    paths = analyze(
        spec, args.plan, load_configs(args.plan), config.training_config['model_name'],
        target=args.target_cohort, resamples=args.resamples, metrics=metrics
    )
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


VAL_ABSORB_STUDY = 'val_absorb'


def _enter_va_study(args):
    from data.pipelines import MILSpec
    from utils.study import enter_study

    if args.no_pooled:
        raise ValueError('va-* trains on the pooled vectors only')
    enter_study(VAL_ABSORB_STUDY)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    return MILSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        encoder=getattr(args, 'encoder', None),
        split=args.split
    )


def va_prepare_command(args):
    from training.mil_mlp.hp_search import prepare_cohort
    from training.mil_mlp.val_absorb import FOLDS

    spec = _enter_va_study(args)
    prepare_cohort(spec.cohort, spec.encoder, spec.split, args.folds or FOLDS)
    if args.target_cohort:
        prepare_cohort(args.target_cohort, spec.encoder, args.target_split or CROSS_TARGET_SPLIT)


def va_configs_command(args):
    from training.mil_mlp.val_absorb import TOP, pool_configs, write_pool

    spec = _enter_va_study(args)
    run_name = config.training_config['model_name']
    top = args.top if args.top is not None else TOP
    pool = pool_configs(spec, args.plan, run_name, top)
    meta = {'cohort': spec.cohort, 'encoder': spec.encoder, 'split': spec.split, 'plan': args.plan, 'top': top}
    path = write_pool(spec, pool, meta)
    for entry in pool:
        source = entry['origin'] if entry['hp_config'] is None else f"{entry['origin']} #{entry['hp_config']}"
        score = f" (hp val AUROC {entry['hp_val_auroc']:.4f})" if entry['hp_val_auroc'] is not None else ''
        logger.result(f"c{entry['id']:03d}", f'{source}{score}')
    logger.result('Pool', f'{len(pool)} configs -> {path}')


def va_train_command(args):
    from data.splits import load_split
    from training.mil_mlp.hp_search import write_external, write_predictions
    from training.mil_mlp.val_absorb import (
        CLEAN, CONDITIONS, REFIT, checkpoint_name, load_pool, overrides, predictions_path, refit_epochs,
        va_run_name, va_runs,
    )
    from training.results import HISTORY_JSON, LATEST_CKPT
    from training.utils import seed_everything

    spec = _enter_va_study(args)
    pool = load_pool(spec)
    run_name = config.training_config['model_name']
    folds = load_split(spec.cohort, spec.split).spec.k_folds
    target_split = args.target_split or CROSS_TARGET_SPLIT
    wanted = set(args.condition or CONDITIONS)

    for config_id in args.va_config or [entry['id'] for entry in pool]:
        for seed in args.va_seed or [0]:
            for condition in CONDITIONS:
                if condition not in wanted:
                    continue
                epochs = None
                if condition == REFIT:
                    epochs = refit_epochs(va_runs(va_run_name(run_name, CLEAN, config_id, seed), spec, folds))
                name = va_run_name(run_name, condition, config_id, seed)
                runs = va_runs(name, spec, folds)
                logger.header(
                    f'{condition} | config {config_id} | seed {seed} | {spec.cohort} / {spec.encoder} / {spec.split}'
                    + (f' | {epochs} epochs' if epochs else '')
                )

                with config.overridden(overrides(pool[config_id], seed, condition, epochs)):
                    tcfg = {**config.training_config, 'model_name': name}
                    for fold, run in enumerate(runs):
                        if (run / HISTORY_JSON).is_file():
                            logger.warning(f'Skipping fold {fold}: {run} is complete')
                            continue
                        seed_everything(seed)
                        resume = run / LATEST_CKPT
                        _train_fold(
                            args, tcfg, spec.split, fold,
                            cohort=spec.cohort,
                            encoder=spec.encoder,
                            resume_from=str(resume) if resume.is_file() else None
                        )

                    checkpoints = [run / checkpoint_name(condition) for run in runs]
                    internal = predictions_path(spec, condition, config_id, seed)
                    if not internal.exists():
                        logger.result('Predictions', write_predictions(spec, checkpoints, internal))
                        for run in runs:
                            (run / LATEST_CKPT).unlink(missing_ok=True)
                    if args.target_cohort:
                        external = predictions_path(spec, condition, config_id, seed, args.target_cohort)
                        if not external.exists():
                            logger.result(
                                'External',
                                write_external(spec.encoder, checkpoints, args.target_cohort, target_split, external)
                            )


def va_analyze_command(args):
    from training.mil_mlp.hp_analysis import SCORE_METRICS
    from training.mil_mlp.val_absorb import analyze, load_pool

    spec = _enter_va_study(args)
    metrics = args.metric or list(SCORE_METRICS)
    unsupported = sorted(set(metrics) - set(SCORE_METRICS))
    if unsupported:
        raise ValueError(f'va-analyze scores {list(SCORE_METRICS)} only, not {unsupported}')
    paths = analyze(
        spec, load_pool(spec), config.training_config['model_name'],
        target=args.target_cohort, resamples=args.resamples, metrics=metrics
    )
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


FINETUNE_STUDY = 'finetune_leakage'


def _enter_ft_study(args):
    from data.pipelines import MILSpec
    from utils.study import enter_study

    if args.no_pooled:
        raise ValueError('ft-* trains on the pooled vectors only')
    enter_study(FINETUNE_STUDY)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    return MILSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        encoder=getattr(args, 'encoder', None),
        split=args.split
    )


def ft_prepare_command(args):
    from training.mil_mlp.finetune import (
        DRAWS, EPOCHS, FOLDS, K_GRID, LR_SCALE, build_plan, group_draws, groups, write_plan,
    )
    from training.mil_mlp.hp_search import prepare_cohort

    spec = _enter_ft_study(args)
    if not args.target_cohort:
        raise ValueError(
            'ft-prepare needs --target-cohort (external cohort)')
    target_split = args.target_split or CROSS_TARGET_SPLIT
    folds = args.folds or FOLDS
    prepare_cohort(spec.cohort, spec.encoder, spec.split, folds)
    prepare_cohort(args.target_cohort, spec.encoder, target_split, folds)

    plan = build_plan(
        spec, args.target_cohort, target_split,
        k_grid=args.ft_k or K_GRID,
        draws=args.ft_draws or DRAWS,
        lr_scale=args.ft_lr_scale or LR_SCALE,
        epochs=args.ft_epochs or EPOCHS,
        seed=args.config_seed,
    )
    path = write_plan(spec, plan)
    logger.result('Slides from train', f"patients of the training part of each of the {plan['folds']} folds")
    logger.result('Slides from external', f"patients of {args.target_cohort}, left out of its evaluation")
    logger.result('External cohort', f"{plan['external_slides']:,} slides")
    for origin, k in groups(plan):
        logger.result(f'{origin} k={k} per class', f'{len(group_draws(plan, origin, k))} draws')
    logger.result('Plan', path)


def ft_train_command(args):
    from functools import partial

    from data.splits import load_split
    from training.mil_mlp.evaluation import BEST_CKPT
    from training.mil_mlp.finetune import (
        BASE, Scorer, base_run_name, fold_data, group_draws, groups, load_plan, open_session, predictions_path,
        set_name, set_run_name, write_base, write_group,
    )
    from training.mil_mlp.hp_search import default_hparams, hp_overrides, hp_runs
    from training.results import HISTORY_JSON, LATEST_CKPT
    from training.utils import seed_everything

    spec = _enter_ft_study(args)
    plan = load_plan(spec)
    run_name = config.training_config['model_name']
    folds = load_split(spec.cohort, spec.split).spec.k_folds
    hp = default_hparams()
    session = open_session(spec, plan)
    where = f"{spec.cohort} / {spec.encoder} / {spec.split} | external {plan['target_cohort']}"

    def train(name, seed, data=None):
        runs = hp_runs(name, spec, folds)
        tcfg = {**config.training_config, 'model_name': name}
        for fold, run in enumerate(runs):
            if (run / HISTORY_JSON).is_file():
                logger.warning(f'Skipping fold {fold}: {run} is complete')
                continue
            seed_everything(seed)
            resume = run / LATEST_CKPT
            _train_fold(
                args, tcfg, spec.split, fold,
                cohort=spec.cohort,
                encoder=spec.encoder,
                resume_from=str(resume) if resume.is_file() else None,
                data=data(fold) if data else None
            )
        return [run / BEST_CKPT for run in runs]

    for seed in args.ft_seed or [0]:
        with config.overridden(hp_overrides(hp, seed)):
            logger.header(f'base | seed {seed} | {where}')
            base = train(base_run_name(run_name, seed), seed)
            scorer = Scorer(session)
            if predictions_path(spec, BASE, seed).exists():
                logger.warning(f'Skipping the base scores: {predictions_path(spec, BASE, seed)} exists')
            else:
                logger.result('Predictions', write_base(scorer, seed, base))

            for origin, k in groups(plan):
                path = predictions_path(spec, set_name(origin, k), seed)
                if path.exists():
                    logger.warning(f'Skipping {origin} k={k}: {path} exists')
                    continue
                trained = {}
                for draw in group_draws(plan, origin, k):
                    number = draw['draw']
                    logger.header(f'slides from {origin} | k={k} | draw {number} | seed {seed} | {where}')
                    trained[number] = train(
                        set_run_name(run_name, origin, k, number, seed), seed,
                        partial(fold_data, session, origin, k, number)
                    )
                logger.result('Predictions', write_group(scorer, hp, origin, k, seed, base, trained))
                for checkpoints in trained.values():
                    for checkpoint in checkpoints:
                        (checkpoint.parent / LATEST_CKPT).unlink(missing_ok=True)


def ft_analyze_command(args):
    from training.mil_mlp.finetune import load_plan
    from training.mil_mlp.finetune_analysis import analyze
    from training.mil_mlp.hp_analysis import SCORE_METRICS

    spec = _enter_ft_study(args)
    metrics = args.metric or list(SCORE_METRICS)
    unsupported = sorted(set(metrics) - set(SCORE_METRICS))
    if unsupported:
        raise ValueError(f'ft-analyze scores {list(SCORE_METRICS)} only, not {unsupported}')
    paths = analyze(
        spec, load_plan(spec), config.training_config['model_name'], resamples=args.resamples, metrics=metrics
    )
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


REROLL_STUDY = 'reroll_leakage'


def _enter_reroll_study(args):
    from data.pipelines import MILSpec
    from utils.study import enter_study

    if args.no_pooled:
        raise ValueError('reroll-* trains on the pooled vectors only')
    enter_study(REROLL_STUDY)
    config.set_active_model(getattr(args, 'model', None) or 'mil_mlp')
    return MILSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        encoder=getattr(args, 'encoder', None),
        split=args.split
    )


def _reroll_folds(args):
    from training.mil_mlp.reroll import FOLDS
    return args.folds or FOLDS


def _reroll_seeds(args):
    from training.mil_mlp.reroll import SEEDS
    return args.n_seeds or SEEDS


def reroll_splits_command(args):
    from training.mil_mlp.reroll import build_caches, write_plans

    spec = _enter_reroll_study(args)
    folds, seeds = _reroll_folds(args), list(range(_reroll_seeds(args)))
    logger.section(f'{spec.cohort} / {spec.encoder} / {spec.split} -> {folds} folds x {len(seeds)} seeds')
    build_caches(spec, folds, seeds, write_plans(spec, folds, seeds))
    if args.target_cohort:
        from training.mil_mlp.hp_search import prepare_cohort

        prepare_cohort(args.target_cohort, spec.encoder, args.target_split or CROSS_TARGET_SPLIT)


def reroll_train_command(args):
    from data.splits.manifest import MANIFEST_JSON, split_dir
    from training.mil_mlp.evaluation import BEST_CKPT
    from training.mil_mlp.hp_search import write_external, write_predictions
    from training.mil_mlp.reroll import external_path, predictions_path, reroll_runs, seed_spec, train_overrides
    from training.results import HISTORY_JSON, LATEST_CKPT
    from training.utils import seed_everything

    spec = _enter_reroll_study(args)
    folds = _reroll_folds(args)
    run_name = config.training_config['model_name']

    for seed in args.reroll_seed or range(_reroll_seeds(args)):
        target = seed_spec(spec, folds, seed)
        if not (split_dir(spec.cohort, target.split) / MANIFEST_JSON).is_file():
            raise FileNotFoundError(
                f'No split {target.split!r} in the study; run reroll-splits --cohort {spec.cohort} '
                f'--encoder {spec.encoder} --split {spec.split} --folds {folds} --n-seeds {seed + 1} first'
            )
        runs = reroll_runs(run_name, target, folds)
        logger.header(
            f'fold seed {seed} | {spec.cohort} / {spec.encoder} / {target.split} | train seed {args.train_seed}')

        with config.overridden(train_overrides(args.train_seed)):
            tcfg = config.training_config
            for fold, run in enumerate(runs):
                if (run / HISTORY_JSON).is_file():
                    logger.warning(f'Skipping fold {fold}: {run} is complete')
                    continue
                seed_everything(args.train_seed)
                resume = run / LATEST_CKPT
                _train_fold(
                    args, tcfg, target.split, fold,
                    cohort=spec.cohort,
                    encoder=spec.encoder,
                    resume_from=str(resume) if resume.is_file() else None
                )

            checkpoints = [run / BEST_CKPT for run in runs]
            path = predictions_path(spec, folds, seed)
            if path.exists():
                logger.warning(f'Predictions exist at {path}, kept as is')
            else:
                logger.result('Predictions', write_predictions(target, checkpoints, path))
                for run in runs:
                    for stale in (LATEST_CKPT, 'final.ckpt'):
                        (run / stale).unlink(missing_ok=True)

            if args.target_cohort:
                external = external_path(spec, folds, seed, args.target_cohort)
                if external.exists():
                    logger.warning(f'External predictions exist at {external}, kept as is')
                else:
                    logger.result('External', write_external(
                        spec.encoder, checkpoints, args.target_cohort,
                        args.target_split or CROSS_TARGET_SPLIT, external
                    ))


def reroll_analyze_command(args):
    from training.mil_mlp.hp_analysis import SCORE_METRICS
    from training.mil_mlp.reroll import analyze

    spec = _enter_reroll_study(args)
    metrics = args.metric or list(SCORE_METRICS)
    unsupported = sorted(set(metrics) - set(SCORE_METRICS))
    if unsupported:
        raise ValueError(f'reroll-analyze scores {list(SCORE_METRICS)} only, not {unsupported}')
    paths = analyze(
        spec, _reroll_folds(args), config.training_config['model_name'],
        target=args.target_cohort, resamples=args.resamples, metrics=metrics
    )
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_midog_aug_study(args):
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    if not args.base_split:
        raise ValueError(
            '--base-split is required: the clean MIDOG split the augmented copies are drawn from, e.g. scanner-wise')
    enter_study(AUG_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    return getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')


def midog_aug_splits_command(args):
    from preprocessing.midog import MidogAugSplitBuilder

    cohort = _enter_midog_aug_study(args)
    MidogAugSplitBuilder(cohort, args.base_split, _aug_names(args, _aug_conditions()), _aug_levels(args),
                         _aug_seed(args)).run()


def midog_aug_train_command(args):
    from data.pipelines.midog import DetectionSpec
    from preprocessing.midog import load_split
    from training.retinanet.trainer import run_directory
    from training.utils import load_hyperparams
    from utils.study import isolated

    cohort = _enter_midog_aug_study(args)
    tcfg = config.training_config
    overrides = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     negative_ratio=args.negative_ratio, copy_seed=_aug_seed(args))

    if args.resume:
        if args.all_folds:
            raise ValueError('--all-folds cannot be combined with --resume. Resume one fold at a time')
        resume = isolated(Path(args.resume))
        saved = load_hyperparams(resume.parent if resume.is_file() else resume) or {}
        if not saved.get('split'):
            raise ValueError(f'Cannot tell which split {resume} was trained on (no hyperparams with a split)')
        spec = DetectionSpec.from_config(cohort=cohort, split=saved['split'], **overrides)
        _train_midog_fold(args, tcfg, spec, args.fold, resume_from=str(resume))
        return

    for split in _aug_splits(args, _aug_conditions()):
        spec = DetectionSpec.from_config(cohort=cohort, split=split, **overrides)
        plan = load_split(cohort, split)
        for fold in (range(plan.spec.k_folds) if args.all_folds else [args.fold]):
            run = isolated(run_directory(tcfg['model_name'], cohort, split, fold))
            if run.exists():
                logger.warning(f'Skipping {split} fold {fold}: {run} exists (continue it with --resume {run})')
                continue
            _train_midog_fold(args, tcfg, spec, fold)


def midog_aug_eval_command(args):
    from training.results import reports_dir
    from training.retinanet.evaluation import BEST_CKPT, evaluate_midog, print_midog_test_report, \
        write_midog_test_report
    from training.retinanet.trainer import run_directory
    from utils.study import isolated

    cohort = _enter_midog_aug_study(args)
    run_name = config.training_config['model_name']

    for split in _aug_splits(args, _aug_conditions()):
        checkpoint = run_directory(run_name, cohort, split, 0) / BEST_CKPT
        report = isolated(reports_dir(cohort=cohort) / f'{run_name}_test_{split}.csv')
        if not checkpoint.is_file():
            logger.warning(f'Skipping {split}: no {checkpoint}')
            continue
        if report.exists():
            logger.warning(f'Skipping {split}: {report} exists, delete it by hand to re-evaluate')
            continue
        rows = evaluate_midog(split, num_workers=args.num_workers)
        print_midog_test_report(rows, split)
        logger.result('Saved', write_midog_test_report(rows, split))


def midog_aug_results_command(args):
    from training.retinanet.augmented import midog_aug_rows, print_midog_aug_summary, write_midog_aug_summary

    cohort = _enter_midog_aug_study(args)
    run_name = config.training_config['model_name']

    rows = midog_aug_rows(cohort, args.base_split, run_name, _aug_names(args, _aug_conditions()), _aug_levels(args))
    if not rows:
        logger.warning(f'No augmented-copy test reports for {cohort} / {args.base_split}; run midog-aug-eval first')
        return
    print_midog_aug_summary(rows, args.base_split)
    logger.result('Saved', write_midog_aug_summary(rows, cohort, args.base_split, run_name))


def midog_aug_ext_command(args):
    from data.splits import aug_grid, aug_split_name
    from preprocessing.midog import load_split
    from training.results import reports_dir
    from training.retinanet.case_pool import detections_dir, pool_path
    from training.retinanet.external import ExternalRun, predict_runs, score_runs, write_aug_trend
    from training.retinanet.trainer import run_directory

    cohort = _enter_midog_aug_study(args)
    target = _external_target(args)
    run_name = config.training_config['model_name']
    extra = {
        aug_split_name(args.base_split, aug, level): {'base': args.base_split, 'aug': aug, 'level': level}
        for aug, level in aug_grid(_aug_names(args, _aug_conditions()), _aug_levels(args))
    }

    runs = []
    for split in extra:
        try:
            folds = load_split(cohort, split).spec.k_folds
        except FileNotFoundError:
            logger.warning(f'Skipping {split}: no split in the study, run midog-aug-splits first')
            continue
        directory = detections_dir(cohort, run_name, split)
        runs += [
            ExternalRun(split, fold, run_directory(run_name, cohort, split, fold), pool_path(directory, fold, target))
            for fold in range(folds)
        ]

    predict_runs(runs, target, num_workers=args.num_workers, device=args.device)
    stem = reports_dir(cohort=cohort) / f'{run_name}_aug_{args.base_split}_external_{target}'
    summary, paths = score_runs(runs, target, stem, extra, resamples=args.resamples, seed=args.seed or 0)
    paths.append(write_aug_trend(
        summary, f'{run_name} | {cohort} -> {target} | {args.base_split} + copies (mean ± sd over folds)',
        stem.with_name(f'{stem.name}_trend.png')
    ))
    for path in paths:
        if path:
            logger.result('Saved', path)


def midog_aug_test_ci_command(args):
    from data.splits import aug_grid, aug_split_name
    from preprocessing.midog import load_split
    from training.results import reports_dir
    from training.retinanet.case_pool import detections_dir, pool_path
    from training.retinanet.external import ExternalRun, predict_test_runs, score_runs
    from training.retinanet.threshold import TEST
    from training.retinanet.trainer import run_directory

    cohort = _enter_midog_aug_study(args)
    run_name = config.training_config['model_name']
    extra = {
        aug_split_name(args.base_split, aug, level): {'base': args.base_split, 'aug': aug, 'level': level}
        for aug, level in aug_grid(_aug_names(args, _aug_conditions()), _aug_levels(args))
    }

    runs = []
    for split in extra:
        try:
            folds = load_split(cohort, split).spec.k_folds
        except FileNotFoundError:
            logger.warning(f'Skipping {split}: no split in the study, run midog-aug-splits first')
            continue
        directory = detections_dir(cohort, run_name, split)
        runs += [
            ExternalRun(split, fold, run_directory(run_name, cohort, split, fold), pool_path(directory, fold, TEST))
            for fold in range(folds)
        ]

    predict_test_runs(runs, num_workers=args.num_workers, device=args.device)
    _, paths = score_runs(
        runs, TEST, reports_dir(cohort=cohort) / f'{run_name}_aug_{args.base_split}_test_ci', extra,
        resamples=args.resamples, seed=args.seed or 0, title=f'{cohort} own test set'
    )
    for path in paths:
        logger.result('Saved', path)


def _enter_scc_aug_study(args):
    from utils.study import enter_study

    if not args.base_split:
        raise ValueError(
            '--base-split is required: the clean CanineSCC split the augmented copies are drawn from, e.g. sample-wise'
        )
    enter_study(AUG_STUDY)
    config.set_active_model(getattr(args, 'model', None) or 'scc_unet')
    return getattr(args, 'cohort', None) or config.get('scc.cohort', 'CanineSCC')


def _scc_aug_base(args):
    from preprocessing.scc import refold_name
    return refold_name(args.base_split, args.folds) if args.folds else args.base_split


def _scc_study_plan(model_name, cohort):
    from preprocessing.scc import DatasetFingerprint
    from training.unet import UNetPlan
    from training.unet.trainer import plan_directory
    from utils.study import isolated

    directory = isolated(plan_directory(model_name, cohort))
    try:
        return UNetPlan.load(directory)
    except FileNotFoundError:
        pass

    base = config.base_checkpoint_dir / model_name / cohort
    plan, fingerprint = UNetPlan.load(base), DatasetFingerprint.load(base)
    fingerprint.save(directory)
    plan.save(directory)
    logger.info(f'Copied the clean nnU-Net plan from {base} to {directory}')
    return plan


def scc_aug_splits_command(args):
    from preprocessing.scc import SccAugSplitBuilder

    cohort = _enter_scc_aug_study(args)
    SccAugSplitBuilder(cohort, args.base_split, _aug_names(args, _aug_conditions()), _aug_levels(args),
                       _aug_seed(args), folds=args.folds).run()


def scc_aug_train_command(args):
    from data.pipelines.scc import SegmentationSpec
    from preprocessing.scc import load_split
    from training.unet.trainer import run_directory
    from training.utils import load_hyperparams
    from utils.study import isolated

    cohort = _enter_scc_aug_study(args)
    tcfg = config.training_config
    plan = _scc_study_plan(tcfg['model_name'], cohort)
    overrides = dict(cohort=cohort, num_workers=args.num_workers, tiles_root=args.tiles_dir, copy_seed=_aug_seed(args))

    if args.resume:
        if args.all_folds:
            raise ValueError('--all-folds cannot be combined with --resume. Resume one fold at a time')
        resume = isolated(Path(args.resume))
        saved = load_hyperparams(resume.parent if resume.is_file() else resume) or {}
        if not saved.get('split'):
            raise ValueError(f'Cannot tell which split {resume} was trained on (no hyperparams with a split)')
        spec = SegmentationSpec.from_config(split=saved['split'], **overrides)
        _train_scc_fold(args, tcfg, spec, plan, saved.get('fold', args.fold), resume_from=str(resume))
        return

    for split in _aug_splits(args, _aug_conditions(), _scc_aug_base(args)):
        spec = SegmentationSpec.from_config(split=split, **overrides)
        folds = range(load_split(cohort, split).fold_count) if args.all_folds else [args.fold]
        for fold in folds:
            run = isolated(run_directory(tcfg['model_name'], cohort, split, fold))
            if run.exists():
                logger.warning(f'Skipping {split} fold {fold}: {run} exists (continue it with --resume {run})')
                continue
            _train_scc_fold(args, tcfg, spec, plan, fold)


def scc_aug_predict_command(args):
    from data.pipelines.scc import SegmentationSpec
    from preprocessing.scc import load_split
    from training.unet.predict import (
        RESULTS_FILENAME, InferenceSettings, available_folds, cross_validate, predict_test, save_postprocessing,
    )
    from training.unet.trainer import plan_directory
    from utils.study import isolated

    cohort = _enter_scc_aug_study(args)
    model_name = config.training_config['model_name']
    plan = _scc_study_plan(model_name, cohort)
    settings = InferenceSettings.from_config(
        device=args.device,
        tile_step_size=getattr(args, 'tile_step_size', None),
        use_mirroring=False if getattr(args, 'no_tta', False) else None,
        use_gaussian=False if getattr(args, 'no_gaussian', False) else None,
    )

    for split in _aug_splits(args, _aug_conditions(), _scc_aug_base(args)):
        report = isolated(plan_directory(model_name, cohort) / split / RESULTS_FILENAME)
        try:
            k_folds = load_split(cohort, split).fold_count
        except FileNotFoundError:
            logger.warning(f'Skipping {split}: split not built')
            continue
        if not available_folds(model_name, cohort, split, k_folds):
            logger.warning(f'Skipping {split}: no trained folds')
            continue
        if report.exists():
            logger.warning(f'Skipping {split}: {report} exists, delete it by hand to re-evaluate')
            continue

        spec = SegmentationSpec.from_config(cohort=cohort, split=split, num_workers=args.num_workers,
                                            tiles_root=args.tiles_dir, copy_seed=_aug_seed(args)).with_plan(plan)
        postprocessing = None
        if config.get('scc_unet.inference.postprocessing', True) and not args.no_postprocessing:
            postprocessing, _ = cross_validate(spec, plan, model_name, k_folds=k_folds, settings=settings)
            save_postprocessing(postprocessing, model_name, cohort, split)
        predict_test(spec, plan, model_name, k_folds=k_folds, postprocessing=postprocessing, settings=settings)


def scc_aug_results_command(args):
    from training.unet.augmented import print_scc_aug_summary, scc_aug_rows, write_scc_aug_summary

    cohort = _enter_scc_aug_study(args)
    model_name = config.training_config['model_name']

    base = _scc_aug_base(args)
    rows = scc_aug_rows(cohort, base, model_name, _aug_names(args, _aug_conditions()), _aug_levels(args))
    if not rows:
        logger.warning(f'No augmented-copy test results for {cohort} / {base}; run scc-aug-predict first')
        return
    print_scc_aug_summary(rows, base)
    logger.result('Saved', write_scc_aug_summary(rows, cohort, base, model_name))


def _scc_aug_inference(args):
    from training.unet.predict import InferenceSettings

    return InferenceSettings.from_config(
        device=args.device,
        tile_step_size=getattr(args, 'tile_step_size', None),
        use_mirroring=False if getattr(args, 'no_tta', False) else None,
    )


def scc_aug_test_ci_command(args):
    from training.unet.augmented import analyze_scc_aug_test, ready_splits
    from training.unet.test_ci import predict_test_samples

    cohort = _enter_scc_aug_study(args)
    model_name = config.training_config['model_name']
    base = _scc_aug_base(args)
    settings = _scc_aug_inference(args)

    for split, folds in ready_splits(cohort, model_name, _aug_splits(args, _aug_conditions(), base)).items():
        predict_test_samples(split, model_name, folds, settings, args.num_workers, cohort=cohort,
                             tiles_root=args.tiles_dir, copy_seed=_aug_seed(args))
    paths = analyze_scc_aug_test(cohort, base, model_name, _aug_names(args, _aug_conditions()), _aug_levels(args),
                                 resamples=args.resamples, seed=args.seed if args.seed is not None else 42)
    if not paths:
        logger.warning(f'No per-sample test predictions for {cohort} / {base}; run scc-aug-predict first')
    for path in paths:
        logger.result('Saved', path)


def scc_aug_catch_predict_command(args):
    from data.splits import aug_grid, aug_split_name
    from preprocessing.scc.catch import CatchCohort
    from training.unet.augmented import predict_scc_aug_catch, ready_splits
    from training.unet.catch import MAX_TILES

    cohort = _enter_scc_aug_study(args)
    catch = CatchCohort(slides_dir=args.catch_dir)
    model_name = config.training_config['model_name']
    plan = _scc_study_plan(model_name, cohort)
    base = _scc_aug_base(args)

    ready = ready_splits(cohort, model_name, _aug_splits(args, _aug_conditions(), base))
    levels = {}
    for aug, level in aug_grid(_aug_names(args, _aug_conditions()), _aug_levels(args)):
        split = aug_split_name(base, aug, level)
        if split in ready:
            levels.setdefault(level, {})[split] = ready[split]

    out_dir = predict_scc_aug_catch(catch, model_name, plan, list(levels.values()),
                                    max_tiles=args.max_tiles or MAX_TILES,
                                    seed=args.seed if args.seed is not None else 42,
                                    settings=_scc_aug_inference(args), limit=args.limit)
    logger.result('Saved', out_dir)


def scc_aug_catch_analyze_command(args):
    from training.unet.augmented import analyze_scc_aug_catch

    cohort = _enter_scc_aug_study(args)
    paths = analyze_scc_aug_catch(cohort, _scc_aug_base(args), config.training_config['model_name'],
                                  _aug_names(args, _aug_conditions()), _aug_levels(args),
                                  resamples=args.resamples, seed=args.seed if args.seed is not None else 42)
    for path in paths:
        logger.result('Saved', path)


SCC_HP_FOLDS = 3
SCC_HP_CONFIGS = 20


def _enter_scc_hp_study(args):
    from data.pipelines.scc import SegmentationSpec
    from training.unet.hp_search import study_split
    from training.unet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(HP_STUDY)
    config.set_active_model(MODEL_BLOCK)
    base = args.split or config.get('scc.segmenter.split', 'sample-wise')
    folds = args.folds or SCC_HP_FOLDS
    spec = SegmentationSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        split=study_split(base, folds),
        num_workers=args.num_workers,
        tiles_root=args.tiles_dir
    )
    return spec, base, folds


def _scc_hp_configs(args, configs):
    ids = args.hp_config or [entry['id'] for entry in configs]
    unknown = sorted(set(ids) - {entry['id'] for entry in configs})
    if unknown:
        raise ValueError(f'No config {unknown} in the pool of {len(configs)}')
    return ids


def scc_hp_prepare_command(args):
    from training.unet.hp_search import prepare_split

    spec, base, folds = _enter_scc_hp_study(args)
    logger.result('Split', prepare_split(spec.cohort, base, folds))
    _scc_study_plan(config.training_config['model_name'], spec.cohort)


def scc_hp_configs_command(args):
    from training.unet.hp_search import sample_configs, write_configs

    _enter_scc_hp_study(args)
    n_configs = args.n_configs or SCC_HP_CONFIGS
    configs = sample_configs(n_configs, args.config_seed)
    meta = {'n_configs': n_configs, 'config_seed': args.config_seed}
    logger.result('Configurations', f'{len(configs)} -> {write_configs(configs, meta)}')


def scc_hp_train_command(args):
    from preprocessing.scc import load_split
    from training.results import LATEST_CKPT
    from training.unet.hp_search import hp_overrides, hp_plan, hp_run, hp_run_name, is_trained, load_configs
    from training.utils import seed_everything

    spec, _, _ = _enter_scc_hp_study(args)
    configs = load_configs()
    run_name = config.training_config['model_name']
    base_plan = _scc_study_plan(run_name, spec.cohort)
    fold_count = load_split(spec.cohort, spec.split).fold_count
    folds = range(fold_count) if args.all_folds else [args.fold]

    for config_id in _scc_hp_configs(args, configs):
        hp = configs[config_id]
        name = hp_run_name(run_name, config_id)
        with config.overridden(hp_overrides(hp)):
            tcfg = {**config.training_config, 'model_name': name}
            run_spec = replace(spec, oversample_foreground=hp['oversample_foreground'])
            for fold in folds:
                if is_trained(name, spec, fold):
                    logger.warning(f'Skipping config {config_id} fold {fold}: {hp_run(name, spec, fold)} is complete')
                    continue
                logger.header(f'config {config_id} | fold {fold} | {spec.cohort} / {spec.split}')
                seed_everything(spec.seed)
                resume = hp_run(name, spec, fold) / LATEST_CKPT
                _train_scc_fold(
                    args, tcfg, run_spec, hp_plan(base_plan, hp), fold,
                    resume_from=str(resume) if resume.is_file() else None
                )


def scc_hp_predict_command(args):
    from preprocessing.scc import load_split
    from training.unet.hp_search import (
        best_checkpoints, hp_plan, hp_run_name, is_trained, load_configs, predictions_path, write_predictions,
    )
    from training.unet.predict import InferenceSettings

    spec, _, _ = _enter_scc_hp_study(args)
    configs = load_configs()
    run_name = config.training_config['model_name']
    base_plan = _scc_study_plan(run_name, spec.cohort)
    spec = spec.with_plan(base_plan)
    fold_count = load_split(spec.cohort, spec.split).fold_count
    settings = InferenceSettings.from_config(device=args.device)

    for config_id in _scc_hp_configs(args, configs):
        name = hp_run_name(run_name, config_id)
        path = predictions_path(spec, config_id)
        if path.exists():
            logger.warning(f'Skipping config {config_id}: {path} exists, delete it by hand to predict again')
            continue
        missing = [fold for fold in range(fold_count) if not is_trained(name, spec, fold)]
        if missing:
            logger.warning(f'Skipping config {config_id}: fold(s) {missing} are not trained to the end')
            continue
        logger.header(f'config {config_id} | {spec.cohort} / {spec.split}')
        plan = hp_plan(base_plan, configs[config_id])
        checkpoints = best_checkpoints(name, spec, fold_count)
        logger.result('Predictions', write_predictions(spec, plan, checkpoints, path, settings))


def scc_hp_analyze_command(args):
    from training.unet.hp_analysis import analyze
    from training.unet.hp_search import load_configs

    spec, _, _ = _enter_scc_hp_study(args)
    paths = analyze(spec, load_configs(), config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _predict_study_catch(args, runs, directory, exclude_patients=()):
    from preprocessing.scc.catch import CatchCohort
    from training.unet.catch import MAX_TILES
    from training.unet.predict import InferenceSettings
    from training.unet.study_eval import CI_SEED, predict_study_catch

    if not runs:
        logger.warning('No trained run to score on CATCH')
        return
    out_dir = predict_study_catch(
        CatchCohort(slides_dir=args.catch_dir), runs, directory,
        max_tiles=args.max_tiles or MAX_TILES,
        seed=args.seed if args.seed is not None else CI_SEED,
        settings=InferenceSettings.from_config(device=args.device),
        limit=args.limit, exclude_patients=exclude_patients
    )
    logger.result('Saved', out_dir)


def scc_hp_catch_predict_command(args):
    from preprocessing.scc import load_split
    from training.unet.hp_search import RUNS, best_checkpoints, hp_plan, hp_run_name, is_trained, load_configs
    from training.unet.study_eval import StudyRun, study_catch_dir

    spec, _, _ = _enter_scc_hp_study(args)
    configs = load_configs()
    run_name = config.training_config['model_name']
    base_plan = _scc_study_plan(run_name, spec.cohort)
    fold_count = load_split(spec.cohort, spec.split).fold_count

    runs = []
    for config_id in _scc_hp_configs(args, configs):
        name = hp_run_name(run_name, config_id)
        missing = [fold for fold in range(fold_count) if not is_trained(name, spec, fold)]
        if missing:
            logger.warning(f'Skipping config {config_id}: fold(s) {missing} are not trained to the end')
            continue
        runs.append(StudyRun(f'c{config_id:03d}', tuple(best_checkpoints(name, spec, fold_count)),
                             hp_plan(base_plan, configs[config_id])))
    _predict_study_catch(args, runs, study_catch_dir(run_name, spec.split, RUNS))


def scc_hp_catch_analyze_command(args):
    from training.unet.hp_analysis import analyze_catch
    from training.unet.hp_search import load_configs

    spec, _, _ = _enter_scc_hp_study(args)
    paths = analyze_catch(spec, load_configs(), config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


MIDOG_HP_CONFIGS = 20


def _enter_midog_hp_study(args):
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(HP_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    target = args.target_cohort if args.target_cohort and args.target_cohort.lower() != 'none' else None
    return cohort, args.split or config.get('midog.detector.split', 'case-wise'), target


def midog_hp_configs_command(args):
    from training.retinanet.hp_search import sample_configs, write_configs

    _enter_midog_hp_study(args)
    n_configs = args.n_configs or MIDOG_HP_CONFIGS
    configs = sample_configs(n_configs, args.config_seed)
    meta = {'n_configs': n_configs, 'config_seed': args.config_seed}
    logger.result('Configurations', f'{len(configs)} -> {write_configs(configs, meta)}')


def midog_hp_train_command(args):
    from data.pipelines.midog import DetectionSpec
    from preprocessing.midog import load_split
    from training.results import LATEST_CKPT
    from training.retinanet.hp_search import hp_overrides, hp_run, hp_run_name, is_trained, load_configs
    from training.utils import seed_everything

    cohort, split, _ = _enter_midog_hp_study(args)
    configs = load_configs()
    run_name = config.training_config['model_name']
    fold_count = load_split(cohort, split, config.base_splits_dir).spec.k_folds
    folds = range(fold_count) if args.all_folds else [args.fold]

    for config_id in _scc_hp_configs(args, configs):
        name = hp_run_name(run_name, config_id)
        with config.overridden(hp_overrides(configs[config_id])):
            tcfg = {**config.training_config, 'model_name': name}
            spec = DetectionSpec.from_config(
                cohort=cohort, split=split, num_workers=args.num_workers, splits_root=config.base_splits_dir
            )
            for fold in folds:
                run = hp_run(name, cohort, split, fold)
                if is_trained(run):
                    logger.warning(f'Skipping config {config_id} fold {fold}: {run} is complete')
                    continue
                logger.header(f'config {config_id} | fold {fold} | {cohort} / {split}')
                seed_everything(spec.seed)
                _train_midog_fold(
                    args, tcfg, spec, fold,
                    resume_from=str(run) if (run / LATEST_CKPT).is_file() else None
                )


def midog_hp_predict_command(args):
    from training.retinanet.hp_search import hp_run_name, load_configs, predict_configs

    cohort, split, target = _enter_midog_hp_study(args)
    configs = load_configs()
    run_name = config.training_config['model_name']
    names = {config_id: hp_run_name(run_name, config_id) for config_id in _scc_hp_configs(args, configs)}
    paths = predict_configs(cohort, split, names, target=target, num_workers=args.num_workers, device=args.device)
    logger.result('Detection files written', len(paths))


def midog_hp_analyze_command(args):
    from preprocessing.midog import load_split
    from training.retinanet.hp_analysis import analyze
    from training.retinanet.hp_search import load_configs

    cohort, split, target = _enter_midog_hp_study(args)
    paths = analyze(
        cohort, split, load_configs(), config.training_config['model_name'],
        folds=load_split(cohort, split, config.base_splits_dir).spec.k_folds,
        target=target, resamples=args.resamples
    )
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_scc_reroll_study(args):
    from training.unet.reroll import FOLDS, SEEDS
    from training.unet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(REROLL_STUDY)
    config.set_active_model(MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('scc.cohort', 'CanineSCC')
    base = args.split or config.get('scc.segmenter.split', 'sample-wise')
    seeds = args.reroll_seed or list(range(args.n_seeds or SEEDS))
    return cohort, base, args.folds or FOLDS, seeds


def _scc_reroll_spec(args, cohort, base, folds, seed):
    from data.pipelines.scc import SegmentationSpec
    from preprocessing.scc.splits import MANIFEST_JSON, split_dir
    from training.unet.reroll import seed_split

    split = seed_split(base, folds, seed)
    if not (split_dir(cohort, split) / MANIFEST_JSON).is_file():
        raise FileNotFoundError(
            f'No split {split!r} in the study; run scc-reroll-splits --split {base} --folds {folds} '
            f'--n-seeds {seed + 1} first'
        )
    return SegmentationSpec.from_config(
        cohort=cohort, split=split, num_workers=args.num_workers, tiles_root=args.tiles_dir
    )


def scc_reroll_splits_command(args):
    from training.unet.reroll import write_plans

    cohort, base, folds, seeds = _enter_scc_reroll_study(args)
    logger.section(f'{cohort} / {base} -> {folds} folds x {len(seeds)} seeds')
    write_plans(cohort, base, folds, seeds)
    _scc_study_plan(config.training_config['model_name'], cohort)


def scc_reroll_train_command(args):
    from training.results import LATEST_CKPT
    from training.unet.hp_search import hp_run, is_trained
    from training.unet.reroll import train_overrides
    from training.utils import seed_everything

    cohort, base, folds, seeds = _enter_scc_reroll_study(args)
    run_name = config.training_config['model_name']
    plan = _scc_study_plan(run_name, cohort)

    for seed in seeds:
        spec = _scc_reroll_spec(args, cohort, base, folds, seed)
        with config.overridden(train_overrides()):
            tcfg = config.training_config
            for fold in (range(folds) if args.all_folds else [args.fold]):
                if is_trained(run_name, spec, fold):
                    logger.warning(f'Skipping fold seed {seed} fold {fold}: {hp_run(run_name, spec, fold)} is complete')
                    continue
                logger.header(f'fold seed {seed} | fold {fold} | {cohort} / {spec.split}')
                seed_everything(spec.seed)
                resume = hp_run(run_name, spec, fold) / LATEST_CKPT
                _train_scc_fold(args, tcfg, spec, plan, fold, resume_from=str(resume) if resume.is_file() else None)


def scc_reroll_predict_command(args):
    from training.unet.hp_search import best_checkpoints, is_trained, write_predictions
    from training.unet.predict import InferenceSettings
    from training.unet.reroll import predictions_path

    cohort, base, folds, seeds = _enter_scc_reroll_study(args)
    run_name = config.training_config['model_name']
    plan = _scc_study_plan(run_name, cohort)
    settings = InferenceSettings.from_config(device=args.device)

    for seed in seeds:
        path = predictions_path(cohort, base, folds, seed)
        if path.exists():
            logger.warning(f'Skipping fold seed {seed}: {path} exists, delete it by hand to predict again')
            continue
        spec = _scc_reroll_spec(args, cohort, base, folds, seed).with_plan(plan)
        missing = [fold for fold in range(folds) if not is_trained(run_name, spec, fold)]
        if missing:
            logger.warning(f'Skipping fold seed {seed}: fold(s) {missing} are not trained to the end')
            continue
        logger.header(f'fold seed {seed} | {cohort} / {spec.split}')
        checkpoints = best_checkpoints(run_name, spec, folds)
        logger.result('Predictions', write_predictions(spec, plan, checkpoints, path, settings))


def scc_reroll_analyze_command(args):
    from training.unet.reroll import analyze

    cohort, base, folds, _ = _enter_scc_reroll_study(args)
    paths = analyze(cohort, base, folds, config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def scc_reroll_catch_predict_command(args):
    from training.unet.hp_search import best_checkpoints, is_trained
    from training.unet.reroll import catch_directory, seed_label
    from training.unet.study_eval import StudyRun

    cohort, base, folds, seeds = _enter_scc_reroll_study(args)
    run_name = config.training_config['model_name']
    plan = _scc_study_plan(run_name, cohort)

    runs = []
    for seed in seeds:
        spec = _scc_reroll_spec(args, cohort, base, folds, seed)
        missing = [fold for fold in range(folds) if not is_trained(run_name, spec, fold)]
        if missing:
            logger.warning(f'Skipping fold seed {seed}: fold(s) {missing} are not trained to the end')
            continue
        runs.append(StudyRun(seed_label(seed), tuple(best_checkpoints(run_name, spec, folds)), plan))
    _predict_study_catch(args, runs, catch_directory(run_name, base, folds))


def scc_reroll_catch_analyze_command(args):
    from training.unet.reroll import analyze_catch

    cohort, base, folds, seeds = _enter_scc_reroll_study(args)
    paths = analyze_catch(cohort, base, folds, seeds, config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_midog_reroll_study(args):
    from training.retinanet.reroll import BASE_SPLIT, FOLDS, SEEDS
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(REROLL_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    target = args.target_cohort if args.target_cohort and args.target_cohort.lower() != 'none' else None
    seeds = args.reroll_seed or list(range(args.n_seeds or SEEDS))
    return cohort, args.split or BASE_SPLIT, args.folds or FOLDS, seeds, target


def midog_reroll_splits_command(args):
    from training.retinanet.reroll import write_plans

    cohort, base, folds, seeds, _ = _enter_midog_reroll_study(args)
    logger.section(f'{cohort} / {base} -> {folds} folds x {len(seeds)} seeds')
    write_plans(cohort, base, folds, seeds)


def midog_reroll_train_command(args):
    from data.pipelines.midog import DetectionSpec
    from training.results import LATEST_CKPT
    from training.retinanet.hp_search import hp_run, is_trained
    from training.retinanet.reroll import require_split, train_overrides
    from training.utils import seed_everything

    cohort, base, folds, seeds, _ = _enter_midog_reroll_study(args)
    run_name = config.training_config['model_name']

    for seed in seeds:
        split = require_split(cohort, base, folds, seed)
        with config.overridden(train_overrides()):
            tcfg = config.training_config
            spec = DetectionSpec.from_config(cohort=cohort, split=split, num_workers=args.num_workers)
            for fold in (range(folds) if args.all_folds else [args.fold]):
                run = hp_run(run_name, cohort, split, fold)
                if is_trained(run):
                    logger.warning(f'Skipping fold seed {seed} fold {fold}: {run} is complete')
                    continue
                logger.header(f'fold seed {seed} | fold {fold} | {cohort} / {split}')
                seed_everything(spec.seed)
                _train_midog_fold(
                    args, tcfg, spec, fold,
                    resume_from=str(run) if (run / LATEST_CKPT).is_file() else None
                )


def midog_reroll_predict_command(args):
    from training.retinanet.reroll import predict_seeds

    cohort, base, folds, seeds, target = _enter_midog_reroll_study(args)
    paths = predict_seeds(
        cohort, base, folds, seeds, config.training_config['model_name'],
        target=target, num_workers=args.num_workers, device=args.device
    )
    logger.result('Detection files written', len(paths))


def midog_reroll_analyze_command(args):
    from training.retinanet.reroll import analyze

    cohort, base, folds, _, target = _enter_midog_reroll_study(args)
    paths = analyze(
        cohort, base, folds, config.training_config['model_name'], target=target, resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_midog_va_study(args):
    from training.retinanet.trainer import MODEL_BLOCK
    from training.retinanet.val_absorb import BASE_SPLIT
    from utils.study import enter_study

    enter_study(VAL_ABSORB_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    target = args.target_cohort if args.target_cohort and args.target_cohort.lower() != 'none' else None
    return cohort, args.split or BASE_SPLIT, target


def midog_va_prepare_command(args):
    from training.retinanet.val_absorb import FOLDS, prepare_split

    cohort, split, _ = _enter_midog_va_study(args)
    logger.result('Split', prepare_split(cohort, split, args.folds or FOLDS))


def midog_va_configs_command(args):
    from training.retinanet.val_absorb import TOP, pool_configs, write_pool

    cohort, split, _ = _enter_midog_va_study(args)
    top = args.top if args.top is not None else TOP
    pool = pool_configs(cohort, split, config.training_config['model_name'], top)
    path = write_pool(cohort, split, pool, {'cohort': cohort, 'split': split, 'top': top})
    for entry in pool:
        logger.result(
            f"c{entry['id']:03d}", f"{entry['origin']} #{entry['hp_config']} (hp val F1 {entry['hp_val_f1']:.4f})")
    logger.result('Pool', f'{len(pool)} configs -> {path}')


def midog_va_train_command(args):
    from data.pipelines.midog import DetectionSpec
    from preprocessing.midog import load_split
    from training.mil_mlp.val_absorb import CLEAN, CONDITIONS, REFIT
    from training.results import LATEST_CKPT
    from training.retinanet.external import external_index
    from training.retinanet.hp_search import hp_run, is_trained
    from training.retinanet.val_absorb import (
        clean_setting, load_pool, overrides, predict, train_folds, va_run_name, va_runs,
    )
    from training.utils import seed_everything

    cohort, split, target = _enter_midog_va_study(args)
    pool = load_pool(cohort, split)
    run_name = config.training_config['model_name']
    folds = load_split(cohort, split).spec.k_folds
    wanted = set(args.condition or CONDITIONS)
    if target:
        external_index(target)

    for config_id in _scc_va_configs(args, pool):
        for seed in args.va_seed or [0]:
            for condition in CONDITIONS:
                if condition not in wanted:
                    continue
                epochs = threshold = None
                if condition == REFIT:
                    clean = va_run_name(run_name, CLEAN, config_id, seed)
                    epochs, threshold = clean_setting(va_runs(clean, CLEAN, cohort, split, folds))
                name = va_run_name(run_name, condition, config_id, seed)
                logger.header(
                    f'{condition} | config {config_id} | seed {seed} | {cohort} / {split}'
                    + (f' | {epochs} epochs, threshold {threshold:.2f}' if epochs else '')
                )

                runs = {fold: hp_run(name, cohort, split, fold) for fold in train_folds(condition, folds)}
                with config.overridden(overrides(pool[config_id], seed, condition, epochs)):
                    tcfg = {**config.training_config, 'model_name': name}
                    spec = DetectionSpec.from_config(cohort=cohort, split=split, num_workers=args.num_workers)
                    for fold, run in runs.items():
                        if is_trained(run):
                            logger.warning(f'Skipping fold {fold}: {run} is complete')
                            continue
                        seed_everything(seed)
                        _train_midog_fold(
                            args, tcfg, spec, fold,
                            resume_from=str(run) if (run / LATEST_CKPT).is_file() else None
                        )

                paths = predict(
                    cohort, split, condition, name, threshold=threshold, target=target,
                    num_workers=args.num_workers, device=args.device
                )
                logger.result('Detection files written', len(paths))
                for run in runs.values():
                    (run / LATEST_CKPT).unlink(missing_ok=True)


def midog_va_analyze_command(args):
    from training.retinanet.val_absorb import analyze, load_pool

    cohort, split, target = _enter_midog_va_study(args)
    paths = analyze(
        cohort, split, load_pool(cohort, split), config.training_config['model_name'],
        target=target, resamples=args.resamples
    )
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_midog_ft_study(args):
    from training.retinanet.finetune import BASE_SPLIT
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(FINETUNE_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    return cohort, args.split or BASE_SPLIT


def midog_ft_prepare_command(args):
    from preprocessing.midog.test_cohort import external_cohort
    from training.mil_mlp.finetune import group_draws, groups
    from training.retinanet.finetune import DRAWS, EPOCHS, FOLDS, K_GRID, LR_SCALE, build_plan, write_plan
    from training.retinanet.val_absorb import prepare_split

    cohort, split = _enter_midog_ft_study(args)
    logger.result('Split', prepare_split(cohort, split, args.folds or FOLDS))
    plan = build_plan(
        cohort, split, args.target_cohort or external_cohort(),
        k_grid=args.ft_k or K_GRID,
        draws=args.ft_draws or DRAWS,
        epochs=args.ft_epochs or EPOCHS,
        lr_scale=args.ft_lr_scale or LR_SCALE,
        seed=args.config_seed,
    )
    path = write_plan(plan)
    for origin, k in groups(plan):
        found = group_draws(plan, origin, k)
        logger.result(f'{origin} k={k} per scanner', f"{len(found)} draws of {len(found[0]['cases'][0])} cases")
    logger.result('Plan', path)


def _midog_ft_session(args, seed):
    from data.pipelines.midog import DetectionSpec
    from preprocessing.midog import load_split
    from training.mil_mlp.finetune import BASE
    from training.retinanet.finetune import Scorer, load_plan, overrides

    cohort, split = _enter_midog_ft_study(args)
    plan, split_plan = load_plan(cohort, split), load_split(cohort, split)
    with config.overridden(overrides(plan, BASE, seed)):
        spec = DetectionSpec.from_config(cohort=cohort, split=split, num_workers=args.num_workers)
    return plan, split_plan, spec, Scorer(plan, split_plan, args.num_workers, args.device)


def _run_midog_ft_jobs(args, plan, scorer, jobs, seed):
    from training.results import LATEST_CKPT
    from training.retinanet.finetune import keep_weights_only, overrides
    from training.retinanet.hp_search import is_trained
    from training.utils import seed_everything

    done = []
    for job in jobs:
        logger.header(f"{job.name} | fold {job.fold} | {plan['cohort']} / {plan['split']}")
        if is_trained(job.run):
            logger.warning(f'Training skipped: {job.run} is complete')
        else:
            with config.overridden(overrides(plan, job.arm, seed)):
                seed_everything(seed)
                _train_midog_fold(
                    args, {**config.training_config, 'model_name': job.name}, job.spec, job.fold,
                    resume_from=str(job.run) if (job.run / LATEST_CKPT).is_file() else None, init_weights=job.init
                )
        logger.result('Detection files written', len(scorer.predict(job)))
        done.append(job)
    for job in done:
        keep_weights_only(job)


def midog_ft_base_command(args):
    from training.retinanet.finetune import base_jobs

    for seed in args.ft_seed or [0]:
        plan, _, spec, scorer = _midog_ft_session(args, seed)
        folds = range(plan['folds']) if args.all_folds else [args.fold]
        run_name = config.training_config['model_name']
        _run_midog_ft_jobs(args, plan, scorer, base_jobs(plan, run_name, spec, seed, folds), seed)


def midog_ft_train_command(args):
    from training.mil_mlp.finetune import groups
    from training.retinanet.finetune import check_base, set_jobs

    for seed in args.ft_seed or [0]:
        plan, split_plan, spec, scorer = _midog_ft_session(args, seed)
        run_name = config.training_config['model_name']
        check_base(plan, run_name, seed)
        wanted = [
            (draw['origin'], draw['k'], draw['draw']) for draw in plan['draws']
            if (not args.ft_origin or draw['origin'] == args.ft_origin)
               and (not args.ft_k or draw['k'] in args.ft_k)
               and (not args.ft_draw or draw['draw'] in args.ft_draw)
        ]
        if not wanted:
            raise ValueError(f'No set of the plan matches; it holds {groups(plan)}')
        for origin, k, draw in wanted:
            _run_midog_ft_jobs(
                args, plan, scorer, set_jobs(plan, split_plan, run_name, spec, origin, k, draw, seed), seed)


def midog_ft_analyze_command(args):
    from training.retinanet.finetune import load_plan
    from training.retinanet.finetune_analysis import analyze

    cohort, split = _enter_midog_ft_study(args)
    paths = analyze(
        load_plan(cohort, split), config.training_config['model_name'], args.ft_seed or [0], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_scc_va_study(args):
    from data.pipelines.scc import SegmentationSpec
    from training.unet.hp_search import study_split
    from training.unet.trainer import MODEL_BLOCK
    from training.unet.val_absorb import FOLDS
    from utils.study import enter_study

    enter_study(VAL_ABSORB_STUDY)
    config.set_active_model(MODEL_BLOCK)
    base = args.split or config.get('scc.segmenter.split', 'sample-wise')
    folds = args.folds or FOLDS
    spec = SegmentationSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        split=study_split(base, folds),
        num_workers=args.num_workers,
        tiles_root=args.tiles_dir
    )
    return spec, base, folds


def _scc_va_configs(args, pool):
    ids = args.va_config or [entry['id'] for entry in pool]
    unknown = sorted(set(ids) - {entry['id'] for entry in pool})
    if unknown:
        raise ValueError(f'No config {unknown} in the pool of {len(pool)}')
    return ids


def scc_va_prepare_command(args):
    from training.unet.hp_search import prepare_split

    spec, base, folds = _enter_scc_va_study(args)
    logger.result('Split', prepare_split(spec.cohort, base, folds))
    _scc_study_plan(config.training_config['model_name'], spec.cohort)


def scc_va_configs_command(args):
    from training.unet.val_absorb import TOP, pool_configs, write_pool

    spec, _, _ = _enter_scc_va_study(args)
    top = args.top if args.top is not None else TOP
    pool = pool_configs(spec.cohort, spec.split, top)
    path = write_pool(spec, pool, {'cohort': spec.cohort, 'split': spec.split, 'top': top})
    for entry in pool:
        logger.result(
            f"c{entry['id']:03d}",
            f"{entry['origin']} #{entry['hp_config']} (hp val dice {entry['hp_val_dice']:.4f})"
        )
    logger.result('Pool', f'{len(pool)} configs -> {path}')


def scc_va_train_command(args):
    from preprocessing.scc import load_split
    from training.results import LATEST_CKPT
    from training.unet.hp_search import hp_overrides, hp_plan, hp_run, is_trained
    from training.unet.val_absorb import absorbed_spec, load_pool, va_run_name
    from training.utils import seed_everything

    spec, _, _ = _enter_scc_va_study(args)
    pool = load_pool(spec)
    run_name = config.training_config['model_name']
    base_plan = _scc_study_plan(run_name, spec.cohort)
    fold_count = load_split(spec.cohort, spec.split).fold_count
    folds = range(fold_count) if args.all_folds else [args.fold]

    for config_id in _scc_va_configs(args, pool):
        hp = pool[config_id]
        name = va_run_name(run_name, config_id)
        with config.overridden(hp_overrides(hp)):
            tcfg = {**config.training_config, 'model_name': name}
            for fold in folds:
                if is_trained(name, spec, fold):
                    logger.warning(f'Skipping config {config_id} fold {fold}: {hp_run(name, spec, fold)} is complete')
                    continue
                logger.header(f'train + val | config {config_id} | fold {fold} | {spec.cohort} / {spec.split}')
                run_spec = absorbed_spec(spec, hp, fold)
                seed_everything(run_spec.seed)
                resume = hp_run(name, spec, fold) / LATEST_CKPT
                _train_scc_fold(
                    args, tcfg, run_spec, hp_plan(base_plan, hp), fold,
                    resume_from=str(resume) if resume.is_file() else None
                )


def scc_va_predict_command(args):
    from preprocessing.scc import load_split
    from training.mil_mlp.val_absorb import LEAKY, REFIT
    from training.unet.hp_search import hp_plan, is_trained, write_predictions
    from training.unet.predict import InferenceSettings
    from training.unet.val_absorb import checkpoints, load_pool, predictions_path, va_run_name

    spec, _, _ = _enter_scc_va_study(args)
    pool = load_pool(spec)
    run_name = config.training_config['model_name']
    base_plan = _scc_study_plan(run_name, spec.cohort)
    spec = spec.with_plan(base_plan)
    fold_count = load_split(spec.cohort, spec.split).fold_count
    settings = InferenceSettings.from_config(device=args.device)

    for config_id in _scc_va_configs(args, pool):
        name = va_run_name(run_name, config_id)
        missing = [fold for fold in range(fold_count) if not is_trained(name, spec, fold)]
        if missing:
            logger.warning(f'Skipping config {config_id}: fold(s) {missing} are not trained to the end')
            continue
        plan = hp_plan(base_plan, pool[config_id])
        for condition in (LEAKY, REFIT):
            path = predictions_path(spec, condition, config_id)
            if path.exists():
                logger.warning(f'Skipping {condition} config {config_id}: {path} exists')
                continue
            logger.header(f'{condition} | config {config_id} | {spec.cohort} / {spec.split}')
            chosen = checkpoints(condition, name, spec, fold_count)
            logger.result('Predictions', write_predictions(spec, plan, chosen, path, settings))


def scc_va_analyze_command(args):
    from training.unet.val_absorb import analyze, load_pool

    spec, _, _ = _enter_scc_va_study(args)
    paths = analyze(spec, load_pool(spec), config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def scc_va_catch_predict_command(args):
    from preprocessing.scc import load_split
    from training.mil_mlp.val_absorb import LEAKY, REFIT
    from training.unet.hp_search import hp_plan, is_trained
    from training.unet.study_eval import StudyRun
    from training.unet.val_absorb import catch_directory, checkpoints, load_pool, run_label, va_run_name

    spec, _, _ = _enter_scc_va_study(args)
    pool = load_pool(spec)
    run_name = config.training_config['model_name']
    base_plan = _scc_study_plan(run_name, spec.cohort)
    fold_count = load_split(spec.cohort, spec.split).fold_count

    runs = []
    for config_id in _scc_va_configs(args, pool):
        name = va_run_name(run_name, config_id)
        missing = [fold for fold in range(fold_count) if not is_trained(name, spec, fold)]
        if missing:
            logger.warning(f'Skipping config {config_id}: fold(s) {missing} are not trained to the end')
            continue
        plan = hp_plan(base_plan, pool[config_id])
        runs += [StudyRun(run_label(condition, config_id), tuple(checkpoints(condition, name, spec, fold_count)), plan)
                 for condition in (LEAKY, REFIT)]
    _predict_study_catch(args, runs, catch_directory(spec, run_name))


def scc_va_catch_analyze_command(args):
    from training.unet.val_absorb import analyze_catch, load_pool

    spec, _, _ = _enter_scc_va_study(args)
    paths = analyze_catch(spec, load_pool(spec), config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _enter_scc_ft_study(args):
    from data.pipelines.scc import SegmentationSpec
    from training.unet.finetune import FOLDS
    from training.unet.hp_search import study_split
    from training.unet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(FINETUNE_STUDY)
    config.set_active_model(MODEL_BLOCK)
    base = args.split or config.get('scc.segmenter.split', 'sample-wise')
    folds = args.folds or FOLDS
    spec = SegmentationSpec.from_config(
        cohort=getattr(args, 'cohort', None),
        split=study_split(base, folds),
        num_workers=args.num_workers,
        tiles_root=args.tiles_dir
    )
    return spec, base, folds


def scc_ft_prepare_command(args):
    from training.unet.finetune import EPOCHS, LR_SCALE, prepare

    spec, base, folds = _enter_scc_ft_study(args)
    epochs = args.ft_epochs if args.ft_epochs is not None else EPOCHS
    lr_scale = args.ft_lr_scale if args.ft_lr_scale is not None else LR_SCALE
    logger.result('Plan', prepare(spec, base, folds, args.catch_dir, epochs, lr_scale))
    _scc_study_plan(config.training_config['model_name'], spec.cohort)


def scc_ft_tiling_command(args):
    from preprocessing.scc.catch import CatchCohort
    from preprocessing.scc.finetune import tile_catch, tile_spec_of
    from training.unet.finetune import catch_tiles_dir, load_plan

    spec, _, _ = _enter_scc_ft_study(args)
    plan = load_plan(spec)
    cohort = CatchCohort(slides_dir=args.catch_dir or Path(plan['catch_dir']))
    names = [row['slide_key'] for row in plan['catch_slides']]
    logger.result('Tile index', tile_catch(cohort, names, tile_spec_of(spec.tiles_dir), catch_tiles_dir()))


def scc_ft_train_command(args):
    from preprocessing.scc.finetune import ORIGINS, TUNE
    from training.results import LATEST_CKPT
    from training.unet.finetune import finetune_overrides, init_weights, job_spec, jobs, load_plan, run_name
    from training.unet.hp_search import default_hparams, hp_overrides, hp_plan, hp_run, is_trained
    from training.utils import seed_everything

    spec, _, folds = _enter_scc_ft_study(args)
    plan = load_plan(spec)
    model_name = config.training_config['model_name']
    name = run_name(model_name)
    hp = default_hparams()
    unet_plan = hp_plan(_scc_study_plan(model_name, spec.cohort), hp)
    origins = [args.ft_origin] if args.ft_origin else list(ORIGINS)
    fold_ids = range(folds) if args.all_folds else [args.fold]

    for job in jobs(plan, origins, args.ft_k, fold_ids):
        run_spec = job_spec(spec, job, hp)
        if is_trained(name, run_spec, job.fold):
            logger.warning(f'Skipping {job.split} fold {job.fold}: {hp_run(name, run_spec, job.fold)} is complete')
            continue
        overrides = hp_overrides(hp)
        if job.arm == TUNE:
            overrides.update(finetune_overrides(plan, hp))
        start = init_weights(job, model_name, spec, hp)

        logger.header(f'{job.origin} k={job.k} | {job.arm} | fold {job.fold} | {spec.cohort} / {job.split}')
        with config.overridden(overrides):
            tcfg = {**config.training_config, 'model_name': name}
            seed_everything(run_spec.seed)
            resume = hp_run(name, run_spec, job.fold) / LATEST_CKPT
            _train_scc_fold(
                args, tcfg, run_spec, unet_plan, job.fold,
                resume_from=str(resume) if resume.is_file() else None, init_weights=start
            )


def _scc_ft_runs(args):
    from training.unet.finetune import load_plan
    from training.unet.finetune_analysis import run_tags, trained_runs
    from training.unet.hp_search import default_hparams, hp_plan

    spec, _, _ = _enter_scc_ft_study(args)
    plan = load_plan(spec)
    model_name = config.training_config['model_name']
    unet_plan = hp_plan(_scc_study_plan(model_name, spec.cohort), default_hparams())
    unknown = sorted(set(args.ft_run) - set(run_tags(plan)))
    if unknown:
        raise ValueError(f'No run {unknown} in the plan; choose from {", ".join(run_tags(plan))}')
    runs = [run for run in trained_runs(plan, model_name, unet_plan) if not args.ft_run or run.label in args.ft_run]
    return spec, plan, unet_plan, runs


def scc_ft_predict_command(args):
    from training.unet.finetune_analysis import predictions_path
    from training.unet.hp_search import write_predictions
    from training.unet.predict import InferenceSettings

    spec, _, unet_plan, runs = _scc_ft_runs(args)
    spec = spec.with_plan(unet_plan)
    settings = InferenceSettings.from_config(device=args.device)
    for run in runs:
        path = predictions_path(spec, run.label)
        if path.exists():
            logger.warning(f'Skipping {run.label}: {path} exists, delete it by hand to predict again')
            continue
        logger.header(f'{run.label} | {spec.cohort} / {spec.split}')
        logger.result('Predictions', write_predictions(spec, run.plan, run.checkpoints, path, settings))


def scc_ft_analyze_command(args):
    from training.unet.finetune import load_plan
    from training.unet.finetune_analysis import analyze

    spec, _, _ = _enter_scc_ft_study(args)
    paths = analyze(spec, load_plan(spec), config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def scc_ft_catch_predict_command(args):
    from training.unet.finetune_analysis import catch_directory

    spec, plan, _, runs = _scc_ft_runs(args)
    _predict_study_catch(args, runs, catch_directory(spec, config.training_config['model_name']),
                         exclude_patients=plan['catch_patients'])


def scc_ft_catch_analyze_command(args):
    from training.unet.finetune import load_plan
    from training.unet.finetune_analysis import analyze_catch

    spec, _, _ = _enter_scc_ft_study(args)
    paths = analyze_catch(spec, load_plan(spec), config.training_config['model_name'], resamples=args.resamples)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def _scc_catch_cohort(args):
    from preprocessing.scc.catch import CatchCohort

    config.set_active_model(getattr(args, 'model', None) or 'scc_unet')
    return CatchCohort(slides_dir=args.catch_dir)


def scc_catch_cohort_command(args):
    from collections import Counter
    from training.unet.catch import catch_dir

    cohort = _scc_catch_cohort(args)
    slides = cohort.slides
    logger.section(f'CATCH external cohort ({cohort.directory})')
    logger.result('Slides', f'{len(slides)} from {len({slide.sample_id for slide in slides})} patients')
    for kind, count in sorted(Counter(slide.tumour_type for slide in slides).items()):
        logger.result(kind, count)
    for reason, count in cohort.excluded.items():
        logger.result(f'Excluded: {reason}', count)
    path = cohort.write_manifest(catch_dir(config.training_config['model_name']) / 'catch_slides.csv')
    logger.result('Manifest', path)


def scc_catch_predict_command(args):
    from training.unet.catch import MAX_TILES, SPLITS, predict_catch
    from training.unet.predict import InferenceSettings

    cohort = _scc_catch_cohort(args)
    settings = InferenceSettings.from_config(
        device=args.device,
        tile_step_size=args.tile_step_size,
        use_mirroring=False if args.no_tta else None,
    )
    splits = [args.split] if args.split else list(SPLITS)
    out_dir = predict_catch(cohort, splits, max_tiles=args.max_tiles or MAX_TILES,
                            seed=args.seed if args.seed is not None else 42, settings=settings, limit=args.limit)
    logger.result('Saved', out_dir)


def scc_catch_analyze_command(args):
    from training.unet.catch import analyze_catch

    config.set_active_model(getattr(args, 'model', None) or 'scc_unet')
    paths = analyze_catch(config.training_config['model_name'], resamples=args.resamples,
                          seed=args.seed if args.seed is not None else 42)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


def scc_test_ci_command(args):
    from training.unet.catch import SPLITS
    from training.unet.predict import InferenceSettings
    from training.unet.test_ci import analyze_test, predict_test_samples

    config.set_active_model(getattr(args, 'model', None) or 'scc_unet')
    model_name = config.training_config['model_name']
    splits = [args.split] if args.split else list(SPLITS)
    settings = InferenceSettings.from_config(
        device=args.device,
        tile_step_size=args.tile_step_size,
        use_mirroring=False if args.no_tta else None,
    )
    for split in splits:
        predict_test_samples(split, model_name, config.get('scc.splits.k_folds', 5), settings, args.num_workers)
    path = analyze_test(model_name, splits, resamples=args.resamples, seed=args.seed if args.seed is not None else 42)
    logger.result('Saved', path)


EXTERNAL_STUDY = 'external_eval'


def _external_target(args):
    from preprocessing.midog.test_cohort import external_cohort

    target = args.target_cohort or external_cohort()
    if target.lower() == 'none':
        raise ValueError('This command needs an external cohort, e.g. --target-cohort MIDOG2021_TEST')
    return target


def midog_ext_tiling_command(args):
    from preprocessing.midog.test_cohort import TEST_PROTOCOL_TXT, build_test_index

    out_dir = build_test_index(_external_target(args))
    logger.print((out_dir / TEST_PROTOCOL_TXT).read_text(encoding='utf-8'))
    logger.result('Patch index', out_dir)


def midog_ext_eval_command(args):
    from preprocessing.midog import load_split, specs_from_config
    from training.results import reports_dir
    from training.retinanet.case_pool import detections_dir, pool_path
    from training.retinanet.external import ExternalRun, predict_runs, score_runs
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(EXTERNAL_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    target = _external_target(args)
    run_name = config.training_config['model_name']
    splits = [args.split] if args.split else [spec.name for spec in specs_from_config()]

    runs = []
    for split in splits:
        folds = load_split(cohort, split, config.base_splits_dir).spec.k_folds
        directory = detections_dir(cohort, run_name, split)
        runs += [
            ExternalRun(
                split, fold, config.base_checkpoint_dir / run_name / cohort / split / f'fold{fold}',
                pool_path(directory, fold, target)
            )
            for fold in range(folds)
        ]

    predict_runs(runs, target, num_workers=args.num_workers, device=args.device)
    _, paths = score_runs(
        runs, target, reports_dir(cohort=cohort) / f'{run_name}_external_{target}', resamples=args.resamples, seed=args.seed or 0
    )
    for path in paths:
        logger.result('Saved', path)


def midog_test_ci_command(args):
    from preprocessing.midog import load_split, specs_from_config
    from training.results import reports_dir
    from training.retinanet.case_pool import detections_dir, pool_path
    from training.retinanet.external import ExternalRun, predict_test_runs, score_runs
    from training.retinanet.threshold import TEST
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(EXTERNAL_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    cohort = getattr(args, 'cohort', None) or config.get('midog.cohort', 'MIDOG2021')
    run_name = config.training_config['model_name']
    splits = [args.split] if args.split else [spec.name for spec in specs_from_config()]

    runs = []
    for split in splits:
        folds = load_split(cohort, split, config.base_splits_dir).spec.k_folds
        directory = detections_dir(cohort, run_name, split)
        runs += [
            ExternalRun(
                split, fold, config.base_checkpoint_dir / run_name / cohort / split / f'fold{fold}',
                pool_path(directory, fold, TEST)
            )
            for fold in range(folds)
        ]

    predict_test_runs(runs, num_workers=args.num_workers, device=args.device, splits_root=config.base_splits_dir)
    _, paths = score_runs(
        runs, TEST, reports_dir(cohort=cohort) / f'{run_name}_test_ci',
        resamples=args.resamples, seed=args.seed or 0, title=f'{cohort} own test set'
    )
    for path in paths:
        logger.result('Saved', path)


THRESHOLD_STUDY = 'threshold_leakage'


def _enter_threshold_study(args):
    from preprocessing.midog.test_cohort import external_cohort
    from training.retinanet.trainer import MODEL_BLOCK
    from utils.study import enter_study

    enter_study(THRESHOLD_STUDY)
    config.set_active_model(getattr(args, 'model', None) or MODEL_BLOCK)
    target = args.target_cohort or external_cohort()
    return args.split or 'case-wise', (None if target.lower() == 'none' else target)


def midog_thr_cohort_command(args):
    from data.pipelines.midog.external import memory_mappable
    from preprocessing.midog.external import EXTERNAL_PROTOCOL_TXT, MidogppCohort, build_external_index

    _, target = _enter_threshold_study(args)
    if not args.target_cohort or not target:
        raise ValueError('midog-thr-cohort needs an external cohort, e.g. --target-cohort MIDOGpp')

    out_dir = build_external_index(target)
    logger.print((out_dir / EXTERNAL_PROTOCOL_TXT).read_text(encoding='utf-8'))
    first = MidogppCohort(target).cases[0]
    logger.result('ROI files', 'memory-mapped' if memory_mappable(first.path)
    else f'compressed, decoded one case at a time (checked {first.path.name})')
    logger.result('Patch index', out_dir)


def midog_thr_predict_command(args):
    from training.retinanet.threshold import predict_pools

    split, target = _enter_threshold_study(args)
    for path in predict_pools(split, target, num_workers=args.num_workers, device=args.device):
        logger.result('Saved', path)


def midog_thr_analyze_command(args):
    from training.retinanet.threshold_analysis import analyze_thresholds
    from training.retinanet.threshold_plots import plot_thresholds

    split, target = _enter_threshold_study(args)
    cohort, run_name = config.get('midog.cohort', 'MIDOG2021'), config.training_config['model_name']
    paths = analyze_thresholds(
        cohort, run_name, split, target=target, repeats=args.resamples, seed=args.seed if args.seed is not None else 42
    )
    paths += plot_thresholds(cohort, run_name, split, target)
    for path in paths:
        logger.result(path.name, f'{path.stat().st_size:,} bytes', width=48)


COMMANDS = {
    'info': info_command,
    'dataset-analysis': dataset_analysis_command,
    'annotation-filter': annotation_filter_command,
    'subsample': subsample_command,
    'splits': splits_command,
    'cptac-audit': cptac_audit_command,
    'cptac-clinical': cptac_clinical_command,
    'cptac-prune': cptac_prune_command,
    'probe': probe_command,
    'tiling': tiling_command,
    'features': features_command,
    'midog-tiling': midog_tiling_command,
    'midog-splits': midog_splits_command,
    'scc-splits': scc_splits_command,
    'scc-tiling': scc_tiling_command,
    'scc-plan': scc_plan_command,
    'scc-train': scc_train_command,
    'scc-predict': scc_predict_command,
    'midog-train': midog_train_command,
    'train': train_command,
    'results': results_command,
    'test_eval': test_eval_command,
    'midog-results': midog_results_command,
    'midog-test': midog_test_command,
    'scc-results': scc_results_command,
    'compare': compare_command,
    'aug-splits': aug_splits_command,
    'aug-features': aug_features_command,
    'aug-train': aug_train_command,
    'aug-eval': aug_eval_command,
    'aug-results': aug_results_command,
    'aug-compare': aug_compare_command,
    'aug-plot': aug_plot_command,
    'aug-cross': aug_cross_command,
    'aug-cross-compare': aug_cross_compare_command,
    'aug-cross-plot': aug_cross_plot_command,
    'aug-ci': aug_ci_command,
    'cross-eval': cross_eval_command,
    'cross-results': cross_results_command,
    'mil-ci': mil_ci_command,
    'midog-aug-splits': midog_aug_splits_command,
    'midog-aug-train': midog_aug_train_command,
    'midog-aug-eval': midog_aug_eval_command,
    'midog-aug-results': midog_aug_results_command,
    'midog-aug-ext': midog_aug_ext_command,
    'midog-ext-tiling': midog_ext_tiling_command,
    'midog-ext-eval': midog_ext_eval_command,
    'midog-test-ci': midog_test_ci_command,
    'midog-aug-test-ci': midog_aug_test_ci_command,
    'scc-aug-splits': scc_aug_splits_command,
    'scc-aug-train': scc_aug_train_command,
    'scc-aug-predict': scc_aug_predict_command,
    'scc-aug-results': scc_aug_results_command,
    'scc-aug-test-ci': scc_aug_test_ci_command,
    'scc-aug-catch-predict': scc_aug_catch_predict_command,
    'scc-aug-catch-analyze': scc_aug_catch_analyze_command,
    'synthetic-splits': synthetic_splits_command,
    'synthetic-features': synthetic_features_command,
    'synthetic-train': synthetic_train_command,
    'synthetic-eval': synthetic_eval_command,
    'synthetic-results': synthetic_results_command,
    'synthetic-compare': synthetic_compare_command,
    'synthetic-plot': synthetic_plot_command,
    'synthetic-cross': synthetic_cross_command,
    'synthetic-cross-compare': synthetic_cross_compare_command,
    'synthetic-cross-plot': synthetic_cross_plot_command,
    'hp-prepare': hp_prepare_command,
    'hp-configs': hp_configs_command,
    'hp-train': hp_train_command,
    'hp-analyze': hp_analyze_command,
    'scc-hp-prepare': scc_hp_prepare_command,
    'scc-hp-configs': scc_hp_configs_command,
    'scc-hp-train': scc_hp_train_command,
    'scc-hp-predict': scc_hp_predict_command,
    'scc-hp-analyze': scc_hp_analyze_command,
    'scc-hp-catch-predict': scc_hp_catch_predict_command,
    'scc-hp-catch-analyze': scc_hp_catch_analyze_command,
    'midog-hp-configs': midog_hp_configs_command,
    'midog-hp-train': midog_hp_train_command,
    'midog-hp-predict': midog_hp_predict_command,
    'midog-hp-analyze': midog_hp_analyze_command,
    'scc-reroll-splits': scc_reroll_splits_command,
    'scc-reroll-train': scc_reroll_train_command,
    'scc-reroll-predict': scc_reroll_predict_command,
    'scc-reroll-analyze': scc_reroll_analyze_command,
    'scc-reroll-catch-predict': scc_reroll_catch_predict_command,
    'scc-reroll-catch-analyze': scc_reroll_catch_analyze_command,
    'midog-reroll-splits': midog_reroll_splits_command,
    'midog-reroll-train': midog_reroll_train_command,
    'midog-reroll-predict': midog_reroll_predict_command,
    'midog-reroll-analyze': midog_reroll_analyze_command,
    'midog-va-prepare': midog_va_prepare_command,
    'midog-va-configs': midog_va_configs_command,
    'midog-va-train': midog_va_train_command,
    'midog-va-analyze': midog_va_analyze_command,
    'midog-ft-prepare': midog_ft_prepare_command,
    'midog-ft-base': midog_ft_base_command,
    'midog-ft-train': midog_ft_train_command,
    'midog-ft-analyze': midog_ft_analyze_command,
    'scc-va-prepare': scc_va_prepare_command,
    'scc-va-configs': scc_va_configs_command,
    'scc-va-train': scc_va_train_command,
    'scc-va-predict': scc_va_predict_command,
    'scc-va-analyze': scc_va_analyze_command,
    'scc-va-catch-predict': scc_va_catch_predict_command,
    'scc-va-catch-analyze': scc_va_catch_analyze_command,
    'scc-ft-prepare': scc_ft_prepare_command,
    'scc-ft-tiling': scc_ft_tiling_command,
    'scc-ft-train': scc_ft_train_command,
    'scc-ft-predict': scc_ft_predict_command,
    'scc-ft-analyze': scc_ft_analyze_command,
    'scc-ft-catch-predict': scc_ft_catch_predict_command,
    'scc-ft-catch-analyze': scc_ft_catch_analyze_command,
    'scc-catch-cohort': scc_catch_cohort_command,
    'scc-catch-predict': scc_catch_predict_command,
    'scc-catch-analyze': scc_catch_analyze_command,
    'scc-test-ci': scc_test_ci_command,
    'reroll-splits': reroll_splits_command,
    'reroll-train': reroll_train_command,
    'reroll-analyze': reroll_analyze_command,
    'va-prepare': va_prepare_command,
    'va-configs': va_configs_command,
    'va-train': va_train_command,
    'va-analyze': va_analyze_command,
    'ft-prepare': ft_prepare_command,
    'ft-train': ft_train_command,
    'ft-analyze': ft_analyze_command,
    'midog-thr-cohort': midog_thr_cohort_command,
    'midog-thr-predict': midog_thr_predict_command,
    'midog-thr-analyze': midog_thr_analyze_command,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Master Thesis CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
              python main.py info
              python main.py info --model baseline
              python main.py dataset-analysis
              python main.py dataset-analysis --cohort TCGA/NSCLC-Test
              python main.py annotation-filter --report-only
              python main.py annotation-filter --keep-category "Prior malignancy"
              python main.py subsample --cohort TCGA/RCC
              python main.py subsample --cohort TCGA/RCC --per-class 120 --out-cohort TCGA/RCC-bal
              python main.py splits
              python main.py splits --cohort TCGA/NSCLC-Test --folds 3 --test-fraction 0.25
              python main.py splits --split-by institution --seed 7
              python main.py splits --cohort CPTAC/NSCLC    # both collections; institution-wise is skipped
              python main.py splits --cohort CPTAC/CCRCC --label-by tissue --stratify-by tissue
              python main.py cptac-audit --cohorts CPTAC/NSCLC/LSCC,CPTAC/NSCLC/LUAD
              python main.py cptac-clinical --cohorts CPTAC/NSCLC/LSCC,CPTAC/NSCLC/LUAD
              python main.py cptac-prune --cohorts CPTAC/NSCLC/LSCC,CPTAC/NSCLC/LUAD --drop non-sm,normal
              python main.py cptac-clinical --cohorts CPTAC/NSCLC/LSCC,CPTAC/NSCLC/LUAD
              python main.py cptac-prune --cohorts CPTAC/NSCLC/LSCC --drop non-sm --apply
              python main.py probe --cohort CPTAC/NSCLC/LSCC
              python main.py probe --series data/CPTAC/NSCLC/LSCC/C3N-00169/1.2.3/SM_1.2.4
              python main.py tiling --cohort TCGA/NSCLC-Test
              python main.py tiling --cohort CPTAC/NSCLC/LSCC --tissue tumour
              python main.py tiling --cohort CPTAC/NSCLC/LSCC --tissue tumour --exclude-cases output/analysis/cptac/clinical_excluded.csv
              python main.py tiling --slide TCGA-98-8022 --force
              python main.py features
              python main.py features --cohort TCGA/NSCLC-Test --limit 2
              python main.py features --encoder resnet50_trunc --batch-size 512
              python main.py features --encoder uni --weights pytorch_model.bin
              python main.py features --encoder kimianet --weights KimiaNetPyTorchWeights.pth
              python main.py midog-tiling
              python main.py midog-tiling --scanner aperio_cs2 --patch-size 512
              python main.py midog-splits
              python main.py midog-splits --split-by scanner --held-out-scanner hamamatsu_s360
              python main.py scc-splits
              python main.py scc-splits --split-by scanner --held-out-scanner nz210
              python main.py scc-tiling
              python main.py scc-tiling --target-mpp 0.5 --patch-size 512 --stride 256
              python main.py scc-plan
              python main.py scc-plan --vram-target-gb 24
              python main.py scc-train --split sample-wise --fold 0
              python main.py scc-train --split scanner-wise --all-folds
              python main.py scc-predict --split sample-wise
              python main.py scc-predict --split sample-wise --cv-only
              python main.py midog-train --split case-wise --fold 0
              python main.py midog-train --split scanner-wise --all-folds
              python main.py train --split patient-wise --fold 0
              python main.py train --split tile-wise --all-folds
              python main.py train --cohort TCGA/RCC-101 --encoder uni --split patient-wise --all-folds
              python main.py train --resume checkpoints/mil_mlp_v1/TCGA/NSCLC/resnet50_trunc/patient-wise/fold0
              python main.py results
              python main.py midog-results
              python main.py midog-test --split case-wise
              python main.py midog-test --all-splits
              python main.py scc-results
              python main.py scc-results --class-logs logs
              python main.py results --cohort TCGA/RCC-101 --encoder uni
              python main.py test_eval --cohort TCGA/NSCLC --encoder uni --split patient-wise
              python main.py test_eval --cohort TCGA/NSCLC --encoder uni --all-splits
              python main.py compare
              python main.py compare --cohort TCGA/RCC-101 --encoders uni,kimianet
              python main.py compare --metric acc --metric auroc --metric f1 --metric balanced_acc
              python main.py compare --cohort NLST --test
              python main.py aug-splits --cohort TCGA/NSCLC --base-split institution-wise
              python main.py aug-features --cohort TCGA/NSCLC --base-split institution-wise --encoder uni
              python main.py aug-features --cohort CPTAC/NSCLC/LSCC --split-cohort CPTAC/NSCLC --base-split patient-wise --encoder uni
              python main.py aug-train --cohort TCGA/NSCLC --encoder uni --base-split institution-wise --all-folds
              python main.py aug-train --cohort TCGA/NSCLC --encoder uni --base-split institution-wise --aug stain --level 25 --all-folds
              python main.py aug-eval --cohort TCGA/NSCLC --encoder uni --base-split institution-wise
              python main.py aug-results --cohort TCGA/NSCLC --encoder uni --base-split institution-wise
              python main.py aug-compare --cohort TCGA/NSCLC --base-split institution-wise
              python main.py aug-plot --cohort TCGA/NSCLC --base-split institution-wise
              python main.py aug-cross --cohort TCGA/NSCLC --encoder uni --base-split institution-wise --target-cohort CPTAC/NSCLC --target-split patient-wise
              python main.py aug-cross-compare --cohort TCGA/NSCLC --base-split institution-wise --target-cohort CPTAC/NSCLC
              python main.py aug-cross-plot --cohort TCGA/NSCLC --base-split institution-wise --target-cohort CPTAC/NSCLC
              python main.py aug-ci --cohort TCGA/NSCLC --base-split institution-wise --encoders resnet50_trunc,uni --target-cohort CPTAC/NSCLC
              python main.py cross-eval --cohort TCGA/NSCLC --encoder uni --target-cohort CPTAC/NSCLC
              python main.py cross-results --cohort TCGA/NSCLC --target-cohort CPTAC/NSCLC
              python main.py mil-ci --cohort TCGA/NSCLC --encoders resnet50_trunc,uni --target-cohort CPTAC/NSCLC
              python main.py midog-aug-splits --base-split scanner-wise
              python main.py midog-aug-train --base-split scanner-wise --aug geom --level 25 --fold 0
              python main.py midog-aug-eval --base-split scanner-wise
              python main.py midog-aug-results --base-split scanner-wise
              python main.py midog-ext-tiling
              python main.py midog-ext-eval
              python main.py midog-aug-ext --base-split scanner-wise
              python main.py midog-test-ci
              python main.py midog-aug-test-ci --base-split scanner-wise
              python main.py scc-test-ci
              python main.py midog-thr-cohort --target-cohort MIDOGpp
              python main.py midog-thr-predict --split case-wise
              python main.py midog-thr-predict --split case-wise --target-cohort none
              python main.py midog-thr-analyze --split case-wise
              python main.py scc-aug-splits --base-split sample-wise --folds 3
              python main.py scc-aug-train --base-split sample-wise --folds 3 --aug stain --level 25 --fold 0
              python main.py scc-aug-predict --base-split sample-wise --folds 3
              python main.py scc-aug-results --base-split sample-wise --folds 3
              python main.py scc-aug-test-ci --base-split sample-wise --folds 3
              python main.py scc-aug-catch-predict --base-split sample-wise --folds 3 --level 25
              python main.py scc-aug-catch-analyze --base-split sample-wise --folds 3
              python main.py synthetic-splits --cohort TCGA/NSCLC --base-split institution-wise
              python main.py synthetic-features --cohort TCGA/NSCLC --base-split institution-wise --encoder uni
              python main.py synthetic-train --cohort TCGA/NSCLC --encoder uni --base-split institution-wise --aug synthetic --level 25 --all-folds
              python main.py synthetic-compare --cohort TCGA/NSCLC --base-split institution-wise
              python main.py synthetic-plot --cohort TCGA/NSCLC --base-split institution-wise
              python main.py synthetic-cross --cohort TCGA/NSCLC --encoder uni --base-split institution-wise --target-cohort CPTAC/NSCLC --target-split patient-wise
              python main.py synthetic-cross-compare --cohort TCGA/NSCLC --base-split institution-wise --target-cohort CPTAC/NSCLC
              python main.py synthetic-cross-plot --cohort TCGA/NSCLC --base-split institution-wise --target-cohort CPTAC/NSCLC
              python main.py hp-prepare --cohort TCGA/NSCLC --encoder uni --split patient-wise --target-cohort CPTAC/NSCLC
              python main.py hp-configs --plan random --n-configs 100
              python main.py hp-configs --plan sweep --hp lr,dropout
              python main.py hp-train --cohort TCGA/NSCLC --encoder uni --split patient-wise --hp-config 7 --hp-seed 0
              python main.py hp-analyze --cohort TCGA/NSCLC --encoder uni --split patient-wise --target-cohort CPTAC/NSCLC
              python main.py scc-hp-prepare --split sample-wise --folds 3
              python main.py scc-hp-configs --n-configs 20
              python main.py scc-hp-train --split sample-wise --folds 3 --hp-config 7 --fold 0
              python main.py scc-hp-predict --split sample-wise --folds 3
              python main.py scc-hp-analyze --split sample-wise --folds 3
              python main.py scc-hp-catch-predict --split sample-wise --folds 3
              python main.py scc-hp-catch-analyze --split sample-wise --folds 3
              python main.py midog-hp-configs --n-configs 20
              python main.py midog-hp-train --split case-wise --hp-config 7 --fold 0
              python main.py midog-hp-predict --split case-wise
              python main.py midog-hp-analyze --split case-wise
              python main.py reroll-splits --cohort CPTAC/NSCLC --encoder uni --split patient-wise --folds 3 --n-seeds 100 --target-cohort TCGA/NSCLC
              python main.py reroll-train --cohort CPTAC/NSCLC --encoder uni --split patient-wise --folds 3 --reroll-seed 7 --target-cohort TCGA/NSCLC
              python main.py reroll-analyze --cohort CPTAC/NSCLC --encoder uni --split patient-wise --folds 3 --target-cohort TCGA/NSCLC
              python main.py scc-reroll-splits --split sample-wise --folds 3 --n-seeds 10
              python main.py scc-reroll-train --split sample-wise --folds 3 --reroll-seed 7 --fold 0
              python main.py scc-reroll-predict --split sample-wise --folds 3
              python main.py scc-reroll-analyze --split sample-wise --folds 3
              python main.py scc-reroll-catch-predict --split sample-wise --folds 3
              python main.py scc-reroll-catch-analyze --split sample-wise --folds 3
              python main.py midog-reroll-splits --split scanner-wise --folds 3 --n-seeds 20
              python main.py midog-reroll-train --split scanner-wise --folds 3 --reroll-seed 7 --fold 0
              python main.py midog-reroll-predict --split scanner-wise --folds 3 --target-cohort MIDOG2021_TEST
              python main.py midog-reroll-analyze --split scanner-wise --folds 3 --target-cohort MIDOG2021_TEST
              python main.py va-prepare --cohort TCGA/NSCLC --encoder uni --split patient-wise --folds 3 --target-cohort CPTAC/NSCLC
              python main.py va-configs --cohort TCGA/NSCLC --encoder uni --split patient-wise --top 10
              python main.py va-train --cohort TCGA/NSCLC --encoder uni --split patient-wise --va-config 3 --va-seed 0 --target-cohort CPTAC/NSCLC
              python main.py va-analyze --cohort TCGA/NSCLC --encoder uni --split patient-wise --target-cohort CPTAC/NSCLC
              python main.py ft-prepare --cohort TCGA/NSCLC --encoder uni --split patient-wise --target-cohort CPTAC/NSCLC
              python main.py ft-train --cohort TCGA/NSCLC --encoder uni --split patient-wise --ft-seed 0
              python main.py ft-analyze --cohort TCGA/NSCLC --encoder uni --split patient-wise
              python main.py scc-va-prepare --split sample-wise --folds 3
              python main.py scc-va-configs --split sample-wise --folds 3 --top 9
              python main.py scc-va-train --split sample-wise --folds 3 --va-config 3 --fold 0
              python main.py scc-va-predict --split sample-wise --folds 3
              python main.py scc-va-analyze --split sample-wise --folds 3
              python main.py scc-va-catch-predict --split sample-wise --folds 3
              python main.py scc-va-catch-analyze --split sample-wise --folds 3
              python main.py midog-va-prepare --split scanner-wise --folds 3
              python main.py midog-va-configs --split scanner-wise --top 10
              python main.py midog-va-train --split scanner-wise --va-config 3 --va-seed 0 --target-cohort MIDOG2021_TEST
              python main.py midog-va-analyze --split scanner-wise --target-cohort MIDOG2021_TEST
              python main.py midog-ft-prepare --split scanner-wise --folds 3 --target-cohort MIDOG2021_TEST
              python main.py midog-ft-base --split scanner-wise --all-folds
              python main.py midog-ft-train --split scanner-wise --ft-origin external --ft-k 4 --ft-draw 0
              python main.py midog-ft-analyze --split scanner-wise
              python main.py scc-ft-prepare --split sample-wise --folds 3
              python main.py scc-ft-tiling --split sample-wise --folds 3
              python main.py scc-ft-train --split sample-wise --folds 3 --ft-origin train --ft-k 4 --fold 0
              python main.py scc-ft-predict --split sample-wise --folds 3
              python main.py scc-ft-analyze --split sample-wise --folds 3
              python main.py scc-ft-catch-predict --split sample-wise --folds 3
              python main.py scc-ft-catch-analyze --split sample-wise --folds 3
        """
    )

    parser.add_argument('command', choices=sorted(COMMANDS), help='Command to run')
    parser.add_argument('--model', type=str, default=None, help='Model configuration block to activate')
    parser.add_argument('--dataset-path', type=str, default=None, help='Override dataset path')
    parser.add_argument('--output-path', type=str, default=None, help='Override output directory')
    parser.add_argument('--cohort', type=str, default=None,
                        help='Cohort directory relative to the dataset root (default from config.yaml: dataset.cohort)')

    annotations = parser.add_argument_group('annotation-filter')
    annotations.add_argument('--source', type=str, default='uncleaned',
                             help='Subdirectory holding the pristine GDC export')
    annotations.add_argument('--out-dir', type=str, default=None,
                             help='Where the filtered cohort goes (default: the cohort directory)')
    annotations.add_argument('--report-only', action='store_true',
                             help='Write only the annotation CSVs, leave the cohort untouched')
    annotations.add_argument('--keep-category', action='append', default=[], metavar='CATEGORY',
                             help='Do not exclude cases whose only annotations are this category (repeatable, exact match)')

    subsample = parser.add_argument_group('subsample')
    subsample.add_argument('--out-cohort', type=str, default=None,
                           help='Cohort directory for the subset, relative to the dataset root (default: <cohort>-<per-class>)')
    subsample.add_argument('--per-class', type=int, default=None,
                           help='Patients to keep per class (default: the size of the smallest class)')

    splits = parser.add_argument_group('splits')
    splits.add_argument('--split-by', type=str, default=None,
                        choices=['tile', 'slide', 'patient', 'institution', 'sample',
                                 'case', 'scanner'],
                        help='Build only the configured experiment using this unit '
                             '(tile/case/scanner belong to midog-splits; tile/slide/sample/scanner to scc-splits)')
    splits.add_argument('--folds', type=int, default=None,
                        help='Override splits.k_folds (reroll-*: folds per fold-assignment seed, default 3; va-prepare: re-deal the dev '
                             'slides of --split into this many folds inside val_absorb/, default 3; '
                             'scc-aug-*: deal the dev slides of --base-split into this many folds inside aug_leakage/, '
                             'the clean split stays as it is)')
    splits.add_argument('--seed', type=int, default=None,
                        help='Override splits.seed (the held-out test set is unaffected)')
    splits.add_argument('--test-fraction', type=float, default=None,
                        help='Override splits.test_fraction. The test set is carved into round(1/fraction) buckets, '
                             'so a small cohort needs a larger fraction: 0.25 asks for 4 groups, 0.2 asks for 5')
    splits.add_argument('--label-by', type=str, default=None, metavar='FIELD',
                        help="Slide field the class label is read from (default from config.yaml: "
                             "splits.label_by, normally 'project_id'). Use 'tissue' for a "
                             "tumour-vs-normal task inside a single DICOM collection")
    splits.add_argument('--stratify-by', type=str, default=None, metavar='FIELD',
                        help='Slide field the folds are balanced on (default from config.yaml: '
                             'splits.stratify_by). Normally the same field as --label-by')
    splits.add_argument('--splits-dir', type=str, default=None,
                        help='Where the split files go (default from config.yaml: output.splits)')

    tiling = parser.add_argument_group('tiling / features')
    tiling.add_argument('--limit', type=int, default=None, help='Process only the first N slides of the cohort')
    tiling.add_argument('--slide', action='append', default=[], metavar='SUBSTRING',
                        help='Process only slides whose file name contains this (repeatable)')
    tiling.add_argument('--force', action='store_true', help='Redo slides that already have an output file')
    tiling.add_argument('--patches-dir', type=str, default=None,
                        help='Where coords h5 files live (default: <cache_dir>/patches/<cohort>)')
    tiling.add_argument('--exclude-cases', type=str, default=None, metavar='CSV',
                        help='Skip every slide of the cases listed in this file, '
                             'normally the clinical_excluded.csv written by cptac-clinical')
    tiling.add_argument('--tissue', type=str, default=None,
                        choices=['tumour', 'normal', 'unknown'],
                        help='Keep only slides the DICOM header calls this tissue '
                             '(DICOM cohorts only; default from config.yaml: '
                             'preprocessing.tiling.tissue). Non-SM series are always '
                             'dropped, so radiology never reaches the tiler')
    tiling.add_argument('--specimen', type=str, default=None,
                        choices=['ffpe', 'frozen', 'ambiguous', 'unknown'],
                        help='Keep only slides whose DICOM header reports this preparation '
                             '(DICOM cohorts only; default from config.yaml: '
                             'preprocessing.tiling.specimen)')

    audit = parser.add_argument_group('cptac-audit')
    audit.add_argument('--cohorts', action='append', default=[], metavar='NAMES',
                       help='Cohorts to audit, comma separated or repeated '
                            '(default: the single --cohort)')

    clinical = parser.add_argument_group('cptac-clinical')
    clinical.add_argument('--refresh', action='store_true',
                          help='Re-query the PDC instead of reading the cached case records')

    prune = parser.add_argument_group('cptac-prune')
    prune.add_argument('--drop', action='append', default=[], metavar='CATEGORIES',
                       help='What to delete, comma separated or repeated: '
                            'clinical (every slide of a case cptac-clinical '
                            'rejected), non-sm (radiology and annotation series), '
                            'normal (normal tissue slides), unknown (no tissue '
                            'type in the header)')
    prune.add_argument('--apply', action='store_true',
                       help='Actually delete. Without it the run is a dry run that '
                            'only prints the plan and writes the manifest')

    probe = parser.add_argument_group('probe')
    probe.add_argument('--series', type=str, default=None,
                       help='Probe this DICOM series directory instead of picking from a cohort')

    features = parser.add_argument_group('features')
    features.add_argument('--encoder', type=str, default=None,
                          choices=['resnet50', 'resnet50_trunc', 'uni', 'kimianet'],
                          help='Override preprocessing.features.encoder'
                          )
    features.add_argument('--weights', type=str, default=None,
                          help='Override preprocessing.features.weights: a torchvision weights '
                               'enum member (resnet50*) or a checkpoint path / file name in the '
                               'weights dir (uni, kimianet). Omit to use the encoder default')
    features.add_argument('--input-size', type=int, default=None, help='Override preprocessing.features.input_size')
    features.add_argument('--dtype', type=str, default=None, choices=['float32', 'float16'],
                          help='Override preprocessing.features.dtype')
    features.add_argument('--batch-size', type=int, default=None, help='Override preprocessing.features.batch_size')
    features.add_argument('--num-workers', type=int, default=None, help='Override preprocessing.features.num_workers')
    features.add_argument('--device', type=str, default=None,
                          help='Override preprocessing.features.device (falls back to cpu if CUDA is absent)')
    features.add_argument('--features-dir', type=str, default=None,
                          help='Where feature h5 files go (default: <cache_dir>/features/<cohort>/<encoder>)')

    training = parser.add_argument_group('train')
    training.add_argument('--split', type=str, default=None,
                          choices=['tile-wise', 'slide-wise', 'patient-wise', 'institution-wise',
                                   'sample-wise', 'case-wise', 'scanner-wise'],
                          help='Which rung of the leakage ladder to train on (default from config.yaml: '
                               'mil.split, midog.detector.split for midog-train, which uses '
                               'tile-wise / case-wise / scanner-wise, or scc.segmenter.split for '
                               'scc-train, which uses tile-wise / slide-wise / sample-wise / scanner-wise)')
    training.add_argument('--fold', type=int, default=0, help='Cross-validation fold to train (default: 0)')
    training.add_argument('--all-folds', action='store_true', help='Train every fold in sequence instead of one')
    training.add_argument('--all-splits', action='store_true',
                          help='test_eval / midog-test: evaluate every split with trained checkpoints instead of one')
    training.add_argument('--resume', type=str, default=None, help='Checkpoint file or run directory to resume from')
    training.add_argument('--checkpoints', type=str, default=None,
                          help='Checkpoint root to read results from (default from config.yaml). Runs live under <root>/<model-name>/<cohort>/<encoder>/<split>/fold<k>')
    training.add_argument('--no-pooled', action='store_true', help='Read whole bags instead of the cached mean vectors')

    augmented = parser.add_argument_group(
        'aug-* / synthetic-* (splits, features, train, eval, results, compare, plot)',
        'Augmented (aug-*) or synthetic (synthetic-*, SMOTE-style k-NN interpolation) copies in dev: every write goes under an '
        'aug_leakage/ or synthetic_leakage/ folder of data_splits, preprocessed, checkpoints and output, and existing '
        'files are never overwritten')
    augmented.add_argument('--base-split', type=str, default=None,
                           help='Clean split whose test slides are copied into dev, read-only from the regular splits dir '
                                '(institution-wise for TCGA, patient-wise for CPTAC, scanner-wise for midog-aug-*, sample-wise for scc-aug-*)')
    augmented.add_argument('--aug', action='append', default=[], metavar='NAMES',
                           help='Conditions, comma separated or repeated. aug-* / midog-aug-* / scc-aug-*: identity, geom, stain, strong '
                                '(aug-features encodes geom, stain, strong); synthetic-*: synthetic, synthetic_test, '
                                'synthetic_test_dev, synthetic_dev '
                                '(default: all of the command family)')
    augmented.add_argument('--level', action='append', type=int, default=[], metavar='PERCENT',
                           help='Share of test slides copied into dev in percent, repeatable (default: 0 5 10 25 50 75 100)')
    augmented.add_argument('--aug-seed', type=int, default=None,
                           help='Seed of the copied-slide order, the per-tile augmentation draws and the synthetic '
                                'neighbour/lambda draws (default: 42)')
    augmented.add_argument('--split-cohort', type=str, default=None,
                           help='aug-features: cohort the base split was built for, when features are encoded '
                                'per collection (e.g. --cohort CPTAC/NSCLC/LSCC --split-cohort CPTAC/NSCLC)')
    augmented.add_argument('--target-cohort', type=str, default=None,
                           help='aug-cross / synthetic-cross / cross-eval / hp-* / reroll-*: cohort the --cohort models '
                                'are run on, e.g. CPTAC/NSCLC. midog-ext-* / midog-aug-ext / midog-hp-* / midog-reroll-* / midog-va-*: external MIDOG '
                                'test set (default for midog-ext-* and midog-aug-ext: midog.external.cohort, '
                                'MIDOG2021_TEST; midog-hp-* / midog-reroll-* / midog-va-*: none unless given)')
    augmented.add_argument('--target-split', type=str, default=None,
                           help='aug-cross / synthetic-cross: base split of --target-cohort whose bags make up the whole cohort '
                                'and whose test set is reported alongside (institution-wise for TCGA, '
                                'patient-wise for CPTAC). cross-eval: split of '
                                '--target-cohort whose bags make up the whole cohort and whose test set is reported '
                                'alongside (default: patient-wise)')

    hp = parser.add_argument_group(
        'hp-* (prepare, configs, train, analyze)',
        'Hyperparameter tuning on the test set: random or one-at-a-time configs picked on validation vs on half of the '
        'test set, scored on the other half. Every write goes under an hp_leakage/ folder of data_splits, '
        'preprocessed, checkpoints and output; --target-cohort / --target-split add the other cohort as a third score')
    hp.add_argument('--plan', type=str, default='random', choices=['random', 'sweep'],
                    help='random: N configs drawn over all hyperparameters at once; sweep: config.yaml defaults with '
                         'one hyperparameter changed at a time (default: random)')
    hp.add_argument('--n-configs', type=int, default=None,
                    help='hp-configs --plan random: configs to draw (default: 100). scc-hp-configs: nnU-Net configs, '
                         'config 0 is the config.yaml default and the rest are random draws (default: 20). '
                         'midog-hp-configs: the same for the MIDOG RetinaNet (default: 20)')
    hp.add_argument('--config-seed', type=int, default=0,
                    help='hp-configs --plan random: seed of the config draws, separate from the training seeds (default: 0)')
    hp.add_argument('--hp', action='append', default=[], metavar='NAMES',
                    help='hp-configs --plan sweep: hyperparameters to sweep, comma separated or repeated (default: all '
                         'of lr, weight_decay, optimizer, batch_size, patience, scheduler, hidden_dims, dropout, layer_norm)')
    hp.add_argument('--hp-config', action='append', type=int, default=[], metavar='ID',
                    help='hp-train / scc-hp-train / scc-hp-predict: config id, repeatable (default: every config). '
                         'scc-hp-* is the same study on the CanineSCC nnU-Net: the plan is fixed, only training '
                         'settings vary, --split is the clean base split re-dealt into --folds folds (default 3). '
                         'midog-hp-* is the same study on the MIDOG RetinaNet: the clean --split (default case-wise) '
                         'is read as it is, configs are scored by fold-mean F1 at the validation threshold and by AP; '
                         '--target-cohort MIDOG2021_TEST adds the external set (run midog-ext-tiling once first)')
    hp.add_argument('--hp-seed', action='append', type=int, default=[], metavar='SEED',
                    help='hp-train: training seed (init, dropout masks, batch order), repeatable (default: 0)')
    hp.add_argument('--resamples', type=int, default=1000,
                    help='hp-analyze: random subsets of N configs per point of the selection curve; mil-ci / aug-ci / midog-ext-eval / midog-aug-ext / midog-*test-ci / scc-test-ci / scc-aug-test-ci / scc-*catch-analyze: bootstrap resamples (default: 1000)')

    reroll = parser.add_argument_group(
        'reroll-* (splits, train, analyze)',
        'Re-rolled validation folds: the dev slides of a clean --split are dealt into --folds folds once per seed, the '
        'same config is trained per seed, and the seed with the best cross-validation score is compared with the rest '
        'on the untouched test set (best of N, Spearman of CV vs test). --target-cohort / --target-split add an '
        'external cohort that every seed is scored on as well. Every write goes under a reroll_leakage/ folder of '
        'data_splits, preprocessed, checkpoints and output; one pooled cache is shared by all seeds')
    reroll.add_argument('--n-seeds', type=int, default=None,
                        help='reroll-splits / reroll-train: fold-assignment seeds 0..N-1 (default: 100). scc-reroll-*: '
                             'the same study on the CanineSCC nnU-Net with the config.yaml settings (default: 10). '
                             'midog-reroll-*: on the MIDOG RetinaNet, base --split scanner-wise (default: 20)')
    reroll.add_argument('--reroll-seed', action='append', type=int, default=[], metavar='SEED',
                        help='reroll-train / scc-reroll-* / midog-reroll-*: fold-assignment seed, repeatable '
                             '(default: every seed below --n-seeds)')
    reroll.add_argument('--train-seed', type=int, default=0,
                        help='reroll-train: training seed (init, dropout masks, batch order) kept fixed across the '
                             'fold-assignment seeds, so only the folds change (default: 0)')

    absorb = parser.add_argument_group(
        'va-* (prepare, configs, train, analyze)',
        'Validation absorption: configs are picked on validation (clean), then val is merged into train and the model '
        'is refit either honestly (no early stopping, epoch count taken from the clean folds, final checkpoint) or '
        'leakily (early stopping and checkpoint selection still on the absorbed val). The pool is the config.yaml '
        'default plus the --top configs of the hp_leakage study by validation AUROC. Every write goes under a '
        'val_absorb/ folder of data_splits, preprocessed, checkpoints and output; the base split is re-dealt into '
        '--folds folds (default 3) on va-prepare; --target-cohort / --target-split add an external cohort')
    absorb.add_argument('--top', type=int, default=None,
                        help='va-configs: hp_leakage configs with the best mean validation AUROC to pool (default: 10). '
                             'scc-va-configs: best scc-hp configs by validation Dice next to the default (default: 9, '
                             'a pool of 10). midog-va-configs: best midog-hp configs by validation F1 next to the '
                             'default (default: 10, a pool of 11)')
    absorb.add_argument('--va-config', action='append', type=int, default=[], metavar='ID',
                        help='va-train / scc-va-train / scc-va-predict: pool config id, repeatable (default: every '
                             'config of the pool). scc-va-* is the same study on the CanineSCC nnU-Net: clean is read '
                             'from the scc-hp runs, one train+val run per fold gives leaky (checkpoint picked on the '
                             'absorbed val) and refit (final checkpoint). midog-va-* is the same study on the MIDOG '
                             'RetinaNet, base --split scanner-wise, with all three conditions trained as in va-train')
    absorb.add_argument('--va-seed', action='append', type=int, default=[], metavar='SEED',
                        help='va-train / midog-va-train: training seed, repeatable (default: 0)')
    absorb.add_argument('--condition', action='append', default=[], choices=['clean', 'leaky', 'refit'],
                        help='va-train / midog-va-train: condition to train, repeatable (default: clean, leaky, then refit; the refit '
                             'needs the clean folds of the same config and seed)')

    finetune = parser.add_argument_group(
        'ft-* (prepare, train, analyze)',
        'Joint training against fine-tuning: the same set of slides reaches a model either inside its training '
        'data or in a few fine-tuning epochs afterwards. ft-prepare draws the slide sets, every slide of a few '
        'patients, once from the training part of each fold and once from the external cohort (--target-cohort); '
        'ft-train trains the base folds on the full training data plus, per slide set, one model without the '
        'training slides and one with the external slides added, fine-tunes the model that has not seen the set, '
        'and scores everything on validation, test and the external cohort; ft-analyze compares the two ways, '
        'with external slide sets left out of the external score. Every write goes under a finetune_leakage/ '
        'folder of data_splits, preprocessed, checkpoints and output')
    finetune.add_argument('--ft-k', action='append', type=int, default=[], metavar='K',
                          help='ft-prepare: patients per class in one slide set, repeatable (default: 5, 10, 20). '
                               'scc-ft-train: only the slide sets of this size, repeatable (default: every size '
                               'of the plan: 2, 4, 8 CanineSCC samples and 5, 10, 20 CATCH patients). '
                               'midog-ft-*: cases per scanner (default: 2, 4, 8)')
    finetune.add_argument('--ft-origin', choices=['train', 'catch', 'external'], default=None,
                          help='scc-ft-train: only slide sets from the training fold or from CATCH (default: both). '
                               'midog-ft-train: only sets from the training fold or from the external cohort')
    finetune.add_argument('--ft-run', action='append', type=str, default=[], metavar='LABEL',
                          help='scc-ft-predict / scc-ft-catch-predict: only this run, repeatable, e.g. base or '
                               'catch_k05_tune (default: every run of the plan)')
    finetune.add_argument('--ft-draw', action='append', type=int, default=[], metavar='ID',
                          help='midog-ft-train: only this draw of the plan, repeatable (default: every draw)')
    finetune.add_argument('--ft-draws', type=int, default=None, metavar='N',
                          help='ft-prepare: slide sets drawn per K from the training folds and from the external '
                               'cohort, each one costs a full training per fold and seed (default: 10; midog-ft: 5)')
    finetune.add_argument('--ft-lr-scale', type=float, default=None, metavar='F',
                          help='ft-prepare / scc-ft-prepare: fine-tuning learning rate as a factor of the base one (default: 0.1)')
    finetune.add_argument('--ft-epochs', type=int, default=None, metavar='N',
                          help='ft-prepare / scc-ft-prepare: fine-tuning epochs, no early stopping (default: 10; scc-ft: 50)')
    finetune.add_argument('--ft-seed', action='append', type=int, default=[], metavar='SEED',
                          help='ft-train: training seed of every model, repeatable (default: 0)')

    compare = parser.add_argument_group('compare')
    compare.add_argument('--encoders', action='append', default=[], metavar='NAMES',
                         help='Encoder columns of the comparison table, comma separated or repeated (default: every encoder with runs under the cohort)')
    compare.add_argument('--metric', action='append', default=[], metavar='NAME',
                         choices=['auroc', 'balanced_acc', 'acc', 'f1', 'loss'],
                         help='Metrics per encoder, repeatable and ordered (default: acc, auroc, f1)')
    compare.add_argument('--digits', type=int, default=4, help='Decimals shown for mean and sd (default: 4)')
    compare.add_argument('--test', action='store_true',
                         help='Tabulate the test_eval results (<model>_test_<split>.csv, mean and sd over folds, '
                              'ensemble row ignored) instead of validation; writes <model>_test_comparison.*')

    scc = parser.add_argument_group('scc-tiling / scc-train')
    scc.add_argument('--target-mpp', type=float, default=None,
                     help='Override scc.tiling.target_mpp: every scanner is resampled onto '
                          'this resolution before tiling')
    scc.add_argument('--sample', action='append', default=[], metavar='ID',
                     help='Tile only this CanineSCC sample, e.g. scc_01 (repeatable)')
    scc.add_argument('--tiles-dir', type=Path, default=None,
                     help='Override where tiles and cached slide images live')
    scc.add_argument('--catch-dir', type=Path, default=None,
                     help='scc-catch-*: folder holding the CATCH slides (DICOM SM_<uid> folders or TIFFs named '
                          'with the series UID; default: <dataset root>/CATCH)')
    scc.add_argument('--max-tiles', type=int, default=None,
                     help='scc-catch-predict / scc-aug-catch-predict: tiles drawn per CATCH slide (default: 200)')

    midog = parser.add_argument_group('midog-tiling / midog-splits / scc-splits')
    midog.add_argument('--patch-size', type=int, default=None, help='Override midog.tiling.patch_size')
    midog.add_argument('--stride', type=int, default=None,
                       help='Override midog.tiling.stride (default: the patch size, so patches do not overlap)')
    midog.add_argument('--min-box-visibility', type=float, default=None,
                       help='Override midog.tiling.min_box_visibility: how much of a border-cut box must survive')
    midog.add_argument('--scanner', action='append', default=[], metavar='KEY',
                       help='Restrict to this scanner (repeatable); midog: hamamatsu_xr, hamamatsu_s360, aperio_cs2 - scc: cs2, p1000, nz20, nz210, gt450')
    midog.add_argument('--case', action='append', type=int, default=[], metavar='ID',
                       help='Tile only this MIDOG case number (repeatable)')
    midog.add_argument('--held-out-scanner', type=str, default=None,
                       help='Override the test domain of the scanner-wise split (default from config.yaml)')

    midog.add_argument('--negative-ratio', type=float, default=None,
                       help='Override midog.detector.data.negative_ratio: empty patches drawn per positive one')

    nnunet = parser.add_argument_group('scc-plan / scc-predict')
    nnunet.add_argument('--vram-target-gb', type=float, default=None, metavar='GB',
                        help='Override scc_unet.planner.vram_target_gb. nnU-Net sizes the '
                             'patch and batch against this budget; 8 is the reference value '
                             'its published configurations were calibrated on')
    nnunet.add_argument('--patch-size-override', type=int, nargs=2, default=None,
                        metavar=('H', 'W'),
                        help='Pin the patch size and let the planner derive the topology '
                             'around it, instead of solving for the patch too')
    nnunet.add_argument('--skip-intensities', action='store_true',
                        help='Skip the foreground intensity sample when fingerprinting. '
                             'Faster, and harmless on this cohort: the z-score scheme it '
                             'lands on normalises each case against itself')
    nnunet.add_argument('--reuse', action='store_true',
                        help='scc-plan: reuse an existing plan instead of recomputing it')
    nnunet.add_argument('--replan', action='store_true',
                        help='scc-train: discard the cached plan and fingerprint again')
    nnunet.add_argument('--cv-only', action='store_true',
                        help='scc-predict: stop after cross-validation and postprocessing '
                             'selection, without touching the test split')
    nnunet.add_argument('--recross', action='store_true',
                        help='scc-predict: redo cross-validation even if a postprocessing '
                             'decision is already stored')
    nnunet.add_argument('--no-postprocessing', action='store_true',
                        help='scc-predict: report the ensemble without connected-component '
                             'postprocessing')
    nnunet.add_argument('--no-tta', action='store_true',
                        help='scc-predict: disable mirror test-time augmentation (4x faster, '
                             'and no longer the nnU-Net result)')
    nnunet.add_argument('--no-gaussian', action='store_true',
                        help='scc-predict: weight sliding windows uniformly instead of by a '
                             'Gaussian')
    nnunet.add_argument('--tile-step-size', type=float, default=None, metavar='F',
                        help='Override scc_unet.inference.tile_step_size; 0.5 means windows '
                             'overlap by half a patch')

    scc_results = parser.add_argument_group('scc-results')
    scc_results.add_argument('--class-logs', type=str, default=None, metavar='DIR',
                             help='Directory of training stdout logs (the slurm .out files) to '
                                  'read per-class dice from. Only runs older than the per-class '
                                  'history keys need it; each log names its own run through its '
                                  'checkpoint dir')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.dataset_path:
        config.dataset_root = args.dataset_path
    if args.output_path:
        config.output_dir = args.output_path

    command_func = COMMANDS.get(args.command)
    if not command_func:
        parser.print_help()
        sys.exit(1)

    try:
        command_func(args)
    except KeyboardInterrupt:
        logger.print("\n\nOperation cancelled by user.")
        sys.exit(1)
    except Exception as e:
        logger.print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
