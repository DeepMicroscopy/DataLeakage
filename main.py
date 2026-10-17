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
    from training import train_scc_segmenter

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

    # Fingerprint and plan once, then train every fold against the same plan --
    # an ensemble whose members differ in architecture is not an nnU-Net ensemble.
    from training.unet.trainer import build_plan, planner_config
    # --batch-size must reach the planner: the plan owns the batch size, so a spec
    # override would be silently discarded by spec.with_plan().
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
            resume_from=getattr(args, 'resume', None),
            split=spec.split,
            fold=fold,
            spec=spec,
            plan=plan,
        )


def scc_plan_command(args):
    """Fingerprint the tiles and solve for the nnU-Net configuration."""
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
    """Cross-validate, choose postprocessing, then run the fold ensemble on test."""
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

    spec = SegmentationSpec.from_config(split=args.split, num_workers=args.num_workers,
                                        tiles_root=args.tiles_dir)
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
            postprocessing, _ = cross_validate(spec, plan, tcfg['model_name'],
                                               k_folds=k_folds, settings=settings)
            save_postprocessing(postprocessing, tcfg['model_name'], spec.cohort, spec.split)

    if not args.cv_only:
        predict_test(spec, plan, tcfg['model_name'], k_folds=k_folds,
                     postprocessing=postprocessing, settings=settings)


def train_command(args):
    from training import train_mil_mlp

    model_name = getattr(args, 'model', None) or 'mil_mlp'
    config.set_active_model(model_name)
    logger.info(f"Using model configuration: {model_name}")

    if args.all_folds and args.resume:
        raise ValueError('--all-folds cannot be combined with --resume. Resume one fold at a time')

    tcfg = config.training_config
    folds = range(config.get('splits.k_folds', 5)) if args.all_folds else [args.fold]

    for fold in folds:
        train_mil_mlp(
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
            resume_from=getattr(args, 'resume', None),
            split=args.split,
            fold=fold,
            cohort=getattr(args, 'cohort', None),
            encoder=getattr(args, 'encoder', None),
            pooled=not args.no_pooled,
        )


def midog_train_command(args):
    from data.pipelines.midog import DetectionSpec
    from training import train_midog_detector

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
            resume_from=getattr(args, 'resume', None),
            fold=fold,
            spec=spec,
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
    splits.add_argument('--folds', type=int, default=None, help='Override splits.k_folds')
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
