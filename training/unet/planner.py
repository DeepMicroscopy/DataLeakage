from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch
from nnunetv2.experiment_planning.experiment_planners.network_topology import get_pool_and_conv_props

from preprocessing.scc.fingerprint import DatasetFingerprint
from training.unet.model import PlainConvUNet, UNetPlan
from utils.logger import logger

MIN_FEATURE_MAP_SIZE = 4
MAX_NUM_POOL = 999999
UNET_BASE_NUM_FEATURES = 32
UNET_MAX_FEATURES_2D = 512
UNET_REFERENCE_VAL_2D = 85_000_000
UNET_REFERENCE_VAL_CORRESP_GB = 8.0
UNET_REFERENCE_VAL_CORRESP_BS_2D = 12
UNET_BLOCKS_PER_STAGE_ENCODER = (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
UNET_BLOCKS_PER_STAGE_DECODER = (2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2)
UNET_MIN_BATCH_SIZE = 2
MAX_DATASET_COVERED = 0.05
INITIAL_PATCH_AREA_2D = 2048 ** 2


@dataclass(frozen=True)
class PlannerConfig:
    vram_target_gb: float = UNET_REFERENCE_VAL_CORRESP_GB
    base_num_features: int = UNET_BASE_NUM_FEATURES
    max_features: int = UNET_MAX_FEATURES_2D
    min_feature_map_size: int = MIN_FEATURE_MAP_SIZE
    min_batch_size: int = UNET_MIN_BATCH_SIZE
    max_dataset_covered: float = MAX_DATASET_COVERED
    deep_supervision: bool = True
    dropout: float = 0.0
    batch_size_override: int = 0
    patch_size_override: Tuple[int, ...] = ()

    def __post_init__(self):
        if self.vram_target_gb <= 0:
            raise ValueError(f'vram_target_gb must be > 0, got {self.vram_target_gb}')
        if self.base_num_features < 1:
            raise ValueError(f'base_num_features must be >= 1, got {self.base_num_features}')
        if self.max_features < self.base_num_features:
            raise ValueError(
                f'max_features ({self.max_features}) must be >= base_num_features ({self.base_num_features})'
            )
        if not 0 < self.max_dataset_covered <= 1:
            raise ValueError(f'max_dataset_covered must be in (0, 1], got {self.max_dataset_covered}')
        if self.batch_size_override < 0:
            raise ValueError('batch_size_override must be >= 0 (0 means "let the planner decide")')


def features_per_stage(num_stages: int, base: int, maximum: int) -> Tuple[int, ...]:
    return tuple(min(maximum, base * 2 ** stage) for stage in range(num_stages))


def estimate_vram(plan: UNetPlan) -> int:
    measured = plan if not plan.deep_supervision else UNetPlan(**{**plan.to_dict(), 'deep_supervision': False})
    with torch.device('meta'):
        network = PlainConvUNet(measured, init_weights=False)
    return int(network.compute_conv_feature_map_size(measured.patch_size))


def _draft_plan(
        spacing: Sequence[float],
        patch_size: Sequence[int],
        strides: Sequence[Sequence[int]],
        kernel_sizes: Sequence[Sequence[int]],
        num_pool_per_axis: Sequence[int],
        fingerprint: DatasetFingerprint,
        settings: PlannerConfig,
        batch_size: int = 1,
) -> UNetPlan:
    num_stages = len(strides)
    return UNetPlan(
        num_classes=fingerprint.num_classes,
        in_channels=fingerprint.num_channels,
        patch_size=tuple(int(size) for size in patch_size),
        batch_size=batch_size,
        spacing=tuple(float(value) for value in spacing),
        features_per_stage=features_per_stage(num_stages, settings.base_num_features, settings.max_features),
        kernel_sizes=tuple(tuple(int(v) for v in kernel) for kernel in kernel_sizes),
        strides=tuple(tuple(int(v) for v in stride) for stride in strides),
        n_conv_per_stage=tuple(UNET_BLOCKS_PER_STAGE_ENCODER[:num_stages]),
        n_conv_per_stage_decoder=tuple(UNET_BLOCKS_PER_STAGE_DECODER[:num_stages - 1]),
        num_pool_per_axis=tuple(int(v) for v in num_pool_per_axis),
        deep_supervision=settings.deep_supervision,
        dropout=settings.dropout,
    )


def plan_experiment(
        fingerprint: DatasetFingerprint,
        settings: PlannerConfig = PlannerConfig()
) -> UNetPlan:
    spacing = fingerprint.median_spacing
    median_shape = fingerprint.median_shape
    if any(value <= 0 for value in spacing):
        raise ValueError(f'Spacing must be > 0 on every axis, got {spacing}')

    reference = (UNET_REFERENCE_VAL_2D * (settings.vram_target_gb / UNET_REFERENCE_VAL_CORRESP_GB))

    if settings.patch_size_override:
        initial_patch_size = np.array([int(v) for v in settings.patch_size_override])
        if len(initial_patch_size) != len(spacing):
            raise ValueError(f'patch_size_override needs {len(spacing)} axes, got {len(initial_patch_size)}')
    else:
        inverse = 1 / np.array(spacing)
        scale = (INITIAL_PATCH_AREA_2D / np.prod(inverse)) ** (1 / len(spacing))
        initial_patch_size = np.array([round(value) for value in inverse * scale])
        initial_patch_size = np.array([
            min(planned, actual)
            for planned, actual in zip(initial_patch_size, median_shape)
        ])

    num_pool_per_axis, strides, kernel_sizes, patch_size, divisor = \
        get_pool_and_conv_props(
            spacing,
            initial_patch_size,
            settings.min_feature_map_size,
            MAX_NUM_POOL
        )

    plan = _draft_plan(spacing, patch_size, strides, kernel_sizes, num_pool_per_axis, fingerprint, settings)
    estimate = estimate_vram(plan)

    shrinks = 0
    while (
            estimate / UNET_REFERENCE_VAL_CORRESP_BS_2D * settings.min_batch_size) > reference and not settings.patch_size_override:
        ratios = [size / shape for size, shape in zip(patch_size, median_shape)]
        axis = int(np.argsort(ratios)[-1])

        probe = list(patch_size)
        probe[axis] -= int(divisor[axis])
        if probe[axis] < settings.min_feature_map_size:
            raise ValueError(
                f'Cannot fit a plan for spacing {spacing} and median shape '
                f'{median_shape} inside {settings.vram_target_gb} GB.')
        *_, probe_divisor = get_pool_and_conv_props(spacing, probe, settings.min_feature_map_size, MAX_NUM_POOL)
        patch_size = list(patch_size)
        patch_size[axis] -= int(probe_divisor[axis])

        num_pool_per_axis, strides, kernel_sizes, patch_size, divisor = \
            get_pool_and_conv_props(spacing, patch_size, settings.min_feature_map_size, MAX_NUM_POOL)
        plan = _draft_plan(spacing, patch_size, strides, kernel_sizes, num_pool_per_axis, fingerprint, settings)
        estimate = estimate_vram(plan)
        shrinks += 1

    covered = round(
        fingerprint.approximate_n_voxels_dataset * settings.max_dataset_covered
        / float(np.prod(patch_size, dtype=np.float64))
    )
    planned_batch_size = max(
        min(round((reference / estimate) * UNET_REFERENCE_VAL_CORRESP_BS_2D), covered),
        settings.min_batch_size
    )
    batch_size = settings.batch_size_override or planned_batch_size

    plan = _draft_plan(
        spacing, patch_size,
        strides, kernel_sizes,
        num_pool_per_axis, fingerprint,
        settings, batch_size=batch_size
    )
    plan = UNetPlan(
        **{
            **plan.to_dict(),
            'vram_estimate': int(estimate),
            'vram_reference': int(reference)
        }
    )

    logger.info(f'Planned in {shrinks} shrink step(s): {plan.describe()}')
    logger.info(f'Topology: {plan.describe_topology()}')

    logger.info(f'Feature maps: {estimate:,} per sample | reference {reference:,.0f} '
                f'at {settings.vram_target_gb:g} GB over {UNET_REFERENCE_VAL_CORRESP_BS_2D} '
                f'samples -> batch {planned_batch_size} '
                f'(capped at {covered:,} by the {settings.max_dataset_covered:.0%} '
                f'dataset rule)')
    if settings.batch_size_override:
        logger.warning(f'Batch size forced to {batch_size}; the planner had chosen {planned_batch_size}')
    return plan


def plan_report(plan: UNetPlan) -> List[str]:
    lines = [
        f'{"configuration":<26} {plan.configuration}',
        f'{"patch size":<26} {"x".join(str(s) for s in plan.patch_size)}',
        f'{"batch size":<26} {plan.batch_size}',
        f'{"stages":<26} {plan.num_stages}',
        f'{"features per stage":<26} {", ".join(str(f) for f in plan.features_per_stage)}',
        f'{"pools per axis":<26} {", ".join(str(p) for p in plan.num_pool_per_axis)}',
        f'{"deep supervision":<26} {plan.deep_supervision} '
        f'({len(plan.deep_supervision_scales)} scales)',
        f'{"spacing (mpp)":<26} {", ".join(f"{v:.4f}" for v in plan.spacing)}',
        f'{"feature map estimate":<26} {plan.vram_estimate:,} / {plan.vram_reference:,}',
        '',
        f'{"stage":<7} {"stride":>10} {"kernel":>10} {"features":>10}',
        '-' * 40,
    ]
    for stage in range(plan.num_stages):
        stride = 'x'.join(str(v) for v in plan.strides[stage])
        kernel = 'x'.join(str(v) for v in plan.kernel_sizes[stage])
        lines.append(f'{stage:<7} {stride:>10} {kernel:>10} {plan.features_per_stage[stage]:>10}')
    return lines
