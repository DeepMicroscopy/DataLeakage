import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from training.unet.blocks import (
    NEGATIVE_SLOPE,
    PlainConvEncoder,
    UNetDecoder,
)
from training.unet.topology import describe_topology

PLAN_FILENAME = 'nnunet_plan.json'


@dataclass(frozen=True)
class UNetPlan:
    num_classes: int
    in_channels: int
    patch_size: Tuple[int, ...]
    batch_size: int
    spacing: Tuple[float, ...]
    features_per_stage: Tuple[int, ...]
    kernel_sizes: Tuple[Tuple[int, ...], ...]
    strides: Tuple[Tuple[int, ...], ...]
    n_conv_per_stage: Tuple[int, ...]
    n_conv_per_stage_decoder: Tuple[int, ...]
    num_pool_per_axis: Tuple[int, ...] = ()
    deep_supervision: bool = True
    dropout: float = 0.0
    conv_bias: bool = True
    vram_estimate: int = 0
    vram_reference: int = 0
    configuration: str = '2d'

    def __post_init__(self):
        stages = len(self.features_per_stage)
        if self.num_classes < 2:
            raise ValueError(f'num_classes must be >= 2, got {self.num_classes}')
        if stages < 2:
            raise ValueError(f'a plan needs at least 2 stages, got {stages}')
        if len(self.kernel_sizes) != stages or len(self.strides) != stages:
            raise ValueError('kernel_sizes and strides must have one entry per stage')
        if len(self.n_conv_per_stage) != stages:
            raise ValueError('n_conv_per_stage must have one entry per stage')
        if len(self.n_conv_per_stage_decoder) != stages - 1:
            raise ValueError('n_conv_per_stage_decoder must have one entry per decoder stage')
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f'dropout must be in [0, 1), got {self.dropout}')
        if self.batch_size < 1:
            raise ValueError(f'batch_size must be >= 1, got {self.batch_size}')

    @property
    def num_stages(self) -> int:
        return len(self.features_per_stage)

    @property
    def deep_supervision_scales(self) -> List[List[float]]:
        cumulative = np.cumprod(np.vstack(self.strides), axis=0)
        return [list(scale) for scale in (1 / cumulative)][:-1]

    def describe(self) -> str:
        patch = 'x'.join(str(size) for size in self.patch_size)
        features = self.features_per_stage
        return (
            f'nnU-Net {self.configuration} | {self.num_stages} stages | patch {patch} '
            f'| bs {self.batch_size} | {features[0]}-{max(features)}f'
            f'{" +ds" if self.deep_supervision else ""}'
        )

    def describe_topology(self) -> str:
        return describe_topology(self.strides, self.kernel_sizes)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> 'UNetPlan':
        known = {f for f in cls.__dataclass_fields__}
        values = {key: value for key, value in values.items() if key in known}
        return cls(
            num_classes=int(values['num_classes']),
            in_channels=int(values['in_channels']),
            patch_size=tuple(int(v) for v in values['patch_size']),
            batch_size=int(values['batch_size']),
            spacing=tuple(float(v) for v in values['spacing']),
            features_per_stage=tuple(int(v) for v in values['features_per_stage']),
            kernel_sizes=tuple(tuple(int(v) for v in k) for k in values['kernel_sizes']),
            strides=tuple(tuple(int(v) for v in s) for s in values['strides']),
            n_conv_per_stage=tuple(int(v) for v in values['n_conv_per_stage']),
            n_conv_per_stage_decoder=tuple(int(v) for v in values['n_conv_per_stage_decoder']),
            num_pool_per_axis=tuple(int(v) for v in values.get('num_pool_per_axis', ())),
            deep_supervision=bool(values.get('deep_supervision', True)),
            dropout=float(values.get('dropout', 0.0)),
            conv_bias=bool(values.get('conv_bias', True)),
            vram_estimate=int(values.get('vram_estimate', 0)),
            vram_reference=int(values.get('vram_reference', 0)),
            configuration=str(values.get('configuration', '2d')),
        )

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / PLAN_FILENAME
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')
        return path

    @classmethod
    def load(cls, directory: Path) -> 'UNetPlan':
        path = Path(directory)
        if path.is_dir():
            path = path / PLAN_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f'No nnU-Net plan at {path}. Run "python main.py scc-plan" first.')
        return cls.from_dict(json.loads(path.read_text(encoding='utf-8')))


class InitWeights_He:
    def __init__(self, negative_slope: float = NEGATIVE_SLOPE):
        self.negative_slope = negative_slope

    def __call__(self, module: nn.Module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, a=self.negative_slope,
                                    nonlinearity='leaky_relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)


class PlainConvUNet(nn.Module):
    def __init__(self, plan: UNetPlan, init_weights: bool = True):
        super().__init__()
        self.plan = plan
        self.encoder = PlainConvEncoder(
            in_channels=plan.in_channels,
            features_per_stage=plan.features_per_stage,
            kernel_sizes=plan.kernel_sizes,
            strides=plan.strides,
            n_conv_per_stage=plan.n_conv_per_stage,
            conv_bias=plan.conv_bias,
            norm_op=nn.InstanceNorm2d,
            dropout=plan.dropout,
        )
        self.decoder = UNetDecoder(
            encoder=self.encoder,
            num_classes=plan.num_classes,
            n_conv_per_stage=plan.n_conv_per_stage_decoder,
            deep_supervision=plan.deep_supervision,
        )
        if init_weights:
            self.apply(InitWeights_He(NEGATIVE_SLOPE))

    @property
    def deep_supervision(self) -> bool:
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, value: bool):
        self.decoder.deep_supervision = value

    def forward(self, x: torch.Tensor):
        return self.decoder(self.encoder(x))

    def compute_conv_feature_map_size(self, input_size: Sequence[int]) -> np.int64:
        if len(input_size) != len(self.encoder.strides[0]):
            raise ValueError(f'input_size has {len(input_size)} axes, expected {len(self.encoder.strides[0])}')
        return (self.encoder.compute_conv_feature_map_size(input_size)
                + self.decoder.compute_conv_feature_map_size(input_size))


def build_unet(plan: UNetPlan) -> PlainConvUNet:
    return PlainConvUNet(plan)
