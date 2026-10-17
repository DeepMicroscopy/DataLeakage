from typing import List, Sequence, Type, Union

import numpy as np
import torch
import torch.nn as nn

NEGATIVE_SLOPE = 1e-2
NORM_EPS = 1e-5


def as_pair(value: Union[int, Sequence[int]], dim: int = 2) -> List[int]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(item) for item in value]
    return [int(value)] * dim


class ConvDropoutNormReLU(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Union[int, Sequence[int]],
            stride: Union[int, Sequence[int]] = 1,
            conv_bias: bool = True,
            norm_op: Type[nn.Module] = nn.InstanceNorm2d,
            dropout: float = 0.0,
            nonlin_slope: float = NEGATIVE_SLOPE,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = as_pair(kernel_size)
        self.stride = as_pair(stride)

        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=tuple(self.kernel_size),
                stride=tuple(self.stride),
                padding=tuple(size // 2 for size in self.kernel_size),
                bias=conv_bias,
            )
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        layers.append(norm_op(out_channels, eps=NORM_EPS, affine=True))
        layers.append(nn.LeakyReLU(negative_slope=nonlin_slope, inplace=True))
        self.all_modules = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.all_modules(x)

    def compute_conv_feature_map_size(self, input_size: Sequence[int]) -> np.int64:
        output_size = [i // j for i, j in zip(input_size, self.stride)]
        return np.prod([self.out_channels, *output_size], dtype=np.int64)


class StackedConvBlocks(nn.Module):
    def __init__(
            self,
            num_convs: int,
            in_channels: int,
            out_channels: int,
            kernel_size: Union[int, Sequence[int]],
            initial_stride: Union[int, Sequence[int]] = 1,
            conv_bias: bool = True,
            norm_op: Type[nn.Module] = nn.InstanceNorm2d,
            dropout: float = 0.0,
    ):
        super().__init__()
        if num_convs < 1:
            raise ValueError(f'num_convs must be >= 1, got {num_convs}')
        self.output_channels = out_channels
        self.initial_stride = as_pair(initial_stride)
        self.convs = nn.Sequential(
            ConvDropoutNormReLU(
                in_channels, out_channels,
                kernel_size, initial_stride,
                conv_bias, norm_op, dropout
            ),
            *[
                ConvDropoutNormReLU(
                    out_channels, out_channels,
                    kernel_size, 1, conv_bias,
                    norm_op, dropout
                )
                for _ in range(num_convs - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)

    def compute_conv_feature_map_size(self, input_size: Sequence[int]) -> np.int64:
        output = self.convs[0].compute_conv_feature_map_size(input_size)
        after_stride = [i // j for i, j in zip(input_size, self.initial_stride)]
        for block in self.convs[1:]:
            output += block.compute_conv_feature_map_size(after_stride)
        return output


class PlainConvEncoder(nn.Module):
    def __init__(
            self,
            in_channels: int,
            features_per_stage: Sequence[int],
            kernel_sizes: Sequence[Sequence[int]],
            strides: Sequence[Sequence[int]],
            n_conv_per_stage: Sequence[int],
            conv_bias: bool = True,
            norm_op: Type[nn.Module] = nn.InstanceNorm2d,
            dropout: float = 0.0,
    ):
        super().__init__()
        n_stages = len(features_per_stage)
        if not (len(kernel_sizes) == len(strides) == len(n_conv_per_stage) == n_stages):
            raise ValueError(
                f'features_per_stage ({n_stages}), kernel_sizes ({len(kernel_sizes)}), '
                f'strides ({len(strides)}) and n_conv_per_stage '
                f'({len(n_conv_per_stage)}) must all describe the same stage count'
            )

        stages = []
        previous = in_channels
        for stage in range(n_stages):
            stages.append(
                StackedConvBlocks(
                    n_conv_per_stage[stage], previous,
                    features_per_stage[stage], kernel_sizes[stage],
                    strides[stage], conv_bias, norm_op, dropout
                )
            )
            previous = features_per_stage[stage]

        self.stages = nn.ModuleList(stages)
        self.output_channels = list(features_per_stage)
        self.strides = [as_pair(stride) for stride in strides]
        self.kernel_sizes = [list(kernel) for kernel in kernel_sizes]
        self.conv_bias = conv_bias
        self.norm_op = norm_op
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips

    def compute_conv_feature_map_size(self, input_size: Sequence[int]) -> np.int64:
        output = np.int64(0)
        size = list(input_size)
        for index, stage in enumerate(self.stages):
            output += stage.compute_conv_feature_map_size(size)
            size = [i // j for i, j in zip(size, self.strides[index])]
        return output


class UNetDecoder(nn.Module):
    def __init__(
            self,
            encoder: PlainConvEncoder,
            num_classes: int,
            n_conv_per_stage: Sequence[int],
            deep_supervision: bool = True,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoder = encoder
        self.num_classes = num_classes

        n_stages_encoder = len(encoder.output_channels)
        if len(n_conv_per_stage) != n_stages_encoder - 1:
            raise ValueError(
                f'n_conv_per_stage must have {n_stages_encoder - 1} entries '
                f'for a {n_stages_encoder}-stage encoder, got '
                f'{len(n_conv_per_stage)}'
            )

        transpconvs, stages, seg_layers = [], [], []
        for stage in range(1, n_stages_encoder):
            below = encoder.output_channels[-stage]
            skip = encoder.output_channels[-(stage + 1)]
            stride = encoder.strides[-stage]
            transpconvs.append(nn.ConvTranspose2d(below, skip, tuple(stride), tuple(stride), bias=encoder.conv_bias))

            stages.append(
                StackedConvBlocks(
                    n_conv_per_stage[stage - 1], 2 * skip, skip,
                    encoder.kernel_sizes[-(stage + 1)], 1,
                    encoder.conv_bias, encoder.norm_op, encoder.dropout
                )
            )
            seg_layers.append(nn.Conv2d(skip, num_classes, 1, 1, 0, bias=True))

        self.transpconvs = nn.ModuleList(transpconvs)
        self.stages = nn.ModuleList(stages)
        self.seg_layers = nn.ModuleList(seg_layers)

    def forward(self, skips: Sequence[torch.Tensor]):
        x = skips[-1]
        seg_outputs: List[torch.Tensor] = []
        for index, stage in enumerate(self.stages):
            x = self.transpconvs[index](x)
            x = torch.cat((x, skips[-(index + 2)]), dim=1)
            x = stage(x)
            if self.deep_supervision:
                seg_outputs.append(self.seg_layers[index](x))
            elif index == len(self.stages) - 1:
                seg_outputs.append(self.seg_layers[-1](x))

        seg_outputs.reverse()
        return seg_outputs if self.deep_supervision else seg_outputs[0]

    def compute_conv_feature_map_size(self, input_size: Sequence[int]) -> np.int64:
        skip_sizes = []
        size = list(input_size)
        for stage in range(len(self.encoder.strides) - 1):
            size = [i // j for i, j in zip(size, self.encoder.strides[stage])]
            skip_sizes.append(size)

        output = np.int64(0)
        for stage in range(len(self.stages)):
            target = skip_sizes[-(stage + 1)]
            output += self.stages[stage].compute_conv_feature_map_size(target)
            output += np.prod([self.encoder.output_channels[-(stage + 2)], *target], dtype=np.int64)
            if self.deep_supervision or stage == len(self.stages) - 1:
                output += np.prod([self.num_classes, *target], dtype=np.int64)
        return output
