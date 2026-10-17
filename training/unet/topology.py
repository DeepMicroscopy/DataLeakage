from typing import List, Sequence, Tuple

import numpy as np

MIN_FEATURE_MAP_SIZE = 4
ANISOTROPY_KERNEL_THRESHOLD = 2
DEFAULT_KERNEL = 3
THIN_KERNEL = 1


def get_shape_must_be_divisible_by(num_pool_per_axis: Sequence[int]) -> np.ndarray:
    return np.array([2 ** pools for pools in num_pool_per_axis], dtype=np.int64)


def pad_shape(shape: Sequence[int], must_be_divisible_by: Sequence[int]) -> List[int]:
    return [
        int(axis + (-axis) % divisor)
        for axis, divisor in zip(shape, must_be_divisible_by)
    ]


def get_pool_and_conv_props(
        spacing: Sequence[float],
        patch_size: Sequence[int],
        min_feature_map_size: int = MIN_FEATURE_MAP_SIZE,
        max_numpool: int = 999999,
) -> Tuple[List[int], List[List[int]], List[List[int]], List[int], np.ndarray]:
    dim = len(spacing)
    if len(patch_size) != dim:
        raise ValueError(f'spacing has {dim} axes but patch_size has {len(patch_size)}')
    if min_feature_map_size < 1:
        raise ValueError(f'min_feature_map_size must be >= 1, got {min_feature_map_size}')

    current_spacing = [float(value) for value in spacing]
    current_size = [int(value) for value in patch_size]

    strides: List[List[int]] = [[1] * dim]
    kernel_sizes: List[List[int]] = []
    num_pool_per_axis = [0] * dim
    kernel_size = [THIN_KERNEL] * dim

    while True:
        poolable = [
            axis for axis in range(dim)
            if current_size[axis] >= 2 * min_feature_map_size
        ]
        if not poolable:
            break

        finest = min(current_spacing[axis] for axis in poolable)
        poolable = [axis for axis in poolable if current_spacing[axis] / finest < 2]
        poolable = [axis for axis in poolable if num_pool_per_axis[axis] < max_numpool]

        if len(poolable) == 1 and current_size[poolable[0]] < 3 * min_feature_map_size:
            break
        if not poolable:
            break

        finest = min(current_spacing)
        for axis in range(dim):
            if kernel_size[axis] != DEFAULT_KERNEL and \
                    current_spacing[axis] / finest < ANISOTROPY_KERNEL_THRESHOLD:
                kernel_size[axis] = DEFAULT_KERNEL

        stride = [1] * dim
        for axis in poolable:
            stride[axis] = 2
            num_pool_per_axis[axis] += 1
            current_spacing[axis] *= 2
            current_size[axis] = int(np.ceil(current_size[axis] / 2))

        strides.append(stride)
        kernel_sizes.append(list(kernel_size))

    divisor = get_shape_must_be_divisible_by(num_pool_per_axis)
    padded = pad_shape(patch_size, divisor)

    kernel_sizes.append([DEFAULT_KERNEL] * dim)
    return num_pool_per_axis, strides, kernel_sizes, padded, divisor


def describe_topology(
        strides: Sequence[Sequence[int]],
        kernel_sizes: Sequence[Sequence[int]]
) -> str:
    stride_text = ' '.join('x'.join(str(v) for v in stride) for stride in strides)
    kernel_text = ' '.join('x'.join(str(v) for v in kernel) for kernel in kernel_sizes)
    return f'strides [{stride_text}] kernels [{kernel_text}]'
