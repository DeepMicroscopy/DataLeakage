import itertools
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from training.unet.model import PlainConvUNet, UNetPlan, build_unet
from utils.logger import logger

TILE_STEP_SIZE = 0.5
GAUSSIAN_SIGMA_SCALE = 1.0 / 8
GAUSSIAN_VALUE_SCALE = 10
GAUSSIAN_TRUNCATE = 4.0


def _gaussian_kernel_1d(length: int, sigma: float) -> np.ndarray:
    centre = length // 2
    radius = int(GAUSSIAN_TRUNCATE * sigma + 0.5)
    positions = np.arange(length, dtype=np.float64) - centre
    kernel = np.exp(-(positions ** 2) / (2.0 * sigma ** 2))
    kernel[np.abs(positions) > radius] = 0.0
    return kernel


def compute_gaussian(
        tile_size: Sequence[int],
        sigma_scale: float = GAUSSIAN_SIGMA_SCALE,
        value_scaling_factor: float = GAUSSIAN_VALUE_SCALE,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None
) -> torch.Tensor:
    kernels = [_gaussian_kernel_1d(int(size), float(size) * sigma_scale) for size in tile_size]
    weight = kernels[0]
    for kernel in kernels[1:]:
        weight = np.multiply.outer(weight, kernel)

    weight = weight / weight.max() * value_scaling_factor
    zeros = weight == 0
    if zeros.any() and not zeros.all():
        weight[zeros] = weight[~zeros].min()
    return torch.from_numpy(weight).to(dtype=dtype, device=device)


def compute_steps_for_sliding_window(
        image_size: Sequence[int],
        tile_size: Sequence[int],
        tile_step_size: float = TILE_STEP_SIZE
) -> List[List[int]]:
    if any(image < tile for image, tile in zip(image_size, tile_size)):
        raise ValueError(
            f'image_size {list(image_size)} is smaller than tile_size {list(tile_size)} on at least one axis; pad first')

    target_step = [tile * tile_step_size for tile in tile_size]
    num_steps = [
        int(np.ceil((image - tile) / step)) + 1
        for image, step, tile in zip(image_size, target_step, tile_size)
    ]

    steps = []
    for axis in range(len(tile_size)):
        max_value = image_size[axis] - tile_size[axis]
        actual = max_value / (num_steps[axis] - 1) if num_steps[axis] > 1 else np.inf
        steps.append(
            [
                int(np.round(actual * index)) if np.isfinite(actual) else 0
                for index in range(num_steps[axis])
            ]
        )
    return steps


def pad_to_patch(
        image: torch.Tensor,
        patch_size: Sequence[int]
) -> Tuple[torch.Tensor, Tuple[slice, ...]]:
    spatial = image.shape[-len(patch_size):]
    pads, slicer = [], [slice(None)] * (image.ndim - len(patch_size))
    for size, target in zip(spatial, patch_size):
        deficit = max(0, target - size)
        below = deficit // 2
        pads.append((below, deficit - below))
        slicer.append(slice(below, below + size))

    flat: List[int] = []
    for below, above in reversed(pads):
        flat += [below, above]
    if any(flat):
        image = F.pad(image, flat, mode='constant', value=0)
    return image, tuple(slicer)


class SlidingWindowPredictor:
    def __init__(
            self,
            networks: Sequence[PlainConvUNet],
            plan: UNetPlan,
            device: str = 'cuda',
            tile_step_size: float = TILE_STEP_SIZE,
            use_gaussian: bool = True,
            use_mirroring: bool = True,
            mirror_axes: Tuple[int, ...] = (0, 1),
            amp: bool = False,
    ):
        if not networks:
            raise ValueError('SlidingWindowPredictor needs at least one network')
        if not 0 < tile_step_size <= 1:
            raise ValueError(f'tile_step_size must be in (0, 1], got {tile_step_size}')

        self.device = torch.device(device if torch.cuda.is_available() or not str(device).startswith('cuda') else 'cpu')
        self.plan = plan
        self.tile_step_size = tile_step_size
        self.use_gaussian = use_gaussian
        self.use_mirroring = use_mirroring
        self.mirror_axes = tuple(mirror_axes)
        self.amp = amp and self.device.type == 'cuda'

        self.networks = []
        for network in networks:
            network = network.to(self.device)
            network.eval()
            network.deep_supervision = False
            self.networks.append(network)

        self.gaussian = compute_gaussian(
            plan.patch_size, device=self.device) if use_gaussian else None

    @property
    def num_folds(self) -> int:
        return len(self.networks)

    def _mirror_and_predict(
            self, network: PlainConvUNet,
            patch: torch.Tensor
    ) -> torch.Tensor:
        prediction = network(patch)
        if not self.use_mirroring or not self.mirror_axes:
            return prediction

        axes = [axis + 2 for axis in self.mirror_axes]
        combinations = [combination
                        for size in range(len(axes))
                        for combination in itertools.combinations(axes, size + 1)]
        for combination in combinations:
            prediction = prediction + torch.flip(
                network(torch.flip(patch, combination)), combination)
        return prediction / (len(combinations) + 1)

    @torch.inference_mode()
    def predict_logits(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 3:
            raise ValueError(f'expected a (C, H, W) case, got shape {tuple(image.shape)}')

        patch_size = list(self.plan.patch_size)
        image = image.to(self.device, non_blocking=True)
        padded, slicer = pad_to_patch(image, patch_size)
        spatial = padded.shape[-2:]

        steps = compute_steps_for_sliding_window(spatial, patch_size, self.tile_step_size)
        logits = torch.zeros((self.plan.num_classes, *spatial), dtype=torch.float32, device=self.device)
        counts = torch.zeros(spatial, dtype=torch.float32, device=self.device)
        weight = self.gaussian if self.gaussian is not None else torch.ones(
            patch_size, dtype=torch.float32, device=self.device)

        for y in steps[0]:
            for x in steps[1]:
                window = (slice(y, y + patch_size[0]), slice(x, x + patch_size[1]))
                patch = padded[(slice(None), *window)][None]

                accumulated = None
                for network in self.networks:
                    with torch.amp.autocast('cuda', enabled=self.amp):
                        prediction = self._mirror_and_predict(network, patch)
                    prediction = prediction[0].float()
                    accumulated = (prediction if accumulated is None else accumulated + prediction)
                accumulated = accumulated / len(self.networks)

                logits[(slice(None), *window)] += accumulated * weight
                counts[window] += weight

        logits /= counts.clamp(min=1e-8)
        return logits[slicer]

    @torch.inference_mode()
    def predict_probabilities(self, image: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.predict_logits(image), dim=0)

    @torch.inference_mode()
    def predict_segmentation(self, image: torch.Tensor) -> torch.Tensor:
        return self.predict_logits(image).argmax(dim=0)

    @torch.inference_mode()
    def predict_batch(self, images: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.predict_probabilities(image) for image in images])

    def describe(self) -> str:
        parts = [f'{self.num_folds} fold(s)', f'step {self.tile_step_size}']
        if self.use_gaussian:
            parts.append('gaussian')
        if self.use_mirroring and self.mirror_axes:
            flips = 2 ** len(self.mirror_axes)
            parts.append(f'mirror TTA x{flips}')
        return ' | '.join(parts)


def load_fold_networks(
        checkpoint_paths: Sequence[Path],
        plan: UNetPlan,
        device: str = 'cuda',
        weights_key: str = 'model_state_dict',
) -> List[PlainConvUNet]:
    networks = []
    for path in checkpoint_paths:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'No checkpoint at {path}')
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = checkpoint.get(weights_key, checkpoint)
        network = build_unet(plan)
        network.load_state_dict(state)
        networks.append(network)
        logger.info(f'Loaded {path.parent.name}/{path.name}')
    return networks
