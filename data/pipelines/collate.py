from typing import Dict, Sequence

import torch

FEATURES = 'features'
MASK = 'mask'
LABEL = 'label'
BAG_ID = 'bag_id'
N_TILES = 'n_tiles'


def collate_bags(batch: Sequence[dict]) -> Dict[str, object]:
    lengths = [item[N_TILES] for item in batch]

    if len(batch) == 1:
        features = batch[0][FEATURES].unsqueeze(0)
        mask = torch.ones((1, lengths[0]), dtype=torch.bool)
    else:
        longest, embed_dim = max(lengths), batch[0][FEATURES].shape[1]
        features = batch[0][FEATURES].new_zeros((len(batch), longest, embed_dim))
        mask = torch.zeros((len(batch), longest), dtype=torch.bool)
        for i, item in enumerate(batch):
            features[i, :lengths[i]] = item[FEATURES]
            mask[i, :lengths[i]] = True

    return {
        FEATURES: features,
        MASK: mask,
        LABEL: torch.tensor([item[LABEL] for item in batch], dtype=torch.long),
        N_TILES: torch.tensor(lengths, dtype=torch.long),
        BAG_ID: [item[BAG_ID] for item in batch],
    }


def collate_pooled(batch: Sequence[dict]) -> Dict[str, object]:
    return {
        FEATURES: torch.stack([item[FEATURES] for item in batch]),
        LABEL: torch.tensor([item[LABEL] for item in batch], dtype=torch.long),
        BAG_ID: [item[BAG_ID] for item in batch],
    }


def masked_mean(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(features.dtype)
    return (features * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)


def to_device(batch: Dict[str, object], device: str, non_blocking: bool = True) -> Dict[str, object]:
    return {
        key: value.to(device, non_blocking=non_blocking) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
