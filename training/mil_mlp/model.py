import torch
import torch.nn as nn


class MILMLP(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, model_config: dict):
        super().__init__()
        hidden_dims = list(model_config.get('hidden_dims', [512]))
        dropout = model_config.get('dropout', 0.25)
        layer_norm = model_config.get('layer_norm', True)

        self.embed_dim = embed_dim
        self.num_classes = num_classes

        layers = []
        width = embed_dim

        if layer_norm:
            layers.append(nn.LayerNorm(width))

        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            width = hidden
        layers.append(nn.Linear(width, num_classes))

        self.head = nn.Sequential(*layers)

    @staticmethod
    def pool(features: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is None:
            return features.mean(dim=1)
        weights = mask.unsqueeze(-1).to(features.dtype)
        return (features * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

    def forward(self, features: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if features.dim() == 3:
            features = self.pool(features, mask)
        return self.head(features)
