from __future__ import annotations

import torch
import torch.nn as nn


class MLPCritic(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (256, 256),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, int(hidden_dim)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            last_dim = int(hidden_dim)
        self.trunk = nn.Sequential(*layers)
        self.success_head = nn.Linear(last_dim, 1)
        self.risk_head = nn.Linear(last_dim, 1)
        self.lang_consistency_head = nn.Linear(last_dim, 1)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        encoded = self.trunk(features)
        return {
            "success_logit": self.success_head(encoded).squeeze(-1),
            "risk_logit": self.risk_head(encoded).squeeze(-1),
            "lang_consistency_logit": self.lang_consistency_head(encoded).squeeze(-1),
        }
