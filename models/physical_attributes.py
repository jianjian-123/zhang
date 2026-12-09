"""Uncertainty-aware attribute evidence head for our method."""

from __future__ import annotations

import torch
from torch import nn


class ProbabilisticAttributeHead(nn.Module):
    """Predict bounded family-attribute means, log variances, and categories."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_continuous: int,
        categorical_dims: dict[str, int],
        dropout: float = 0.0,
        logvar_min: float = -6.0,
        logvar_max: float = 2.0,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or num_continuous <= 0:
            raise ValueError("Attribute dimensions must be positive")
        if not categorical_dims or any(size <= 1 for size in categorical_dims.values()):
            raise ValueError("Every categorical attribute needs at least two classes")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if logvar_max <= logvar_min:
            raise ValueError("Invalid log-variance bounds")
        self.input_dim = input_dim
        self.num_continuous = num_continuous
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.continuous_mean_head = nn.Linear(hidden_dim, num_continuous)
        self.continuous_logvar_head = nn.Linear(hidden_dim, num_continuous)
        self.categorical_heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, size) for name, size in categorical_dims.items()}
        )

    def forward(self, features: torch.Tensor) -> dict[str, object]:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected [B,{self.input_dim}] visual features, received {tuple(features.shape)}"
            )
        shared = self.shared(features)
        mean = torch.sigmoid(self.continuous_mean_head(shared))
        logvar = self.continuous_logvar_head(shared).clamp(self.logvar_min, self.logvar_max)
        categorical = {name: head(shared) for name, head in self.categorical_heads.items()}
        return {
            "continuous_mean": mean,
            "continuous_logvar": logvar,
            "categorical_logits": categorical,
        }

    def forward_per_attribute(
        self,
        features: torch.Tensor,
        continuous_names: list[str],
        categorical_names: list[str],
    ) -> dict[str, object]:
        """Route each independently pooled attribute feature through its original head row."""
        expected = self.num_continuous + len(self.categorical_heads)
        if features.ndim != 3 or features.shape[1:] != (expected, self.input_dim):
            raise ValueError(f"expected per-attribute features [B,{expected},{self.input_dim}]")
        if len(continuous_names) != self.num_continuous or categorical_names != list(self.categorical_heads):
            raise ValueError("attribute feature order does not match the original heads")
        hidden = self.shared(features)
        continuous_hidden = hidden[:, : self.num_continuous]
        indices = torch.arange(self.num_continuous, device=features.device)
        mean = torch.sigmoid(self.continuous_mean_head(continuous_hidden)[:, indices, indices])
        logvar = self.continuous_logvar_head(continuous_hidden)[:, indices, indices].clamp(
            self.logvar_min, self.logvar_max
        )
        categorical = {
            name: self.categorical_heads[name](hidden[:, self.num_continuous + offset])
            for offset, name in enumerate(categorical_names)
        }
        return {
            "continuous_mean": mean,
            "continuous_logvar": logvar,
            "categorical_logits": categorical,
        }

