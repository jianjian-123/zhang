"""Sample-wise bounded reliability gate for selective knowledge intervention."""

from __future__ import annotations

import torch
from torch import nn


class ReliabilityGate(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Gate dimensions must be positive")
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        active_evidence: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"Expected gate features [B,{self.input_dim}]")
        if active_evidence.shape != (features.shape[0],):
            raise ValueError("active_evidence shape mismatch")
        if not torch.isfinite(features).all():
            raise FloatingPointError("Non-finite reliability gate inputs")
        if torch.any((features < 0) | (features > 1)):
            raise ValueError("Reliability summaries must be normalized to [0,1]")
        gate = torch.sigmoid(self.network(features))
        # This multiplication is deliberate: invalid knowledge must yield exact zero.
        gate = gate * active_evidence[:, None].to(gate.dtype)
        if not torch.isfinite(gate).all() or torch.any((gate < 0) | (gate > 1)):
            raise FloatingPointError("Invalid reliability gate output")
        return gate

