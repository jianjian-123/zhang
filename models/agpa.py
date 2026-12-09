"""Attribute-query and class-agnostic support-guided spatial attention."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SupportGuidedAttributeAttention(nn.Module):
    """R1--R4 attention over the final fused visual feature map."""

    def __init__(
        self,
        feature_dim: int,
        num_attributes: int,
        *,
        variant: str,
        beta: float = 1.0,
        alpha: float = 0.5,
        epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        if variant not in {"R1", "R2", "R3", "R4", "R5"}:
            raise ValueError("support attention variant must be R1, R2, R3, R4, or R5")
        if feature_dim <= 0 or num_attributes <= 0 or beta < 0 or not 0 <= alpha <= 1:
            raise ValueError("invalid support-attention dimensions or coefficients")
        if not 0 < epsilon < 1:
            raise ValueError("epsilon must be in (0,1)")
        self.variant = "R4" if variant == "R5" else variant
        self.feature_dim = int(feature_dim)
        self.num_attributes = int(num_attributes)
        self.beta = float(beta)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.attribute_queries = nn.Parameter(torch.empty(num_attributes, feature_dim))
        nn.init.normal_(self.attribute_queries, std=0.02)

    def forward(
        self,
        feature_map: torch.Tensor,
        support_prior: torch.Tensor | None = None,
        binary_support: torch.Tensor | None = None,
        prior_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if feature_map.ndim != 4 or feature_map.shape[1] != self.feature_dim:
            raise ValueError(f"expected F [B,{self.feature_dim},H,W], got {tuple(feature_map.shape)}")
        batch, _, height, width = feature_map.shape
        dtype, device = feature_map.dtype, feature_map.device
        if support_prior is None:
            support_prior = torch.ones(batch, 1, height, width, dtype=dtype, device=device)
        if prior_valid is None:
            prior_valid = torch.zeros(batch, dtype=torch.bool, device=device)
        if support_prior.ndim != 4 or support_prior.shape[:2] != (batch, 1):
            raise ValueError("M must have shape [B,1,Hm,Wm]")
        if binary_support is not None and binary_support.shape != support_prior.shape:
            raise ValueError("B and M shapes differ")
        valid = torch.as_tensor(prior_valid, device=device, dtype=torch.bool).reshape(batch, 1, 1, 1)
        soft = F.interpolate(support_prior.to(device=device, dtype=dtype), (height, width), mode="bilinear", align_corners=False).clamp(0, 1)
        neutral = torch.ones_like(soft)
        effective_soft = torch.where(valid, soft, neutral)

        attended_map = feature_map
        if self.variant == "R3":
            gate = (1.0 - self.alpha) + self.alpha * effective_soft
            attended_map = feature_map * gate
        scores = torch.einsum("bdhw,kd->bkhw", attended_map, self.attribute_queries) / math.sqrt(self.feature_dim)
        scores = scores * getattr(self, "score_scale", 1.0)
        if self.variant == "R2" and binary_support is not None:
            hard = F.interpolate(binary_support.to(device=device, dtype=dtype), (height, width), mode="nearest") > 0.5
            effective_hard = torch.where(valid, hard.to(dtype), neutral)
            scores = scores + self.beta * effective_hard.clamp_min(self.epsilon).log()
        elif self.variant == "R4":
            scores = scores + self.beta * effective_soft.clamp_min(self.epsilon).log()
        attention = scores.flatten(2).softmax(dim=-1).reshape(batch, self.num_attributes, height, width)
        pooled = torch.einsum("bkhw,bdhw->bkd", attention, attended_map)
        aisr = (attention * effective_soft).sum(dim=(2, 3))
        blr = (attention * (1.0 - effective_soft)).sum(dim=(2, 3))
        outside_per_sample = blr.mean(dim=1) * valid.reshape(batch).to(dtype)
        return {
            "attribute_features": pooled,
            "attribute_attention": attention,
            "aisr": aisr,
            "blr": blr,
            "outside_support_loss": outside_per_sample.mean(),
        }
