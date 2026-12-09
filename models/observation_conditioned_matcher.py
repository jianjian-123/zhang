"""Observation-conditioned probabilistic class likelihoods for our method."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from utils.probabilistic_aircraft_knowledge import ProbabilisticAircraftKnowledgeBase


class ObservationConditionedKnowledgeMatcher(nn.Module):
    """Compare uncertain visual attributes with uncertain family prototypes."""

    def __init__(
        self,
        knowledge: ProbabilisticAircraftKnowledgeBase,
        variance_floor: float = 1e-6,
        divide_prototype_variance_by_visibility: bool = True,
        continuous_matching: str = "diagonal",
    ):
        super().__init__()
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive")
        if continuous_matching not in {"diagonal", "multivariate"}:
            raise ValueError(f"Unknown continuous matching mode: {continuous_matching}")
        if continuous_matching == "multivariate" and knowledge.continuous_covariance is None:
            raise ValueError("Multivariate matching requires an empirical covariance artifact")
        self.knowledge = knowledge
        self.continuous_matching = continuous_matching
        self.variance_floor = float(variance_floor)
        self.divide_prototype_variance_by_visibility = bool(divide_prototype_variance_by_visibility)

    def _multivariate_continuous_terms(self, mean, logvar, visibility, tensors):
        device = mean.device
        dtype = torch.float64 if mean.dtype == torch.float64 else torch.float32
        active = tensors["continuous_joint_valid"].to(device).all(dim=0)
        active &= self.knowledge.reasoning_active[:mean.shape[1]].to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            predicted_variance = logvar.to(dtype).exp().clamp_min(self.variance_floor)
            adaptive_variance = predicted_variance / visibility.to(dtype).clamp_min(self.variance_floor)
            prototype_mean = tensors["continuous_joint_mean"].to(device=device, dtype=dtype)
            covariance = tensors["continuous_covariance"].to(device=device, dtype=dtype)
            covariance = covariance * (active[:, None] & active[None, :])
            # Inactive coordinates form an identity block with zero residual.
            diagonal = torch.where(active, adaptive_variance + self.variance_floor, 1.0)
            total_covariance = covariance.unsqueeze(0) + torch.diag_embed(diagonal).unsqueeze(1)
            difference = (mean.to(dtype)[:, None, :] - prototype_mean.unsqueeze(0)) * active
            factor = torch.linalg.cholesky(total_covariance)
            whitened = torch.linalg.solve_triangular(factor, difference.unsqueeze(-1), upper=False).squeeze(-1)
            # The ordered Cholesky terms sum to the joint score.
            terms = -0.5 * (whitened.square() + 2 * factor.diagonal(dim1=-2, dim2=-1).log())
        reliability = (visibility[:, None, :] * active.view(1, 1, -1)).expand(-1, self.knowledge.num_classes, -1)
        return terms, reliability, total_covariance.diagonal(dim1=-2, dim2=-1)

    def forward(
        self,
        continuous_mean: torch.Tensor,
        continuous_logvar: torch.Tensor,
        categorical_logits: dict[str, torch.Tensor],
        attribute_visibility: torch.Tensor,
        knowledge_override: dict[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        batch_size = continuous_mean.shape[0]
        c = self.knowledge.num_classes
        m_cont = self.knowledge.num_continuous
        a = self.knowledge.num_attributes
        if continuous_mean.shape != (batch_size, m_cont):
            raise ValueError("Unexpected continuous mean shape")
        if continuous_logvar.shape != continuous_mean.shape:
            raise ValueError("Continuous log variance shape mismatch")
        if attribute_visibility.shape != (batch_size, a):
            raise ValueError(
                f"Expected visibility [B,{a}], received {tuple(attribute_visibility.shape)}"
            )
        if not torch.isfinite(continuous_mean).all() or not torch.isfinite(continuous_logvar).all():
            raise FloatingPointError("Non-finite predicted continuous attributes")
        if not torch.all((attribute_visibility >= 0) & (attribute_visibility <= 1)):
            raise ValueError("Attribute visibility must lie in [0,1]")
        device = continuous_mean.device
        tensors = knowledge_override or self.knowledge.base_tensors(device)
        visibility_cont = attribute_visibility[:, :m_cont]
        if self.continuous_matching == "multivariate":
            continuous_terms, reliability_cont, total_variance = self._multivariate_continuous_terms(
                continuous_mean, continuous_logvar, visibility_cont, tensors
            )
        else:
            prototype_mean = tensors["continuous_mean"].to(device)
            prototype_variance = tensors["continuous_variance"].to(device)
            valid_cont = tensors["continuous_valid"].to(device)
            source_cont = tensors["continuous_reliability"].to(device)
            predicted_variance = continuous_logvar.exp().clamp_min(self.variance_floor)
            conditioned_prototype_variance = prototype_variance.unsqueeze(0)
            if self.divide_prototype_variance_by_visibility:
                conditioned_prototype_variance = (
                    conditioned_prototype_variance
                    / visibility_cont[:, None, :].clamp_min(self.variance_floor)
                )
            total_variance = (
                predicted_variance[:, None, :] + conditioned_prototype_variance + self.variance_floor
            )
            difference = continuous_mean[:, None, :] - prototype_mean.unsqueeze(0)
            raw_cont = -0.5 * (difference.square() / total_variance + total_variance.log())
            reliability_cont = visibility_cont[:, None, :] * valid_cont.unsqueeze(0).to(
                dtype=continuous_mean.dtype
            )
            reliability_cont = reliability_cont * source_cont.unsqueeze(0)
            continuous_terms = raw_cont * reliability_cont

        weighted_parts = [continuous_terms]
        reliability_parts = [reliability_cont]
        for offset, name in enumerate(self.knowledge.categorical_names):
            if name not in categorical_logits:
                raise KeyError(f"Missing categorical logits for {name}")
            logits = categorical_logits[name]
            expected_size = self.knowledge.categorical_size(name)
            if logits.shape != (batch_size, expected_size):
                raise ValueError(f"Unexpected logits shape for {name}: {tuple(logits.shape)}")
            prototypes = tensors["categorical_prototypes"][name].to(device)
            valid = tensors["categorical_valid"][name].to(device)
            source = tensors["categorical_reliability"][name].to(device)
            safe_indices = prototypes.clamp_min(0)
            log_probability = F.log_softmax(logits, dim=1)[:, None, :].expand(-1, c, -1)
            raw = log_probability.gather(
                2, safe_indices[None, :, None].expand(batch_size, -1, -1)
            ).squeeze(2)
            visibility = attribute_visibility[:, m_cont + offset]
            reliability = visibility[:, None] * valid[None, :].to(dtype=continuous_mean.dtype)
            reliability = reliability * source[None, :]
            weighted_parts.append((raw * reliability).unsqueeze(2))
            reliability_parts.append(reliability.unsqueeze(2))

        per_attribute = torch.cat(weighted_parts, dim=2)
        attribute_reliability = torch.cat(reliability_parts, dim=2)
        class_logits = per_attribute.sum(dim=2)
        if not all(
            torch.isfinite(value).all()
            for value in (per_attribute, attribute_reliability, class_logits, total_variance)
        ):
            raise FloatingPointError("Non-finite probabilistic knowledge likelihood")
        return {
            "class_knowledge_logits": class_logits,
            "per_attribute_evidence": per_attribute,
            "attribute_reliability": attribute_reliability,
        }
