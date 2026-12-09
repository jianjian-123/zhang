"""Weak family-prototype supervision for uncertainty-aware attributes."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from utils.probabilistic_aircraft_knowledge import ProbabilisticAircraftKnowledgeBase


class ProbabilisticAttributeLoss(nn.Module):
    def __init__(
        self,
        knowledge: ProbabilisticAircraftKnowledgeBase,
        variance_floor: float = 1e-6,
        variance_regularizer: float = 1e-3,
        categorical_weight: float = 1.0,
        class_weights: torch.Tensor | None = None,
        continuous_weight: float = 1.0,
    ):
        super().__init__()
        if variance_floor <= 0 or variance_regularizer < 0 or categorical_weight < 0 or continuous_weight < 0:
            raise ValueError("Invalid probabilistic attribute loss constants")
        self.knowledge = knowledge
        self.variance_floor = float(variance_floor)
        self.variance_regularizer = float(variance_regularizer)
        self.categorical_weight = float(categorical_weight)
        self.continuous_weight = float(continuous_weight)
        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
            if class_weights.shape != (knowledge.num_classes,):
                raise ValueError("class_weights must contain one value per aircraft class")
            if not torch.isfinite(class_weights).all() or torch.any(class_weights <= 0):
                raise ValueError("class_weights must be finite and positive")
        self.register_buffer("class_weights", class_weights)

    @staticmethod
    def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        denominator = weights.sum()
        if float(denominator.detach()) == 0.0:
            return values.sum() * 0.0
        return (values * weights).sum() / denominator

    def forward(
        self,
        continuous_mean: torch.Tensor,
        continuous_logvar: torch.Tensor,
        categorical_logits: dict[str, torch.Tensor],
        labels: torch.Tensor,
        *,
        apply_class_weights: bool = True,
    ) -> dict[str, torch.Tensor]:
        device = continuous_mean.device
        if labels.ndim != 1 or labels.shape[0] != continuous_mean.shape[0]:
            raise ValueError("Label shape mismatch")
        target_mean = self.knowledge.continuous_mean.to(device)[labels]
        target_variance = self.knowledge.continuous_variance.to(device)[labels]
        valid = self.knowledge.continuous_valid.to(device)[labels]
        reliability = self.knowledge.continuous_reliability.to(device)[labels]
        sample_weights = torch.ones(
            labels.shape[0], device=device, dtype=continuous_mean.dtype
        )
        if apply_class_weights and self.class_weights is not None:
            sample_weights = self.class_weights.to(device=device, dtype=continuous_mean.dtype)[labels]
        weights = valid.to(continuous_mean.dtype) * reliability * sample_weights[:, None]
        predicted_variance = continuous_logvar.exp().clamp_min(self.variance_floor)
        total_variance = predicted_variance + target_variance + self.variance_floor
        nll = 0.5 * (
            (continuous_mean - target_mean).square() / total_variance + total_variance.log()
        )
        loss_cont = self._weighted_mean(nll, weights)
        loss_var = self._weighted_mean(predicted_variance, weights)

        categorical_losses = []
        categorical_weight_sum = continuous_mean.new_zeros(())
        for name in self.knowledge.categorical_names:
            logits = categorical_logits[name]
            target = self.knowledge.categorical_prototypes[name].to(device)[labels]
            mask = self.knowledge.categorical_valid[name].to(device)[labels]
            source = self.knowledge.categorical_reliability[name].to(device)[labels]
            if mask.any():
                per_sample = F.cross_entropy(logits, target.clamp_min(0), reduction="none")
                weights_cat = mask.to(logits.dtype) * source * sample_weights.to(logits.dtype)
                categorical_losses.append((per_sample * weights_cat).sum())
                categorical_weight_sum = categorical_weight_sum + weights_cat.sum()
        if categorical_losses and float(categorical_weight_sum.detach()) > 0:
            loss_cat = torch.stack(categorical_losses).sum() / categorical_weight_sum
        else:
            loss_cat = continuous_mean.sum() * 0.0
        loss = (
            self.continuous_weight * loss_cont
            + self.categorical_weight * loss_cat
            + self.variance_regularizer * loss_var
        )
        for value in (loss, loss_cont, loss_cat, loss_var):
            if not torch.isfinite(value):
                raise FloatingPointError("Non-finite probabilistic attribute loss")
        return {
            "loss": loss,
            "loss_continuous_nll": loss_cont,
            "loss_categorical": loss_cat,
            "loss_variance_regularizer": loss_var,
        }
