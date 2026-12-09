"""Separate objectives for our method, including counterfactual intervention terms."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from losses.probabilistic_attribute_loss import ProbabilisticAttributeLoss
from utils.metrics import multiclass_brier_loss


class OurMethodLoss(nn.Module):
    def __init__(
        self,
        attribute_loss: ProbabilisticAttributeLoss,
        *,
        lambda_visual: float = 0.5,
        lambda_attribute: float = 0.3,
        lambda_rank: float = 0.2,
        lambda_intervention: float = 0.2,
        lambda_gate_corrupt: float = 0.05,
        lambda_calibration: float = 0.05,
        rank_margin: float = 0.2,
        intervention_margin: float = 0.1,
    ):
        super().__init__()
        values = (
            lambda_visual,
            lambda_attribute,
            lambda_rank,
            lambda_intervention,
            lambda_gate_corrupt,
            lambda_calibration,
            rank_margin,
            intervention_margin,
        )
        if any(value < 0 for value in values):
            raise ValueError("Loss weights and margins must be non-negative")
        self.attribute_loss = attribute_loss
        self.weights = {
            "visual": lambda_visual,
            "attribute": lambda_attribute,
            "rank": lambda_rank,
            "intervention": lambda_intervention,
            "gate_corrupt": lambda_gate_corrupt,
            "calibration": lambda_calibration,
        }
        self.rank_margin = rank_margin
        self.intervention_margin = intervention_margin

    @staticmethod
    def _hardest_visual_negative(visual_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        masked = visual_logits.clone()
        masked.scatter_(1, labels[:, None], -torch.inf)
        return masked.argmax(dim=1)

    def forward(
        self,
        output: dict[str, Any],
        labels: torch.Tensor,
        corrupt_output: dict[str, Any] | None = None,
        *,
        balance_attribute: bool = True,
    ) -> dict[str, torch.Tensor]:
        visual_logits = output["visual_logits"]
        final_logits = output["final_logits"]
        loss_visual = F.cross_entropy(visual_logits, labels)
        loss_final = F.cross_entropy(final_logits, labels, label_smoothing=0.05)
        attribute = self.attribute_loss(
            output["continuous_mean"],
            output["continuous_logvar"],
            output["categorical_logits"],
            labels,
            apply_class_weights=balance_attribute,
        )
        hardest = self._hardest_visual_negative(visual_logits, labels)
        row = torch.arange(labels.shape[0], device=labels.device)
        final_margin = final_logits[row, labels] - final_logits[row, hardest]
        candidate_applicable = (output["candidate_indices"] == labels[:, None]).any(dim=1)
        if candidate_applicable.any():
            loss_rank = F.relu(self.rank_margin - final_margin[candidate_applicable]).mean()
        else:
            loss_rank = final_logits.sum() * 0.0

        if corrupt_output is not None:
            corrupt_margin = (
                corrupt_output["final_logits"][row, labels]
                - corrupt_output["final_logits"][row, hardest]
            )
            loss_intervention = F.relu(
                self.intervention_margin - (final_margin - corrupt_margin)
            ).mean()
            loss_gate_corrupt = corrupt_output["gate"].mean()
        else:
            loss_intervention = final_logits.sum() * 0.0
            loss_gate_corrupt = final_logits.sum() * 0.0
        loss_calibration = multiclass_brier_loss(final_logits, labels)
        total = (
            loss_final
            + self.weights["visual"] * loss_visual
            + self.weights["attribute"] * attribute["loss"]
            + self.weights["rank"] * loss_rank
            + self.weights["intervention"] * loss_intervention
            + self.weights["gate_corrupt"] * loss_gate_corrupt
            + self.weights["calibration"] * loss_calibration
        )
        result = {
            "loss": total,
            "loss_final": loss_final,
            "loss_final_ce": F.cross_entropy(final_logits, labels),
            "loss_visual": loss_visual,
            "loss_attribute": attribute["loss"],
            "loss_attribute_continuous_nll": attribute["loss_continuous_nll"],
            "loss_attribute_categorical": attribute["loss_categorical"],
            "loss_variance_regularizer": attribute["loss_variance_regularizer"],
            "loss_rank": loss_rank,
            "loss_intervention": loss_intervention,
            "loss_gate_corrupt": loss_gate_corrupt,
            "loss_calibration_brier": loss_calibration,
            "rank_applicable_fraction": candidate_applicable.float().mean(),
        }
        if not all(torch.isfinite(value) for value in result.values()):
            raise FloatingPointError("Non-finite loss for our method")
        return result
