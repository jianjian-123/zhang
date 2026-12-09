"""End-to-end Reliable Knowledge Reasoning network."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from models.observation_conditioned_matcher import ObservationConditionedKnowledgeMatcher
from models.observation_encoder import ObservationEncoder
from models.physical_attributes import ProbabilisticAttributeHead
from models.reliability_gate import ReliabilityGate
from models.agpa import SupportGuidedAttributeAttention
from models.multiscale_attribute_features import MultiscaleAttributeFeatures
from utils.probabilistic_aircraft_knowledge import ProbabilisticAircraftKnowledgeBase


class OurMethodNet(nn.Module):
    def __init__(
        self,
        visual_model: nn.Module,
        knowledge: ProbabilisticAircraftKnowledgeBase,
        *,
        feature_dim: int = 768,
        attribute_hidden_dim: int = 512,
        observation_dim: int = 64,
        incidence_mean: float,
        incidence_std: float,
        polarization_order: list[str] | tuple[str, ...] = ("HH", "VV", "__UNK__"),
        polarization_embedding_dim: int = 8,
        attribute_logvar_min: float = -6.0,
        attribute_logvar_max: float = 2.0,
        attribute_variance_floor: float = 1e-6,
        visibility_floor: float = 0.05,
        candidate_topk: int = 3,
        gate_hidden_dim: int = 32,
        reasoning_enabled: bool = True,
        observation_conditioning_enabled: bool = True,
        fixed_gate: float | None = None,
        use_scale: bool = False,
        use_polarization: bool = True,
        divide_prototype_variance_by_visibility: bool = True,
        continuous_matching: str = "diagonal",
        scale_log_mean: tuple[float, float] = (0.0, 0.0),
        scale_log_std: tuple[float, float] = (1.0, 1.0),
        support_attention_config: dict[str, Any] | None = None,
    ):
        super().__init__()
        self.visual_model = visual_model
        self.knowledge = knowledge
        if fixed_gate is not None and not 0.0 <= fixed_gate <= 1.0:
            raise ValueError("fixed_gate must be in [0,1]")
        if not 1 < candidate_topk <= knowledge.num_classes:
            raise ValueError("candidate_topk must be between 2 and the number of classes")
        self.candidate_topk = candidate_topk
        self.reasoning_enabled = reasoning_enabled
        self.observation_conditioning_enabled = observation_conditioning_enabled
        self.fixed_gate = fixed_gate
        self.attribute_head = ProbabilisticAttributeHead(
            feature_dim,
            attribute_hidden_dim,
            knowledge.num_continuous,
            {name: knowledge.categorical_size(name) for name in knowledge.categorical_names},
            logvar_min=attribute_logvar_min,
            logvar_max=attribute_logvar_max,
        )
        attention_config = support_attention_config or {"enabled": False}
        self.support_attention_enabled = bool(attention_config.get("enabled", False))
        if self.support_attention_enabled:
            self.support_attention = SupportGuidedAttributeAttention(
                feature_dim,
                knowledge.num_attributes,
                variant=str(attention_config.get("variant", "R1")),
                beta=float(attention_config.get("beta", 1.0)),
                alpha=float(attention_config.get("alpha", 0.5)),
                epsilon=float(attention_config.get("epsilon", 1e-4)),
            )
        else:
            self.support_attention = None
        self.observation_encoder = ObservationEncoder(
            observation_dim=observation_dim,
            num_attributes=knowledge.num_attributes,
            incidence_mean=incidence_mean,
            incidence_std=incidence_std,
            polarization_order=polarization_order,
            polarization_embedding_dim=polarization_embedding_dim,
            use_polarization=use_polarization,
            visibility_floor=visibility_floor,
            use_scale=use_scale,
            scale_log_mean=scale_log_mean,
            scale_log_std=scale_log_std,
        )
        self.matcher = ObservationConditionedKnowledgeMatcher(
            knowledge, variance_floor=attribute_variance_floor,
            divide_prototype_variance_by_visibility=divide_prototype_variance_by_visibility,
            continuous_matching=continuous_matching,
        )
        self.gate = ReliabilityGate(input_dim=7, hidden_dim=gate_hidden_dim)
        self.attribute_logvar_max = float(attribute_logvar_max)
        self.attribute_variance_floor = float(attribute_variance_floor)
        self.attribute_multiscale = None
        if bool(attention_config.get("multiscale_28", False)):
            if not self.support_attention_enabled:
                raise ValueError("multiscale_28 requires support attention")
            self.attribute_multiscale = MultiscaleAttributeFeatures(
                feature_dim, mid_channels=self.visual_model.attribute_mid_channels
            )

    def _oracle_attributes(
        self,
        override: dict[str, Any],
        continuous_logvar: torch.Tensor,
        categorical_logits: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if "oracle_labels" not in override:
            raise ValueError("Oracle knowledge requires explicit oracle_labels and is non-deployable")
        labels = torch.as_tensor(
            override["oracle_labels"], device=continuous_logvar.device, dtype=torch.long
        )
        if labels.shape != (continuous_logvar.shape[0],):
            raise ValueError("oracle_labels shape mismatch")
        tensors = self.knowledge.base_tensors(continuous_logvar.device)
        mean = tensors["continuous_mean"][labels]
        variance = tensors["continuous_variance"][labels].clamp_min(
            self.attribute_variance_floor
        )
        logvar = variance.log().clamp(
            self.attribute_head.logvar_min, self.attribute_head.logvar_max
        )
        oracle_categorical = {}
        for name, predicted in categorical_logits.items():
            target = tensors["categorical_prototypes"][name][labels]
            logits = torch.full_like(predicted, -12.0)
            logits.scatter_(1, target[:, None].clamp_min(0), 12.0)
            oracle_categorical[name] = logits
        return mean, logvar, oracle_categorical

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Version-1 checkpoints stored the unused pair weights as a buffer.
        state_dict.pop(prefix + "reasoner.pair_weights", None)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _visual_candidates(
        self, logits: torch.Tensor, labels: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        visual = logits.topk(self.candidate_topk, dim=1).indices
        injected = torch.zeros(logits.shape[0], dtype=torch.bool, device=logits.device)
        if labels is None:
            return visual, injected
        if labels.shape != (logits.shape[0],):
            raise ValueError("candidate_labels shape mismatch")
        if torch.any((labels < 0) | (labels >= logits.shape[1])):
            raise ValueError("candidate_labels outside classifier range")
        injected = ~(visual == labels[:, None]).any(dim=1)
        candidates = visual.clone()
        candidates[injected, -1] = labels[injected]
        return candidates, injected

    def _gate_features(
        self,
        visual_logits: torch.Tensor,
        class_knowledge_logits: torch.Tensor,
        continuous_logvar: torch.Tensor,
        visibility: torch.Tensor,
        candidate_indices: torch.Tensor,
    ) -> torch.Tensor:
        probability = visual_logits.softmax(dim=1)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(dim=1)
        entropy = (entropy / math.log(visual_logits.shape[1])).clamp(0, 1)
        top_probability = probability.topk(2, dim=1).values
        visual_margin = (top_probability[:, 0] - top_probability[:, 1]).clamp(0, 1)
        variance = continuous_logvar.exp().mean(dim=1)
        maximum_variance = math.exp(self.attribute_logvar_max) + self.attribute_variance_floor
        normalized_variance = (variance / maximum_variance).clamp(0, 1)
        mean_visibility = visibility.mean(dim=1).clamp(0, 1)
        candidate_knowledge = class_knowledge_logits.gather(1, candidate_indices)
        knowledge_top = candidate_knowledge.topk(2, dim=1).values
        knowledge_margin = torch.tanh((knowledge_top[:, 0] - knowledge_top[:, 1]).abs()).clamp(0, 1)
        agreement = (
            visual_logits.argmax(dim=1) == class_knowledge_logits.argmax(dim=1)
        ).to(visual_logits.dtype)
        centered_knowledge = class_knowledge_logits - class_knowledge_logits.mean(dim=1, keepdim=True)
        separability = torch.tanh(centered_knowledge.abs().mean(dim=1)).clamp(0, 1)
        return torch.stack(
            [
                entropy,
                visual_margin,
                normalized_variance,
                mean_visibility,
                knowledge_margin,
                agreement,
                separability,
            ],
            dim=1,
        )

    def forward(
        self,
        amplitude: torch.Tensor | None = None,
        params: dict[str, Any] | None = None,
        candidate_labels: torch.Tensor | None = None,
        knowledge_override: dict[str, Any] | None = None,
        support_prior: torch.Tensor | None = None,
        binary_support: torch.Tensor | None = None,
        prior_valid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if params is None:
            raise ValueError("Our method requires observation parameters")
        if candidate_labels is not None and not self.training:
            raise ValueError("Ground-truth candidate injection is training-only")
        visual = self.visual_model(amplitude)
        visual_logits = visual["visual_logits"]
        visual_features = visual["visual_features"]
        attention_output = None
        if self.support_attention_enabled:
            if self.support_attention is None or "fused_spatial_map" not in visual:
                raise RuntimeError("support attention requires the ViT patch feature map")
            attribute_map = visual["fused_spatial_map"]
            if self.attribute_multiscale is not None:
                attribute_map = self.attribute_multiscale(
                    attribute_map, visual["amplitude_mid_features"]
                )
            attention_output = self.support_attention(
                attribute_map, support_prior, binary_support, prior_valid
            )
            per_attribute = self.visual_model.feature_norm(attention_output["attribute_features"])
            attributes = self.attribute_head.forward_per_attribute(
                per_attribute,
                list(self.knowledge.continuous_names),
                list(self.knowledge.categorical_names),
            )
        else:
            attributes = self.attribute_head(visual_features)
        attribute_visibility = self.observation_encoder(params)
        if not self.observation_conditioning_enabled:
            attribute_visibility = torch.ones_like(attribute_visibility)
        continuous_mean = attributes["continuous_mean"]
        continuous_logvar = attributes["continuous_logvar"]
        categorical_logits = attributes["categorical_logits"]
        if knowledge_override is not None and knowledge_override.get("mode") == "oracle":
            continuous_mean, continuous_logvar, categorical_logits = self._oracle_attributes(
                knowledge_override, continuous_logvar, categorical_logits
            )
        match = self.matcher(
            continuous_mean,
            continuous_logvar,
            categorical_logits,
            attribute_visibility,
            knowledge_override,
        )
        candidates, injection_needed = self._visual_candidates(
            visual_logits, candidate_labels if self.reasoning_enabled else None
        )
        knowledge_logits = match["class_knowledge_logits"]
        if self.reasoning_enabled:
            correction = knowledge_logits - knowledge_logits.mean(dim=1, keepdim=True)
            active_evidence = match["attribute_reliability"].sum(dim=(1, 2)) > 0
        else:
            correction = torch.zeros_like(visual_logits)
            active_evidence = torch.zeros(
                visual_logits.shape[0], dtype=torch.bool, device=visual_logits.device
            )
        if self.fixed_gate is None:
            gate_features = self._gate_features(
                visual_logits, knowledge_logits, continuous_logvar, attribute_visibility, candidates,
            )
            gate = self.gate(gate_features, active_evidence)
        else:
            gate = torch.full_like(visual_logits[:, :1], self.fixed_gate) * active_evidence[:, None]
        final_logits = visual_logits + gate * correction
        output = {
            "visual_logits": visual_logits,
            "final_logits": final_logits,
            "continuous_mean": continuous_mean,
            "continuous_logvar": continuous_logvar,
            "categorical_logits": categorical_logits,
            "class_knowledge_logits": match["class_knowledge_logits"],
            "per_attribute_evidence": match["per_attribute_evidence"],
            "candidate_indices": candidates,
            "candidate_injection_needed": injection_needed,
            "gate": gate,
        }
        if attention_output is not None:
            output.update({
                name: attention_output[name]
                for name in ("attribute_attention", "aisr", "blr", "outside_support_loss")
            })
        for name, value in output.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
                raise FloatingPointError(f"Non-finite output from our method: {name}")
        return output
