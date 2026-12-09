"""Observation-condition encoder, optionally conditioned on physical image scale."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from utils.observation_parameters import prepare_observation_parameters


class ObservationEncoder(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        num_attributes: int,
        incidence_mean: float,
        incidence_std: float,
        polarization_order: list[str] | tuple[str, ...],
        polarization_embedding_dim: int = 8,
        visibility_floor: float = 0.05,
        use_scale: bool = False,
        scale_log_mean: tuple[float, float] = (0.0, 0.0),
        scale_log_std: tuple[float, float] = (1.0, 1.0),
        use_polarization: bool = True,
    ):
        super().__init__()
        if observation_dim <= 0 or num_attributes <= 0 or polarization_embedding_dim <= 0:
            raise ValueError("Encoder dimensions must be positive")
        if incidence_std <= 0 or not 0.0 <= visibility_floor < 1.0:
            raise ValueError("Invalid incidence statistics or visibility floor")
        order = tuple(polarization_order)
        if not order or len(order) != len(set(order)):
            raise ValueError("Polarization order must be non-empty and unique")
        self.polarization_order = order
        self.visibility_floor = float(visibility_floor)
        self.use_scale = bool(use_scale)
        self.use_polarization = bool(use_polarization)
        self.register_buffer("incidence_mean", torch.tensor(float(incidence_mean)))
        self.register_buffer("incidence_std", torch.tensor(float(incidence_std)))
        self.polarization_embedding = (
            nn.Embedding(len(order), polarization_embedding_dim) if self.use_polarization else None
        )
        input_dim = 3 + (polarization_embedding_dim if self.use_polarization else 0)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, observation_dim),
            nn.GELU(),
            nn.LayerNorm(observation_dim),
        )
        if len(scale_log_mean) != 2 or len(scale_log_std) != 2:
            raise ValueError("Scale statistics must contain azimuth and ground-range values")
        if any(float(value) <= 0 for value in scale_log_std):
            raise ValueError("Scale log standard deviations must be positive")
        self.register_buffer("scale_log_mean", torch.tensor(scale_log_mean, dtype=torch.float32))
        self.register_buffer("scale_log_std", torch.tensor(scale_log_std, dtype=torch.float32))
        self.scale_encoder = (
            nn.Sequential(
                nn.Linear(2, observation_dim),
                nn.LayerNorm(observation_dim),
                nn.GELU(),
            )
            if self.use_scale
            else None
        )
        self.visibility_head = nn.Linear(observation_dim, num_attributes)

    def get_extra_state(self) -> dict[str, object]:
        state: dict[str, object] = {"polarization_order": self.polarization_order}
        if not self.use_polarization:
            state["use_polarization"] = False
        return state

    def set_extra_state(self, state: dict[str, object]) -> None:
        if bool(state.get("use_polarization", True)) != self.use_polarization:
            raise ValueError("Checkpoint use_polarization does not match this encoder")
        restored = tuple(state["polarization_order"])
        if restored != self.polarization_order:
            raise ValueError(
                f"Checkpoint polarization order {restored} does not match {self.polarization_order}"
            )

    def encode_parameters(
        self, params: dict[str, Any], device: torch.device | str | None = None
    ) -> dict[str, torch.Tensor]:
        device = torch.device(device or self.incidence_mean.device)
        return prepare_observation_parameters(
            params,
            incidence_mean=float(self.incidence_mean),
            incidence_std=float(self.incidence_std),
            polarization_order=self.polarization_order,
            device=device,
            use_scale=self.use_scale,
            use_polarization=self.use_polarization,
        )

    def forward(self, params: dict[str, Any]) -> torch.Tensor:
        encoded = self.encode_parameters(params)
        parts = [encoded["attitude_sin_cos"], encoded["standardized_incidence"]]
        if self.use_polarization:
            parts.append(self.polarization_embedding(encoded["polarization_index"]))
        raw = torch.cat(parts, dim=1)
        embedding = self.encoder(raw)
        if self.use_scale:
            scale = (encoded["log_input_scale"] - self.scale_log_mean) / self.scale_log_std
            embedding = embedding + self.scale_encoder(scale)
        visibility = self.visibility_floor + (1.0 - self.visibility_floor) * torch.sigmoid(
            self.visibility_head(embedding)
        )
        if not torch.isfinite(embedding).all() or not torch.isfinite(visibility).all():
            raise FloatingPointError("Non-finite observation encoding")
        return visibility
