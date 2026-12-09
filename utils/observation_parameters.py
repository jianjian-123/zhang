"""Encode observation angles for our method with optional polarization and physical scale."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def _float_batch(value: Any, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        result = value.to(device=device, dtype=torch.float32)
    else:
        result = torch.as_tensor(value, device=device, dtype=torch.float32)
    if result.ndim == 0:
        result = result.unsqueeze(0)
    if result.ndim != 1:
        raise ValueError(f"Expected a one-dimensional metadata batch, received {result.shape}")
    if not torch.isfinite(result).all():
        raise ValueError("Observation metadata contains NaN/Inf")
    return result


def prepare_observation_parameters(
    params: dict[str, Any],
    *,
    incidence_mean: float,
    incidence_std: float,
    polarization_order: Sequence[str],
    device: torch.device | str,
    use_scale: bool = False,
    use_polarization: bool = True,
) -> dict[str, torch.Tensor]:
    """Encode attitude periodically, standardize incidence, and index polarization."""

    required = {"attitude_angle_deg", "incidence_angle_deg"}
    if use_polarization:
        required.add("polarization")
    missing = required - set(params)
    if missing:
        raise KeyError(f"Missing required observation parameters: {sorted(missing)}")
    if incidence_std <= 0:
        raise ValueError("Training-only incidence std must be positive")
    order = tuple(polarization_order)
    if not order or len(order) != len(set(order)):
        raise ValueError("Polarization order must be non-empty and unique")
    device = torch.device(device)
    attitude = _float_batch(params["attitude_angle_deg"], device)
    incidence = _float_batch(params["incidence_angle_deg"], device)
    if attitude.shape != incidence.shape:
        raise ValueError("Attitude and incidence batch sizes differ")
    radians = torch.deg2rad(torch.remainder(attitude, 360.0))
    periodic = torch.stack((torch.sin(radians), torch.cos(radians)), dim=1)
    standardized_incidence = ((incidence - incidence_mean) / incidence_std).unsqueeze(1)

    result = {
        "attitude_sin_cos": periodic,
        "standardized_incidence": standardized_incidence,
    }
    if use_polarization:
        polarization = params["polarization"]
        if isinstance(polarization, str):
            values = [polarization]
        elif isinstance(polarization, torch.Tensor):
            raise TypeError("Polarization must be a string or a sequence of strings")
        else:
            values = list(polarization)
        if len(values) != attitude.shape[0] or any(not isinstance(value, str) for value in values):
            raise ValueError("Polarization batch must contain one string per sample")
        unknown_index = order.index("__UNK__") if "__UNK__" in order else None
        indices = []
        for value in values:
            if value in order:
                indices.append(order.index(value))
            elif unknown_index is not None:
                indices.append(unknown_index)
            else:
                raise ValueError(f"Unknown polarization {value!r}; configured order is {order}")
        result["polarization_index"] = torch.tensor(indices, device=device, dtype=torch.long)
    if use_scale:
        required_scale = {"input_azimuth_m_per_pixel", "input_ground_range_m_per_pixel"}
        missing_scale = required_scale - set(params)
        if missing_scale:
            raise KeyError(f"Missing scale metadata: {sorted(missing_scale)}")
        azimuth = _float_batch(params["input_azimuth_m_per_pixel"], device)
        ground = _float_batch(params["input_ground_range_m_per_pixel"], device)
        if azimuth.shape != attitude.shape or ground.shape != attitude.shape:
            raise ValueError("Scale and angle batch sizes differ")
        if torch.any(azimuth <= 0) or torch.any(ground <= 0):
            raise ValueError("Input metres-per-pixel must be positive")
        result["log_input_scale"] = torch.stack((azimuth.log(), ground.log()), dim=1)
    return result
