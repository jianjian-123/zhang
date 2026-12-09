"""Convert FAIR-CSAR crops and their shared support maps to model inputs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _square_padding(height: int, width: int) -> tuple[int, int, int, int]:
    side = max(height, width)
    top = (side - height) // 2
    left = (side - width) // 2
    return left, side - width - left, top, side - height - top


def amplitude_to_model_input(
    matrix: np.ndarray,
    amplitude_mode: str,
    amplitude_low: float,
    amplitude_high: float,
    image_size: int,
    *,
    geometry_mode: str,
    incidence_angle_deg: float,
    slant_range_pixel_spacing_m: float = 0.56,
    azimuth_pixel_spacing_m: float = 0.56,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return a normalized amplitude image and the two input pixel spacings."""
    assert amplitude_mode in {"amplitude", "log_amplitude"}
    assert amplitude_high > amplitude_low and image_size > 0
    assert matrix.dtype == np.complex64 and matrix.ndim == 2
    if geometry_mode not in {"legacy", "metric_square"}:
        raise ValueError("geometry_mode must be 'legacy' or 'metric_square'")
    metric_square = geometry_mode == "metric_square"
    valid_incidence = 0.0 < incidence_angle_deg < 90.0
    if metric_square:
        if not valid_incidence:
            raise ValueError("metric_square requires incidence_angle_deg in (0, 90)")
        if slant_range_pixel_spacing_m <= 0 or azimuth_pixel_spacing_m <= 0:
            raise ValueError("pixel spacings must be positive")
    assert np.isfinite(matrix.real).all() and np.isfinite(matrix.imag).all()

    height, width = matrix.shape
    power = torch.from_numpy(np.stack((matrix.real, matrix.imag))).square().sum(dim=0)
    mean_power = power.mean()
    assert mean_power > 0 and torch.isfinite(mean_power)
    amplitude = power.sqrt()
    if amplitude_mode == "log_amplitude":
        amplitude = torch.log1p(amplitude)
    amplitude = ((amplitude - amplitude_low) / (amplitude_high - amplitude_low)).clamp(0.0, 1.0)
    if metric_square:
        amplitude = F.pad(amplitude, _square_padding(height, width), value=0.0)
    amplitude = F.interpolate(
        amplitude[None, None], size=(image_size, image_size), mode="bilinear", align_corners=False
    )[0]

    ground_range_spacing = (
        float(slant_range_pixel_spacing_m) / np.sin(np.deg2rad(incidence_angle_deg))
        if valid_incidence else -1.0
    )
    if metric_square:
        scale = float(max(height, width)) / float(image_size)
        azimuth_spacing = float(azimuth_pixel_spacing_m) * scale
        ground_spacing = float(ground_range_spacing) * scale
    else:
        azimuth_spacing = float(azimuth_pixel_spacing_m) * float(height) / float(image_size)
        ground_spacing = (
            float(ground_range_spacing) * float(width) / float(image_size)
            if ground_range_spacing > 0 else -1.0
        )
    return amplitude, {
        "input_azimuth_m_per_pixel": azimuth_spacing,
        "input_ground_range_m_per_pixel": ground_spacing,
    }


def support_prior_to_model_inputs(
    prior: np.ndarray,
    binary: np.ndarray | None,
    image_size: int,
    *,
    geometry_mode: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply the image geometry to soft support and any requested binary support."""
    prior = np.asarray(prior, dtype=np.float32)
    if prior.ndim != 2 or not np.isfinite(prior).all():
        raise ValueError("M/B must be finite paired 2-D arrays")
    soft = torch.from_numpy(np.clip(prior, 0.0, 1.0))[None]
    hard = None
    if binary is not None:
        binary = np.asarray(binary, dtype=np.float32)
        if binary.shape != prior.shape:
            raise ValueError("M/B must be finite paired 2-D arrays")
        hard = torch.from_numpy((binary > 0.5).astype(np.float32))[None]
    if geometry_mode == "metric_square":
        padding = _square_padding(*prior.shape)
        soft = F.pad(soft, padding, value=0.0)
        if hard is not None:
            hard = F.pad(hard, padding, value=0.0)
    elif geometry_mode != "legacy":
        raise ValueError("geometry_mode must be 'legacy' or 'metric_square'")
    soft = F.interpolate(soft[None], (image_size, image_size), mode="bilinear", align_corners=False)[0]
    if hard is not None:
        hard = F.interpolate(hard[None], (image_size, image_size), mode="nearest")[0]
        hard = (hard > 0.5).float()
    return soft.clamp(0.0, 1.0).float(), hard
