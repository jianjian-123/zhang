"""Amplitude-only CLS classifier with ViT-derived attribute maps.

The 28x28 intermediate map is interpolated from block-6 14x14 tokens;
it contains no extra spatial detail and never consumes I/Q.
"""
import torch
from torch import nn
import torch.nn.functional as F

from .amplitude_encoder import AmplitudeViTEncoder


class PureViTVisual(nn.Module):
    attribute_mid_channels = 768

    def __init__(self, num_classes, amplitude_pretrained=True):
        super().__init__()
        self.amplitude_encoder = AmplitudeViTEncoder(pretrained=amplitude_pretrained)
        self.amplitude_encoder.vit.heads = nn.Identity()
        self.classifier = nn.Linear(768, num_classes)
        # Attribute normalization only: CLS classification bypasses this module.
        self.feature_norm = nn.LayerNorm(768)

    def forward(self, amplitude: torch.Tensor) -> dict[str, torch.Tensor]:
        features, patch_features, mid_features = self.amplitude_encoder(amplitude)
        return {
            "visual_logits": self.classifier(features),
            "visual_features": features,
            "fused_spatial_map": patch_features,
            "amplitude_mid_features": F.interpolate(
                mid_features, size=(28, 28), mode="bilinear", align_corners=False
            ),
        }
