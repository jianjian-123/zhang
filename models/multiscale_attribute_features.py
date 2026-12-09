"""Attribute-only spatial fusion; the visual classifier remains unchanged."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class MultiscaleAttributeFeatures(nn.Module):
    def __init__(self, feature_dim=768, mid_channels=128):
        super().__init__()
        self.mid_projection = nn.Conv2d(mid_channels, feature_dim, 1)
        self.deep_projection = nn.Conv2d(feature_dim, feature_dim, 1)

    def forward(self, deep: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
        if mid.shape[-2:] != (28, 28) or deep.shape[-2:] != (14, 14):
            raise ValueError('Attribute multiscale branch expects 14x14 deep and 28x28 intermediate maps')
        high = F.interpolate(self.deep_projection(deep), size=mid.shape[-2:],
                             mode='bilinear', align_corners=False)
        return F.gelu((self.mid_projection(mid) + high) / math.sqrt(2.0))
