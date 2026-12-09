"""Single-channel ViT-B/16 encoder for FAIR-CSAR amplitude images."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16


class AmplitudeViTEncoder(nn.Module):
    """ViT-B/16 with a one-channel patch embedding and accessible tokens."""

    def __init__(self, pretrained: bool = True, image_size: int = 224):
        super().__init__()
        assert image_size == 224, "torchvision ViT-B/16 baseline expects 224x224 input"
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = vit_b_16(weights=weights, image_size=image_size)
        old_patch = self.vit.conv_proj
        new_patch = nn.Conv2d(
            1,
            old_patch.out_channels,
            kernel_size=old_patch.kernel_size,
            stride=old_patch.stride,
            padding=old_patch.padding,
            bias=old_patch.bias is not None,
        )
        with torch.no_grad():
            new_patch.weight.copy_(old_patch.weight.mean(dim=1, keepdim=True))
            if old_patch.bias is not None:
                new_patch.bias.copy_(old_patch.bias)
        self.vit.conv_proj = new_patch

    def forward(self, amplitude: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        vit = self.vit
        patches = vit._process_input(amplitude)
        cls_tokens = vit.class_token.expand(amplitude.shape[0], -1, -1)
        tokens = torch.cat((cls_tokens, patches), dim=1)
        tokens = vit.encoder.dropout(tokens + vit.encoder.pos_embedding)
        for index, block in enumerate(vit.encoder.layers):
            tokens = block(tokens)
            if index == 5:
                mid_features = tokens[:, 1:].transpose(1, 2).reshape(-1, 768, 14, 14)
        tokens = vit.encoder.ln(tokens)
        patch_features = tokens[:, 1:].transpose(1, 2).reshape(-1, 768, 14, 14)
        return tokens[:, 0], patch_features, mid_features
