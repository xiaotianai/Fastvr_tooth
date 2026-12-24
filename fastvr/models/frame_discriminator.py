"""Spectral-normalized frame discriminator for Stage 2 video restoration."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils import spectral_norm


class FrameDiscriminator(nn.Module):
    """Patch discriminator that judges full restored frames at multiple scales."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        channels = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 8,
        )
        blocks = []
        in_channels = 3
        for out_channels in channels:
            blocks.append(
                nn.Sequential(
                    spectral_norm(
                        nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                        )
                    ),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.patch_logit = spectral_norm(
            nn.Conv2d(channels[-1], 1, kernel_size=3, padding=1)
        )
        self.global_logit = spectral_norm(nn.Linear(channels[-1], 1))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        value = frames
        for block in self.blocks:
            value = block(value)
        patch_logits = self.patch_logit(value)
        global_features = torch.nn.functional.adaptive_avg_pool2d(value, 1).flatten(1)
        global_logits = self.global_logit(global_features)[:, :, None, None]
        return patch_logits + global_logits
