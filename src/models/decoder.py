"""U-Net generator decoder for ClearGen."""
from __future__ import annotations
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import SelfAttentionBlock


class UpBlock(nn.Module):
    """Bilinear upsample + skip-connection concat + conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ClearImageDecoder(nn.Module):
    """
    U-Net decoder consuming fused bottleneck features and skip connections
    from the DegradedImageEncoder.

    Encoder skip channels : [64, 128, 256, 512]  (from s4 → s32)
    Bottleneck input      : 512ch after cross-modal attention
    Output                : 3-ch image in [-1, 1] (Tanh)
    """

    def __init__(self, bottleneck_ch: int = 512,
                 skip_channels: List[int] = None):
        super().__init__()
        if skip_channels is None:
            skip_channels = [64, 128, 256, 512]

        s4, s8, s16, s32 = skip_channels

        # Bottleneck self-attention
        self.bottleneck_attn = SelfAttentionBlock(bottleneck_ch)

        # Upsample blocks: s32 → s16 → s8 → s4 → full
        self.up1 = UpBlock(bottleneck_ch, s16, 256)   # s32 → s16
        self.up2 = UpBlock(256,           s8,  128)   # s16 → s8
        self.up3 = UpBlock(128,           s4,   64)   # s8  → s4
        self.up4 = nn.Sequential(                      # s4  → full (×4)
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.Conv2d(32, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1),
            nn.Tanh(),
        )

    def forward(self, bottleneck: torch.Tensor,
                skips: List[torch.Tensor]) -> torch.Tensor:
        """
        bottleneck : (B, 512, H/32, W/32)
        skips      : [f1 (s4), f2 (s8), f3 (s16), f4 (s32)]
        """
        f1, f2, f3, _ = skips

        x = self.bottleneck_attn(bottleneck)
        x = self.up1(x, f3)
        x = self.up2(x, f2)
        x = self.up3(x, f1)
        x = self.up4(x)
        return self.head(x)
