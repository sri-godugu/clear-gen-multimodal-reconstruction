"""Image and modal (radar/LiDAR) encoders for ClearGen."""
from __future__ import annotations
from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Shared building blocks ────────────────────────────────────────────────

class ConvBnRelu(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBnRelu(ch, ch),
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.conv(x))


# ── Degraded image encoder ────────────────────────────────────────────────

class DegradedImageEncoder(nn.Module):
    """
    ResNet-34-style encoder.
    Returns multi-scale features at strides [1, 2, 4, 8, 16].
    Used by the U-Net decoder for skip connections.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.stem = nn.Sequential(             # stride 2  → 1/2
            ConvBnRelu(in_channels, 64, k=7, s=2, p=3),
            nn.MaxPool2d(3, stride=2, padding=1),   # stride 2 → 1/4
        )
        self.layer1 = self._make_layer(64,  64,  n=3)          # 1/4
        self.layer2 = self._make_layer(64,  128, n=4, stride=2)  # 1/8
        self.layer3 = self._make_layer(128, 256, n=6, stride=2)  # 1/16
        self.layer4 = self._make_layer(256, 512, n=3, stride=2)  # 1/32

    @staticmethod
    def _make_layer(in_ch, out_ch, n, stride=1):
        layers = [ConvBnRelu(in_ch, out_ch, s=stride)]
        for _ in range(n - 1):
            layers.append(ResBlock(out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Returns [s4, s8, s16, s32] feature maps."""
        x  = self.stem(x)          # 1/4 (64ch after MaxPool)
        f1 = self.layer1(x)        # 1/4,  64ch
        f2 = self.layer2(f1)       # 1/8,  128ch
        f3 = self.layer3(f2)       # 1/16, 256ch
        f4 = self.layer4(f3)       # 1/32, 512ch
        return [f1, f2, f3, f4]

    @property
    def out_channels(self) -> List[int]:
        return [64, 128, 256, 512]


# ── Radar BEV encoder (RADIATE) ───────────────────────────────────────────

class RadarBEVEncoder(nn.Module):
    """
    Encodes a polar/Cartesian radar BEV map (1 or 2 channels).
    Outputs a single feature map at 1/8 scale for cross-modal attention.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            ConvBnRelu(in_channels,  32,  k=7, s=2, p=3),
            ResBlock(32),
            ConvBnRelu(32,  64,  s=2),
            ResBlock(64),
            ConvBnRelu(64,  128, s=2),
            ResBlock(128),
            nn.Conv2d(128, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── LiDAR BEV encoder (NuScenes) ─────────────────────────────────────────

class LiDARBEVEncoder(nn.Module):
    """
    Encodes a stacked LiDAR BEV density + height map (typically 2–5 channels).
    Same architecture as radar encoder; tuned for denser point clouds.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            ConvBnRelu(in_channels,  32,  k=5, s=2, p=2),
            ResBlock(32),
            ConvBnRelu(32,  64,  s=2),
            ResBlock(64),
            ResBlock(64),
            ConvBnRelu(64,  128, s=2),
            ResBlock(128),
            nn.Conv2d(128, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
