"""PatchGAN discriminator for adversarial training."""
from __future__ import annotations
import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """
    70×70 PatchGAN discriminator (Isola et al., pix2pix).
    Takes (degraded | generated/real) concatenation as input.
    """

    def __init__(self, in_channels: int = 6, n_filters: int = 64, n_layers: int = 3):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, n_filters, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        nf = n_filters
        for i in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            stride = 1 if i == n_layers - 1 else 2
            layers += [
                nn.Conv2d(nf_prev, nf, 4, stride, 1, bias=False),
                nn.BatchNorm2d(nf),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        layers += [
            nn.Conv2d(nf, 1, 4, 1, 1),   # patch output map
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, degraded: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        """Concatenate condition and target along channel dimension."""
        x = torch.cat([degraded, target], dim=1)
        return self.model(x)


class MultiScaleDiscriminator(nn.Module):
    """
    Two PatchGAN discriminators operating at different scales.
    Improves coverage of both fine textures and global structure.
    """

    def __init__(self, in_channels: int = 6):
        super().__init__()
        self.D1 = PatchGANDiscriminator(in_channels, n_filters=64,  n_layers=3)
        self.D2 = PatchGANDiscriminator(in_channels, n_filters=64,  n_layers=3)
        self.down = nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False)

    def forward(self, degraded: torch.Tensor,
                target: torch.Tensor):
        d1 = self.D1(degraded, target)
        d2 = self.D2(self.down(degraded), self.down(target))
        return [d1, d2]
