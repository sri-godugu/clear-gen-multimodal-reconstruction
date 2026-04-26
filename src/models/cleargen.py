"""
ClearGen: Cross-modal generative reconstruction model.

Generates clear RGB images from weather-degraded inputs using auxiliary
radar (RADIATE) or LiDAR (NuScenes) BEV maps to guide reconstruction.

Architecture:
  DegradedImageEncoder  →  multi-scale image features
  RadarBEVEncoder /
  LiDARBEVEncoder       →  modal feature map
  CrossModalAttention   →  fused bottleneck
  ClearImageDecoder     →  clean RGB output (Tanh, range [-1, 1])
"""
from __future__ import annotations
from typing import Literal

import torch
import torch.nn as nn

from .encoder import DegradedImageEncoder, RadarBEVEncoder, LiDARBEVEncoder
from .decoder import ClearImageDecoder
from .attention import CrossModalAttention


ModalType = Literal['radar', 'lidar']


class ClearGen(nn.Module):

    def __init__(self, modal: ModalType = 'radar',
                 radar_in_ch: int = 1,
                 lidar_in_ch: int = 3,
                 img_in_ch:   int = 3,
                 embed_dim:   int = 256,
                 n_heads:     int = 8):
        super().__init__()
        self.modal = modal

        self.image_encoder = DegradedImageEncoder(in_channels=img_in_ch)

        if modal == 'radar':
            self.modal_encoder = RadarBEVEncoder(in_channels=radar_in_ch,
                                                  out_channels=embed_dim)
        else:
            self.modal_encoder = LiDARBEVEncoder(in_channels=lidar_in_ch,
                                                  out_channels=embed_dim)

        # Cross-modal attention at the bottleneck (s32, 512ch image features)
        self.cross_attn = CrossModalAttention(
            img_channels=512,
            modal_channels=embed_dim,
            embed_dim=embed_dim,
            n_heads=n_heads,
        )

        self.decoder = ClearImageDecoder(
            bottleneck_ch=512,
            skip_channels=self.image_encoder.out_channels,
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, degraded: torch.Tensor,
                modal_bev: torch.Tensor) -> torch.Tensor:
        """
        degraded  : (B, 3,       H, W)  — weather-degraded RGB image
        modal_bev : (B, C_modal, H, W)  — radar or LiDAR BEV map
        Returns   : (B, 3, H, W)  clean reconstruction in [-1, 1]
        """
        skips        = self.image_encoder(degraded)          # [s4, s8, s16, s32]
        modal_feat   = self.modal_encoder(modal_bev)          # (B, D, h, w)
        bottleneck   = self.cross_attn(skips[-1], modal_feat) # (B, 512, H/32, W/32)
        clear        = self.decoder(bottleneck, skips)
        return clear

    @torch.no_grad()
    def inference(self, degraded: torch.Tensor,
                  modal_bev: torch.Tensor) -> torch.Tensor:
        """Returns reconstructed image in [0, 1] for display."""
        self.eval()
        out = self.forward(degraded, modal_bev)
        return (out * 0.5 + 0.5).clamp(0, 1)

    def parameter_count(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        enc   = sum(p.numel() for p in self.image_encoder.parameters())
        modal = sum(p.numel() for p in self.modal_encoder.parameters())
        dec   = sum(p.numel() for p in self.decoder.parameters())
        return {
            'total':         total,
            'image_encoder': enc,
            'modal_encoder': modal,
            'decoder':       dec,
        }
