"""Tests for ClearGen model components."""
import pytest
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models.attention import CrossModalAttention, SelfAttentionBlock
from src.models.encoder import DegradedImageEncoder, RadarBEVEncoder, LiDARBEVEncoder
from src.models.decoder import ClearImageDecoder
from src.models.discriminator import PatchGANDiscriminator, MultiScaleDiscriminator
from src.models.cleargen import ClearGen


B, H, W = 2, 128, 128


class TestCrossModalAttention:
    def test_output_shape(self):
        attn = CrossModalAttention(img_channels=512, modal_channels=256,
                                    embed_dim=128, n_heads=4)
        img   = torch.randn(B, 512, 8, 8)
        modal = torch.randn(B, 256, 6, 6)
        out   = attn(img, modal)
        assert out.shape == img.shape

    def test_residual_preserved(self):
        attn = CrossModalAttention(64, 64, embed_dim=64, n_heads=4)
        x    = torch.zeros(1, 64, 4, 4)
        m    = torch.zeros(1, 64, 4, 4)
        out  = attn(x, m)
        assert out.shape == x.shape


class TestEncoders:
    def test_image_encoder_shapes(self):
        enc  = DegradedImageEncoder(in_channels=3)
        x    = torch.randn(B, 3, H, W)
        feats = enc(x)
        assert len(feats) == 4
        # stride 4, 8, 16, 32
        for f, exp_h in zip(feats, [H//4, H//8, H//16, H//32]):
            assert f.shape[2] == exp_h

    def test_radar_encoder_shape(self):
        enc = RadarBEVEncoder(in_channels=1, out_channels=256)
        x   = torch.randn(B, 1, H, W)
        out = enc(x)
        assert out.shape[0] == B
        assert out.shape[1] == 256

    def test_lidar_encoder_shape(self):
        enc = LiDARBEVEncoder(in_channels=3, out_channels=256)
        x   = torch.randn(B, 3, H, W)
        out = enc(x)
        assert out.shape[1] == 256


class TestDecoder:
    def _fake_skips(self):
        return [
            torch.randn(B, 64,  H//4,  W//4),
            torch.randn(B, 128, H//8,  W//8),
            torch.randn(B, 256, H//16, W//16),
            torch.randn(B, 512, H//32, W//32),
        ]

    def test_output_shape(self):
        dec  = ClearImageDecoder(bottleneck_ch=512)
        bn   = torch.randn(B, 512, H//32, W//32)
        out  = dec(bn, self._fake_skips())
        assert out.shape == (B, 3, H, W)

    def test_output_range(self):
        dec = ClearImageDecoder(bottleneck_ch=512)
        bn  = torch.randn(B, 512, H//32, W//32)
        out = dec(bn, self._fake_skips())
        assert out.min() >= -1.0 - 1e-5
        assert out.max() <=  1.0 + 1e-5


class TestDiscriminator:
    def test_patchgan_output_shape(self):
        D   = PatchGANDiscriminator(in_channels=6, n_filters=32, n_layers=3)
        deg = torch.randn(B, 3, H, W)
        tgt = torch.randn(B, 3, H, W)
        out = D(deg, tgt)
        assert out.ndim == 4
        assert out.shape[0] == B

    def test_multiscale_returns_list(self):
        D   = MultiScaleDiscriminator(in_channels=6)
        deg = torch.randn(B, 3, H, W)
        tgt = torch.randn(B, 3, H, W)
        outs = D(deg, tgt)
        assert isinstance(outs, list)
        assert len(outs) == 2


class TestClearGen:
    def test_radar_forward(self):
        model = ClearGen(modal='radar', radar_in_ch=1)
        deg   = torch.randn(B, 3, H, W)
        bev   = torch.randn(B, 1, H, W)
        out   = model(deg, bev)
        assert out.shape == (B, 3, H, W)
        assert out.min() >= -1.0 - 1e-5

    def test_lidar_forward(self):
        model = ClearGen(modal='lidar', lidar_in_ch=3)
        deg   = torch.randn(B, 3, H, W)
        bev   = torch.randn(B, 3, H, W)
        out   = model(deg, bev)
        assert out.shape == (B, 3, H, W)

    def test_inference_range(self):
        model = ClearGen(modal='radar')
        deg   = torch.randn(1, 3, H, W)
        bev   = torch.randn(1, 1, H, W)
        out   = model.inference(deg, bev)
        assert out.min() >= 0.0 - 1e-5
        assert out.max() <= 1.0 + 1e-5

    def test_parameter_count_keys(self):
        model = ClearGen(modal='radar')
        pc    = model.parameter_count()
        for k in ('total', 'image_encoder', 'modal_encoder', 'decoder'):
            assert k in pc
            assert pc[k] > 0
