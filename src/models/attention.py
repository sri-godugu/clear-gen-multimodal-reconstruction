"""Cross-modal attention for fusing degraded image features with radar/LiDAR features."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttention(nn.Module):
    """
    Multi-head cross-attention:
      queries  ← degraded image features
      keys/values ← radar or LiDAR BEV features

    Spatial dimensions of both inputs are flattened so they can differ in
    channel depth but must share the same projected dimension.
    """

    def __init__(self, img_channels: int, modal_channels: int,
                 embed_dim: int = 256, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads   = n_heads

        self.q_proj = nn.Conv2d(img_channels,   embed_dim, 1)
        self.k_proj = nn.Conv2d(modal_channels, embed_dim, 1)
        self.v_proj = nn.Conv2d(modal_channels, embed_dim, 1)
        self.out_proj = nn.Conv2d(embed_dim, img_channels, 1)

        self.norm_img   = nn.GroupNorm(8, img_channels)
        self.norm_modal = nn.GroupNorm(8, modal_channels)
        self.dropout    = nn.Dropout(dropout)

        self.attn = nn.MultiheadAttention(embed_dim, n_heads,
                                           dropout=dropout, batch_first=True)

    def forward(self, img_feat: torch.Tensor,
                modal_feat: torch.Tensor) -> torch.Tensor:
        """
        img_feat   : (B, C_img,   H, W)
        modal_feat : (B, C_modal, H', W')  — may differ in spatial size
        Returns    : (B, C_img, H, W)
        """
        B, _, H, W = img_feat.shape

        # Normalise inputs
        img_feat   = self.norm_img(img_feat)
        modal_feat = self.norm_modal(modal_feat)

        # Align spatial resolution of modal to image
        if modal_feat.shape[2:] != (H, W):
            modal_feat = F.interpolate(modal_feat, size=(H, W),
                                       mode='bilinear', align_corners=False)

        Q = self.q_proj(img_feat)                # (B, D, H, W)
        K = self.k_proj(modal_feat)
        V = self.v_proj(modal_feat)

        # Flatten spatial → sequence
        Q = Q.flatten(2).permute(0, 2, 1)        # (B, H*W, D)
        K = K.flatten(2).permute(0, 2, 1)
        V = V.flatten(2).permute(0, 2, 1)

        attn_out, _ = self.attn(Q, K, V)         # (B, H*W, D)
        attn_out = attn_out.permute(0, 2, 1).reshape(B, self.embed_dim, H, W)
        attn_out = self.dropout(self.out_proj(attn_out))

        return img_feat + attn_out               # residual connection


class SelfAttentionBlock(nn.Module):
    """Lightweight spatial self-attention for decoder bottleneck."""

    def __init__(self, channels: int, n_heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, n_heads, batch_first=True)
        self.out  = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).permute(0, 2, 1)
        h, _ = self.attn(h, h, h)
        h = h.permute(0, 2, 1).reshape(B, C, H, W)
        return x + self.out(h)
