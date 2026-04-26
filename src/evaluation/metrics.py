"""
Perceptual quality metrics for image reconstruction evaluation.

Metrics:
  PSNR   — Peak Signal-to-Noise Ratio (dB)
  SSIM   — Structural Similarity Index
  LPIPS  — Learned Perceptual Image Patch Similarity (lower = better)
  FID    — Fréchet Inception Distance (lower = better)
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# ── PSNR ─────────────────────────────────────────────────────────────────

def compute_psnr(pred: np.ndarray, target: np.ndarray,
                  max_val: float = 1.0) -> float:
    """PSNR in dB. Inputs: HWC float32 in [0, 1]."""
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(20 * np.log10(max_val) - 10 * np.log10(mse))


# ── SSIM ─────────────────────────────────────────────────────────────────

def compute_ssim(pred: np.ndarray, target: np.ndarray,
                  window_size: int = 11, sigma: float = 1.5) -> float:
    """
    Mean SSIM across channels.
    Inputs: HWC float32 in [0, 1].
    """
    C1, C2 = (0.01 * 1.0) ** 2, (0.03 * 1.0) ** 2
    ssims  = []

    for c in range(pred.shape[2] if pred.ndim == 3 else 1):
        p = pred[..., c] if pred.ndim == 3 else pred
        t = target[..., c] if target.ndim == 3 else target

        # Gaussian kernel
        half = window_size // 2
        k1d  = np.exp(-((np.arange(window_size) - half) ** 2) / (2 * sigma ** 2))
        k1d  = k1d / k1d.sum()
        kern = np.outer(k1d, k1d)

        from scipy.ndimage import convolve
        mu1    = convolve(p, kern)
        mu2    = convolve(t, kern)
        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu12   = mu1 * mu2
        sig1   = convolve(p * p, kern) - mu1_sq
        sig2   = convolve(t * t, kern) - mu2_sq
        sig12  = convolve(p * t, kern) - mu12

        num = (2 * mu12 + C1) * (2 * sig12 + C2)
        den = (mu1_sq + mu2_sq + C1) * (sig1 + sig2 + C2)
        ssims.append(float((num / den).mean()))

    return float(np.mean(ssims))


# ── LPIPS (lightweight approximation using VGG) ───────────────────────────

class LPIPSMetric(nn.Module):
    """
    Lightweight LPIPS approximation using VGG-16 intermediate features.
    For full LPIPS, use the official `lpips` package.
    """

    def __init__(self):
        super().__init__()
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        except Exception:
            from torchvision.models import vgg16
            vgg = vgg16(pretrained=False).features

        layers = [3, 8, 15, 22, 29]
        self.slices = nn.ModuleList()
        prev = 0
        for l in layers:
            self.slices.append(nn.Sequential(*list(vgg.children())[prev:l+1]))
            prev = l + 1

        self.lin_layers = nn.ModuleList([
            nn.Conv2d(64,  1, 1, bias=False),
            nn.Conv2d(128, 1, 1, bias=False),
            nn.Conv2d(256, 1, 1, bias=False),
            nn.Conv2d(512, 1, 1, bias=False),
            nn.Conv2d(512, 1, 1, bias=False),
        ])
        # Initialise lin layers to 1/C (mean pooling over channels)
        for lin, sl in zip(self.lin_layers, self.slices):
            C = list(sl.parameters())[-1].shape[0]
            nn.init.constant_(lin.weight, 1.0 / lin.weight.shape[1])

        for p in self.slices.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _normalize(x: torch.Tensor) -> torch.Tensor:
        return x / (x.norm(dim=1, keepdim=True) + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target : (B, 3, H, W) in [0, 1]
        Returns      : scalar LPIPS score
        """
        p = pred   * 2 - 1
        t = target * 2 - 1
        loss = 0.0
        for sl, lin in zip(self.slices, self.lin_layers):
            p = sl(p); t = sl(t)
            diff = (self._normalize(p) - self._normalize(t)) ** 2
            loss = loss + lin(diff).mean()
        return loss / len(self.slices)


# ── FID (Inception statistics) ────────────────────────────────────────────

def _inception_features(images: torch.Tensor) -> np.ndarray:
    """Extract Inception-v3 pool features for FID computation."""
    try:
        from torchvision.models import inception_v3, Inception_V3_Weights
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT,
                              transform_input=False)
    except Exception:
        from torchvision.models import inception_v3
        model = inception_v3(pretrained=False, transform_input=False)
    model.fc = nn.Identity()
    model.eval()

    imgs = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
    with torch.no_grad():
        feats = model(imgs)
    return feats.cpu().numpy()


def compute_fid(real_imgs: List[torch.Tensor],
                 fake_imgs: List[torch.Tensor]) -> float:
    """
    Compute Fréchet Inception Distance between two sets of images.
    Images should be (B, 3, H, W) in [0, 1].
    """
    real = torch.cat(real_imgs, dim=0)
    fake = torch.cat(fake_imgs, dim=0)

    f_real = _inception_features(real)
    f_fake = _inception_features(fake)

    mu_r, mu_f = f_real.mean(0), f_fake.mean(0)
    cov_r = np.cov(f_real.T)
    cov_f = np.cov(f_fake.T)

    from scipy.linalg import sqrtm
    diff    = mu_r - mu_f
    cov_mid = sqrtm(cov_r @ cov_f)
    if np.iscomplexobj(cov_mid):
        cov_mid = cov_mid.real

    fid = float(diff @ diff + np.trace(cov_r + cov_f - 2 * cov_mid))
    return fid


# ── Weather-condition breakdown ───────────────────────────────────────────

def metrics_per_condition(results: List[dict]) -> dict:
    """
    Aggregate per-sample metric dicts by weather condition.

    Each result dict must have keys: 'condition', 'psnr', 'ssim', 'lpips'.
    Returns per-condition mean + std.
    """
    from collections import defaultdict
    grouped: dict = defaultdict(list)
    for r in results:
        grouped[r.get('condition', 'unknown')].append(r)

    summary = {}
    for cond, items in grouped.items():
        psnrs  = [r['psnr']  for r in items]
        ssims  = [r['ssim']  for r in items]
        lpips_ = [r['lpips'] for r in items]
        summary[cond] = {
            'n':          len(items),
            'psnr_mean':  round(float(np.mean(psnrs)),  3),
            'psnr_std':   round(float(np.std(psnrs)),   3),
            'ssim_mean':  round(float(np.mean(ssims)),  4),
            'ssim_std':   round(float(np.std(ssims)),   4),
            'lpips_mean': round(float(np.mean(lpips_)), 4),
            'lpips_std':  round(float(np.std(lpips_)),  4),
        }
    return summary
