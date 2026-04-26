"""
Loss functions for ClearGen training.

Combined objective:
  L = λ_L1 * L_pixel  +  λ_perc * L_perceptual  +  λ_adv * L_adversarial
    + λ_fm  * L_feature_matching

Reference:
  Wang et al., "High-Resolution Image Synthesis and Semantic Manipulation
  with Conditional GANs", CVPR 2018.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# ── VGG perceptual feature extractor ─────────────────────────────────────

class VGGFeatureExtractor(nn.Module):
    """Extract intermediate VGG-16 features for perceptual loss."""

    def __init__(self, layers: List[int] = None):
        super().__init__()
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.DEFAULT).features
        except Exception:
            from torchvision.models import vgg16
            vgg = vgg16(pretrained=False).features

        if layers is None:
            layers = [3, 8, 15, 22]    # relu1_2, relu2_2, relu3_3, relu4_3

        self.slices = nn.ModuleList()
        prev = 0
        for l in sorted(layers):
            self.slices.append(nn.Sequential(*list(vgg.children())[prev:l+1]))
            prev = l + 1

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = []
        for s in self.slices:
            x = s(x)
            feats.append(x)
        return feats


# ── Individual losses ─────────────────────────────────────────────────────

class PixelLoss(nn.Module):
    def __init__(self, mode: str = 'l1'):
        super().__init__()
        self.fn = nn.L1Loss() if mode == 'l1' else nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.fn(pred, target)


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.vgg = VGGFeatureExtractor()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # VGG expects [0, 1] input; our tensors are in [-1, 1]
        p = pred   * 0.5 + 0.5
        t = target * 0.5 + 0.5
        f_pred   = self.vgg(p)
        f_target = self.vgg(t)
        loss = sum(F.l1_loss(fp, ft) for fp, ft in zip(f_pred, f_target))
        return loss / len(f_pred)


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss (1 - SSIM)."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.ws = window_size
        kernel  = self._gaussian_kernel(window_size, sigma)
        self.register_buffer('kernel', kernel)

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) - size // 2
        g1d    = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g1d    = g1d / g1d.sum()
        k2d    = g1d[:, None] * g1d[None, :]
        return k2d[None, None]   # (1, 1, ws, ws)

    def _ssim(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        k = self.kernel.expand(x.shape[1], 1, -1, -1)
        mu_x = F.conv2d(x, k, groups=x.shape[1], padding=self.ws // 2)
        mu_y = F.conv2d(y, k, groups=y.shape[1], padding=self.ws // 2)
        mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
        sig_x  = F.conv2d(x*x, k, groups=x.shape[1], padding=self.ws//2) - mu_x2
        sig_y  = F.conv2d(y*y, k, groups=y.shape[1], padding=self.ws//2) - mu_y2
        sig_xy = F.conv2d(x*y, k, groups=x.shape[1], padding=self.ws//2) - mu_xy
        num = (2*mu_xy + C1) * (2*sig_xy + C2)
        den = (mu_x2 + mu_y2 + C1) * (sig_x + sig_y + C2)
        return (num / den).mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred   * 0.5 + 0.5
        t = target * 0.5 + 0.5
        return 1.0 - self._ssim(p, t)


class AdversarialLoss(nn.Module):
    """LSGAN adversarial loss (mse-based, more stable than BCE)."""

    def generator_loss(self, fake_preds) -> torch.Tensor:
        if isinstance(fake_preds, list):
            return sum(F.mse_loss(p, torch.ones_like(p)) for p in fake_preds) / len(fake_preds)
        return F.mse_loss(fake_preds, torch.ones_like(fake_preds))

    def discriminator_loss(self, real_preds, fake_preds) -> torch.Tensor:
        if isinstance(real_preds, list):
            loss = 0
            for r, f in zip(real_preds, fake_preds):
                loss += F.mse_loss(r, torch.ones_like(r)) + F.mse_loss(f, torch.zeros_like(f))
            return loss / len(real_preds)
        return (F.mse_loss(real_preds, torch.ones_like(real_preds)) +
                F.mse_loss(fake_preds, torch.zeros_like(fake_preds)))


class FeatureMatchingLoss(nn.Module):
    """Intermediate discriminator feature matching (Wang et al.)."""

    @staticmethod
    def forward(real_feats: List[torch.Tensor],
                fake_feats: List[torch.Tensor]) -> torch.Tensor:
        loss = sum(F.l1_loss(f, r.detach())
                   for r, f in zip(real_feats, fake_feats))
        return loss / len(real_feats)


# ── Combined generator loss ───────────────────────────────────────────────

class ClearGenLoss(nn.Module):

    def __init__(self,
                 lambda_l1:   float = 10.0,
                 lambda_perc: float = 5.0,
                 lambda_adv:  float = 1.0,
                 lambda_ssim: float = 2.0,
                 lambda_fm:   float = 4.0):
        super().__init__()
        self.pixel     = PixelLoss('l1')
        self.perceptual = PerceptualLoss()
        self.ssim      = SSIMLoss()
        self.adv       = AdversarialLoss()
        self.fm        = FeatureMatchingLoss()

        self.w_l1   = lambda_l1
        self.w_perc = lambda_perc
        self.w_adv  = lambda_adv
        self.w_ssim = lambda_ssim
        self.w_fm   = lambda_fm

    def generator_loss(self, pred, target, fake_d_preds,
                        real_feats=None, fake_feats=None) -> dict:
        l1   = self.pixel(pred, target)
        perc = self.perceptual(pred, target)
        ssim = self.ssim(pred, target)
        adv  = self.adv.generator_loss(fake_d_preds)
        fm   = (self.fm(real_feats, fake_feats)
                if real_feats and fake_feats else torch.tensor(0.0))

        total = (self.w_l1   * l1   +
                 self.w_perc * perc +
                 self.w_ssim * ssim +
                 self.w_adv  * adv  +
                 self.w_fm   * fm)

        return {'total': total, 'l1': l1, 'perceptual': perc,
                'ssim': ssim, 'adversarial': adv, 'feature_matching': fm}

    def discriminator_loss(self, real_preds, fake_preds) -> torch.Tensor:
        return self.adv.discriminator_loss(real_preds, fake_preds)
