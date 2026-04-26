"""
Training loop for ClearGen.

Alternates between:
  1. Discriminator update  (real vs fake)
  2. Generator update      (adversarial + perceptual + L1 + SSIM)
"""
from __future__ import annotations
import os
import time
import json
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast

from ..models.cleargen import ClearGen
from ..models.discriminator import MultiScaleDiscriminator
from .losses import ClearGenLoss


@dataclass
class TrainConfig:
    modal:          str   = 'radar'       # 'radar' | 'lidar'
    modal_in_ch:    int   = 1
    epochs:         int   = 50
    batch_size:     int   = 8
    lr_g:           float = 2e-4
    lr_d:           float = 1e-4
    beta1:          float = 0.5
    beta2:          float = 0.999
    lambda_l1:      float = 10.0
    lambda_perc:    float = 5.0
    lambda_adv:     float = 1.0
    lambda_ssim:    float = 2.0
    lambda_fm:      float = 4.0
    n_d_steps:      int   = 1             # discriminator updates per generator step
    save_every:     int   = 5             # save checkpoint every N epochs
    log_every:      int   = 50            # log every N batches
    amp:            bool  = True          # automatic mixed precision
    out_dir:        str   = 'outputs/checkpoints'
    img_size:       int   = 256
    num_workers:    int   = 4


class ClearGenTrainer:

    def __init__(self, config: TrainConfig, device: str = 'cuda'):
        self.cfg    = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        self.G = ClearGen(modal=config.modal,
                           radar_in_ch=config.modal_in_ch if config.modal == 'radar' else 1,
                           lidar_in_ch=config.modal_in_ch if config.modal == 'lidar' else 3,
                           ).to(self.device)

        self.D = MultiScaleDiscriminator(in_channels=6).to(self.device)

        self.opt_G = Adam(self.G.parameters(), lr=config.lr_g,
                           betas=(config.beta1, config.beta2))
        self.opt_D = Adam(self.D.parameters(), lr=config.lr_d,
                           betas=(config.beta1, config.beta2))

        self.criterion = ClearGenLoss(
            lambda_l1=config.lambda_l1,
            lambda_perc=config.lambda_perc,
            lambda_adv=config.lambda_adv,
            lambda_ssim=config.lambda_ssim,
            lambda_fm=config.lambda_fm,
        ).to(self.device)

        self.scaler = GradScaler(enabled=config.amp)
        self.history = []

    # ── Training ─────────────────────────────────────────────────────────

    def train_epoch(self, loader: DataLoader, epoch: int) -> dict:
        self.G.train()
        self.D.train()
        total_g = total_d = 0.0
        modal_key = 'radar_bev' if self.cfg.modal == 'radar' else 'lidar_bev'

        for i, batch in enumerate(loader):
            degraded  = batch['degraded'].to(self.device)
            modal_bev = batch[modal_key].to(self.device)
            clear     = batch['clear'].to(self.device)

            # ── Discriminator step ───────────────────────────────────────
            self.opt_D.zero_grad()
            with autocast(enabled=self.cfg.amp):
                fake_clear   = self.G(degraded, modal_bev).detach()
                real_preds   = self.D(degraded, clear)
                fake_preds   = self.D(degraded, fake_clear)
                loss_d = self.criterion.discriminator_loss(real_preds, fake_preds)

            self.scaler.scale(loss_d).backward()
            self.scaler.step(self.opt_D)
            self.scaler.update()

            # ── Generator step ───────────────────────────────────────────
            self.opt_G.zero_grad()
            with autocast(enabled=self.cfg.amp):
                fake_clear   = self.G(degraded, modal_bev)
                fake_preds   = self.D(degraded, fake_clear)
                g_losses     = self.criterion.generator_loss(
                    fake_clear, clear, fake_preds)
                loss_g = g_losses['total']

            self.scaler.scale(loss_g).backward()
            self.scaler.step(self.opt_G)
            self.scaler.update()

            total_g += loss_g.item()
            total_d += loss_d.item()

            if i % self.cfg.log_every == 0:
                print(f'  Epoch {epoch:3d} [{i:4d}/{len(loader)}]  '
                      f'G={loss_g.item():.4f}  D={loss_d.item():.4f}  '
                      f'L1={g_losses["l1"].item():.4f}  '
                      f'Perc={g_losses["perceptual"].item():.4f}')

        n = len(loader)
        return {'loss_g': total_g / n, 'loss_d': total_d / n}

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> dict:
        from ..evaluation.metrics import compute_psnr, compute_ssim
        self.G.eval()
        psnrs, ssims = [], []
        modal_key = 'radar_bev' if self.cfg.modal == 'radar' else 'lidar_bev'

        for batch in loader:
            degraded  = batch['degraded'].to(self.device)
            modal_bev = batch[modal_key].to(self.device)
            clear     = batch['clear'].to(self.device)
            pred      = self.G.inference(degraded, modal_bev)
            tgt       = clear * 0.5 + 0.5

            for p, t in zip(pred, tgt):
                psnrs.append(compute_psnr(p.cpu().numpy().transpose(1,2,0),
                                           t.cpu().numpy().transpose(1,2,0)))
                ssims.append(compute_ssim(p.cpu().numpy().transpose(1,2,0),
                                           t.cpu().numpy().transpose(1,2,0)))
        return {
            'psnr': float(torch.tensor(psnrs).mean()),
            'ssim': float(torch.tensor(ssims).mean()),
        }

    def fit(self, train_loader: DataLoader,
             val_loader: Optional[DataLoader] = None,
             sched_G: bool = True):
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        T_max = self.cfg.epochs
        sch_G = CosineAnnealingLR(self.opt_G, T_max=T_max, eta_min=1e-6) if sched_G else None
        sch_D = CosineAnnealingLR(self.opt_D, T_max=T_max, eta_min=1e-7) if sched_G else None

        for epoch in range(1, self.cfg.epochs + 1):
            t0    = time.time()
            stats = self.train_epoch(train_loader, epoch)

            if val_loader:
                val_stats = self.validate(val_loader)
                stats.update(val_stats)

            if sch_G:
                sch_G.step(); sch_D.step()

            stats['epoch'] = epoch
            self.history.append(stats)
            elapsed = time.time() - t0
            print(f'Epoch {epoch:3d}/{self.cfg.epochs}  '
                  f'G={stats["loss_g"]:.4f}  D={stats["loss_d"]:.4f}  '
                  + (f'PSNR={stats.get("psnr",0):.2f}  SSIM={stats.get("ssim",0):.4f}  '
                     if val_loader else '')
                  + f'({elapsed:.1f}s)')

            if epoch % self.cfg.save_every == 0:
                self.save_checkpoint(epoch)

        self._save_history()

    def save_checkpoint(self, epoch: int):
        path = os.path.join(self.cfg.out_dir, f'cleargen_epoch{epoch:03d}.pt')
        torch.save({
            'epoch':   epoch,
            'G':       self.G.state_dict(),
            'D':       self.D.state_dict(),
            'opt_G':   self.opt_G.state_dict(),
            'opt_D':   self.opt_D.state_dict(),
            'history': self.history,
        }, path)
        print(f'Saved checkpoint → {path}')

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.G.load_state_dict(ckpt['G'])
        self.D.load_state_dict(ckpt['D'])
        self.opt_G.load_state_dict(ckpt['opt_G'])
        self.opt_D.load_state_dict(ckpt['opt_D'])
        self.history = ckpt.get('history', [])
        print(f'Loaded checkpoint from {path}  (epoch {ckpt["epoch"]})')

    def _save_history(self):
        path = os.path.join(self.cfg.out_dir, 'training_history.json')
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
