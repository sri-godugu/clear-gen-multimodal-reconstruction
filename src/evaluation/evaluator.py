"""Full evaluation pipeline for ClearGen."""
from __future__ import annotations
import os
import json
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..models.cleargen import ClearGen
from .metrics import compute_psnr, compute_ssim, LPIPSMetric, metrics_per_condition


class ClearGenEvaluator:

    def __init__(self, model: ClearGen, device: str = 'cuda',
                 modal: str = 'radar'):
        self.model  = model.to(torch.device(device if torch.cuda.is_available() else 'cpu'))
        self.device = next(model.parameters()).device
        self.modal  = modal
        self.lpips  = LPIPSMetric().to(self.device)
        self.lpips.eval()

    @torch.no_grad()
    def evaluate(self, loader: DataLoader,
                  conditions: Optional[List[str]] = None) -> Dict:
        self.model.eval()
        modal_key = 'radar_bev' if self.modal == 'radar' else 'lidar_bev'

        results = []
        for idx, batch in enumerate(loader):
            degraded  = batch['degraded'].to(self.device)
            modal_bev = batch[modal_key].to(self.device)
            clear     = batch['clear'].to(self.device)

            pred = self.model.inference(degraded, modal_bev)   # [0, 1]
            tgt  = (clear * 0.5 + 0.5).clamp(0, 1)

            for b in range(pred.shape[0]):
                p = pred[b].cpu().numpy().transpose(1, 2, 0)   # HWC
                t = tgt[b].cpu().numpy().transpose(1, 2, 0)

                psnr_v = compute_psnr(p, t)
                ssim_v = compute_ssim(p, t)
                lpips_v = float(self.lpips(
                    pred[b:b+1], tgt[b:b+1]
                ).item())

                cond = (conditions[idx * loader.batch_size + b]
                        if conditions else 'unknown')

                results.append({
                    'psnr': psnr_v, 'ssim': ssim_v,
                    'lpips': lpips_v, 'condition': cond,
                })

        all_psnr  = [r['psnr']  for r in results]
        all_ssim  = [r['ssim']  for r in results]
        all_lpips = [r['lpips'] for r in results]

        summary = {
            'n_samples':    len(results),
            'psnr_mean':    round(float(np.mean(all_psnr)),  3),
            'psnr_std':     round(float(np.std(all_psnr)),   3),
            'ssim_mean':    round(float(np.mean(all_ssim)),  4),
            'ssim_std':     round(float(np.std(all_ssim)),   4),
            'lpips_mean':   round(float(np.mean(all_lpips)), 4),
            'lpips_std':    round(float(np.std(all_lpips)),  4),
            'per_condition': metrics_per_condition(results),
        }
        return summary

    def evaluate_degraded_baseline(self, loader: DataLoader) -> Dict:
        """Compute metrics for degraded input (no reconstruction) as lower bound."""
        modal_key = 'radar_bev' if self.modal == 'radar' else 'lidar_bev'
        psnrs, ssims = [], []
        for batch in loader:
            degraded = batch['degraded']
            clear    = batch['clear']
            deg_01   = (degraded * 0.5 + 0.5).clamp(0, 1)
            clr_01   = (clear    * 0.5 + 0.5).clamp(0, 1)
            for d, c in zip(deg_01, clr_01):
                dp = d.numpy().transpose(1, 2, 0)
                cp = c.numpy().transpose(1, 2, 0)
                psnrs.append(compute_psnr(dp, cp))
                ssims.append(compute_ssim(dp, cp))
        return {
            'psnr_mean': round(float(np.mean(psnrs)), 3),
            'ssim_mean': round(float(np.mean(ssims)), 4),
        }

    def save_results(self, results: Dict, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'Saved evaluation results → {path}')
