"""
Evaluate a trained ClearGen checkpoint on RADIATE or NuScenes.

Usage:
  python scripts/evaluate.py \
      --checkpoint outputs/checkpoints/cleargen_epoch050.pt \
      --dataset radiate --data-root /data/RADIATE \
      --modal radar --out results/radiate_eval.json
"""
from __future__ import annotations
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models.cleargen import ClearGen
from src.training.trainer import TrainConfig
from src.evaluation.evaluator import ClearGenEvaluator


def parse_args():
    p = argparse.ArgumentParser(description='Evaluate ClearGen')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--dataset',    required=True, choices=['radiate', 'nuscenes'])
    p.add_argument('--data-root',  required=True)
    p.add_argument('--modal',      default='radar', choices=['radar', 'lidar'])
    p.add_argument('--modal-in-ch', type=int, default=1)
    p.add_argument('--img-size',   type=int, default=256)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--weather',    default='random')
    p.add_argument('--out',        default='results/eval_metrics.json')
    p.add_argument('--device',     default='cuda')
    return p.parse_args()


def build_val_loader(args):
    size = (args.img_size, args.img_size)
    if args.dataset == 'radiate':
        from src.data.radiate import RADIATEDataset
        ds = RADIATEDataset(args.data_root, split='val',
                             img_size=size, weather_mode=args.weather)
    else:
        from src.data.nuscenes_dataset import NuScenesDataset
        ds = NuScenesDataset(args.data_root, split='val',
                              img_size=size, weather_mode=args.weather)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = ClearGen(
        modal=args.modal,
        radar_in_ch=args.modal_in_ch if args.modal == 'radar' else 1,
        lidar_in_ch=args.modal_in_ch if args.modal == 'lidar' else 3,
    )
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['G'])
    print(f'Loaded checkpoint (epoch {ckpt.get("epoch", "?")})')

    loader    = build_val_loader(args)
    evaluator = ClearGenEvaluator(model, device=device, modal=args.modal)

    print('Computing degraded-input baseline ...')
    baseline = evaluator.evaluate_degraded_baseline(loader)
    print(f'  Degraded input  PSNR={baseline["psnr_mean"]:.2f}  SSIM={baseline["ssim_mean"]:.4f}')

    print('Running ClearGen evaluation ...')
    results = evaluator.evaluate(loader)
    results['degraded_baseline'] = baseline

    print(f'\n── Results ──────────────────────────────────────')
    print(f'  PSNR  : {results["psnr_mean"]:.2f} ± {results["psnr_std"]:.2f} dB')
    print(f'  SSIM  : {results["ssim_mean"]:.4f} ± {results["ssim_std"]:.4f}')
    print(f'  LPIPS : {results["lpips_mean"]:.4f} ± {results["lpips_std"]:.4f}')
    print(f'\nPer-condition breakdown:')
    for cond, m in results['per_condition'].items():
        print(f'  {cond:12s}  PSNR={m["psnr_mean"]:.2f}  '
              f'SSIM={m["ssim_mean"]:.4f}  LPIPS={m["lpips_mean"]:.4f}')

    evaluator.save_results(results, args.out)


if __name__ == '__main__':
    main()
