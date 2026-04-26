"""
Train ClearGen on RADIATE or NuScenes.

Usage:
  # RADIATE (radar modal)
  python scripts/train.py --dataset radiate --data-root /data/RADIATE \
      --modal radar --epochs 50 --batch-size 8

  # NuScenes (LiDAR modal)
  python scripts/train.py --dataset nuscenes --data-root /data/nuscenes \
      --modal lidar --modal-in-ch 3 --epochs 50 --batch-size 4
"""
from __future__ import annotations
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.training.trainer import ClearGenTrainer, TrainConfig


def parse_args():
    p = argparse.ArgumentParser(description='Train ClearGen')
    p.add_argument('--dataset',      required=True, choices=['radiate', 'nuscenes'])
    p.add_argument('--data-root',    required=True)
    p.add_argument('--modal',        default='radar', choices=['radar', 'lidar'])
    p.add_argument('--modal-in-ch',  type=int, default=1)
    p.add_argument('--epochs',       type=int, default=50)
    p.add_argument('--batch-size',   type=int, default=8)
    p.add_argument('--lr-g',         type=float, default=2e-4)
    p.add_argument('--lr-d',         type=float, default=1e-4)
    p.add_argument('--img-size',     type=int, default=256)
    p.add_argument('--weather',      default='random',
                   choices=['random', 'fog', 'rain', 'snow', 'night', 'fog+rain'])
    p.add_argument('--out-dir',      default='outputs/checkpoints')
    p.add_argument('--resume',       default=None, help='Path to checkpoint to resume from')
    p.add_argument('--device',       default='cuda')
    p.add_argument('--num-workers',  type=int, default=4)
    p.add_argument('--no-amp',       action='store_true')
    return p.parse_args()


def build_datasets(args):
    size = (args.img_size, args.img_size)
    if args.dataset == 'radiate':
        from src.data.radiate import RADIATEDataset
        train_ds = RADIATEDataset(args.data_root, split='train',
                                   img_size=size, weather_mode=args.weather)
        val_ds   = RADIATEDataset(args.data_root, split='val',
                                   img_size=size, weather_mode=args.weather)
    else:
        from src.data.nuscenes_dataset import NuScenesDataset
        train_ds = NuScenesDataset(args.data_root, split='train',
                                    img_size=size, weather_mode=args.weather)
        val_ds   = NuScenesDataset(args.data_root, split='val',
                                    img_size=size, weather_mode=args.weather)
    return train_ds, val_ds


def main():
    args = parse_args()

    train_ds, val_ds = build_datasets(args)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=True,  num_workers=args.num_workers,
                               pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                               shuffle=False, num_workers=args.num_workers,
                               pin_memory=True)

    cfg = TrainConfig(
        modal=args.modal,
        modal_in_ch=args.modal_in_ch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        amp=not args.no_amp,
        out_dir=args.out_dir,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )

    trainer = ClearGenTrainer(cfg, device=args.device)

    if args.resume:
        trainer.load_checkpoint(args.resume)

    print(f'Model parameters: {trainer.G.parameter_count()}')
    print(f'Training on {len(train_ds)} samples, validating on {len(val_ds)} samples')
    print(f'Device: {trainer.device}')

    trainer.fit(train_loader, val_loader)


if __name__ == '__main__':
    main()
