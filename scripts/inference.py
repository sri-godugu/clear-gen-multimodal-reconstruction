"""
Single-image inference with ClearGen.

Usage:
  python scripts/inference.py \
      --checkpoint outputs/checkpoints/cleargen_epoch050.pt \
      --image data/sample_foggy.jpg \
      --modal-bev data/sample_radar.png \
      --modal radar \
      --out outputs/cleared.png
"""
from __future__ import annotations
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.models.cleargen import ClearGen
from src.data.transforms import numpy_to_tensor, bev_to_tensor


def parse_args():
    p = argparse.ArgumentParser(description='ClearGen single-image inference')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--image',      required=True, help='Degraded RGB image')
    p.add_argument('--modal-bev',  required=True, help='Radar or LiDAR BEV map')
    p.add_argument('--modal',      default='radar', choices=['radar', 'lidar'])
    p.add_argument('--modal-in-ch', type=int, default=1)
    p.add_argument('--img-size',   type=int, default=256)
    p.add_argument('--out',        default='outputs/cleared.png')
    p.add_argument('--save-comparison', action='store_true',
                   help='Save side-by-side degraded|cleared image')
    return p.parse_args()


def load_image(path: str, size: int) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {path}')
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size))


def load_bev(path: str, size: int, n_ch: int) -> np.ndarray:
    if n_ch == 1:
        bev = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if bev is None:
            raise FileNotFoundError(f'Cannot read BEV: {path}')
        bev = cv2.resize(bev, (size, size))
        return bev[:, :, None]
    bev = cv2.imread(path)
    if bev is None:
        raise FileNotFoundError(f'Cannot read BEV: {path}')
    return cv2.resize(bev, (size, size))


def main():
    args   = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load model
    model = ClearGen(
        modal=args.modal,
        radar_in_ch=args.modal_in_ch if args.modal == 'radar' else 1,
        lidar_in_ch=args.modal_in_ch if args.modal == 'lidar' else 3,
    )
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt['G'])
    model = model.to(device)

    # Load inputs
    img = load_image(args.image, args.img_size)
    bev = load_bev(args.modal_bev, args.img_size, args.modal_in_ch)

    deg_t   = numpy_to_tensor(img).unsqueeze(0).to(device)
    bev_t   = bev_to_tensor(bev).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        pred = model.inference(deg_t, bev_t)   # (1, 3, H, W) in [0, 1]

    out_np = (pred[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, out_bgr)
    print(f'Saved cleared image → {args.out}')

    if args.save_comparison:
        deg_bgr  = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        comp     = np.concatenate([deg_bgr, out_bgr], axis=1)
        comp_path = args.out.replace('.png', '_comparison.png')
        cv2.imwrite(comp_path, comp)
        print(f'Saved comparison → {comp_path}')


if __name__ == '__main__':
    main()
