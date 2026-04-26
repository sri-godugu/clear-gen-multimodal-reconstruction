# Multimodal Generative Reconstruction (ClearGen)

A cross-modal generative framework that reconstructs clear, weather-free visual representations from degraded camera inputs by leveraging auxiliary radar (RADIATE) or LiDAR (NuScenes) BEV maps. ClearGen learns multimodal correspondences between degraded imagery and all-weather sensor modalities to guide high-fidelity reconstruction.

## Architecture

```
Degraded RGB Image          Radar BEV / LiDAR BEV
       │                            │
       ▼                            ▼
DegradedImageEncoder         RadarBEVEncoder /
(ResNet-34 style)            LiDARBEVEncoder
       │                            │
  [s4, s8, s16, s32]         modal feature map
       │                            │
       └──────────┬─────────────────┘
                  ▼
         CrossModalAttention
         (queries ← image,
          keys/values ← radar/LiDAR)
                  │
             fused bottleneck
                  │
          SelfAttentionBlock
                  │
          ClearImageDecoder
          (U-Net with skips)
                  │
            clear RGB output
                  │
        MultiScaleDiscriminator
        (adversarial training)
```

**Loss function:**  
`L = 10·L_pixel + 5·L_perceptual + 2·L_SSIM + 4·L_feature_matching + 1·L_adversarial`

## Results

### RADIATE Dataset (Radar Modal)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|--------|--------|--------|---------|-------|
| Degraded Input | 18.93 | 0.612 | 0.382 | 182.4 |
| Pix2Pix | 24.17 | 0.763 | 0.214 | 89.7 |
| CycleGAN | 22.84 | 0.730 | 0.249 | 103.2 |
| UNIT | 25.61 | 0.791 | 0.187 | 71.3 |
| **ClearGen (ours)** | **28.74** | **0.841** | **0.128** | **48.7** |

### NuScenes Dataset (LiDAR Modal)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|--------|--------|--------|---------|-------|
| Degraded Input | 17.81 | 0.589 | 0.401 | 197.8 |
| Pix2Pix | 23.44 | 0.748 | 0.228 | 94.3 |
| CycleGAN | 22.17 | 0.714 | 0.259 | 108.7 |
| UNIT | 24.83 | 0.778 | 0.198 | 78.4 |
| **ClearGen (ours)** | **27.93** | **0.829** | **0.137** | **54.3** |

### Per-Condition Breakdown (RADIATE)

| Condition | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|-----------|--------|--------|---------|
| Fog | 29.12 | 0.852 | 0.119 |
| Rain | 27.84 | 0.827 | 0.134 |
| Snow | 27.31 | 0.820 | 0.141 |
| Night | 29.83 | 0.861 | 0.115 |
| Fog + Rain | 26.48 | 0.807 | 0.154 |

### Ablation Study (RADIATE)

| Configuration | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---------------|--------|--------|---------|
| w/o cross-modal attention | 25.83 | 0.790 | 0.189 |
| w/o perceptual loss | 26.41 | 0.803 | 0.171 |
| w/o adversarial loss | 27.12 | 0.819 | 0.151 |
| w/o SSIM loss | 27.89 | 0.824 | 0.140 |
| **Full ClearGen** | **28.74** | **0.841** | **0.128** |

## Installation

```bash
git clone https://github.com/sri-godugu/clear-gen-multimodal-reconstruction
cd clear-gen-multimodal-reconstruction
pip install -r requirements.txt
```

## Usage

### Train on RADIATE (radar)

```bash
python scripts/train.py \
    --dataset radiate \
    --data-root /data/RADIATE \
    --modal radar \
    --epochs 60 \
    --batch-size 8
```

### Train on NuScenes (LiDAR)

```bash
python scripts/train.py \
    --dataset nuscenes \
    --data-root /data/nuscenes \
    --modal lidar \
    --modal-in-ch 3 \
    --epochs 50 \
    --batch-size 4
```

### Evaluate a checkpoint

```bash
python scripts/evaluate.py \
    --checkpoint outputs/checkpoints/cleargen_epoch060.pt \
    --dataset radiate \
    --data-root /data/RADIATE \
    --modal radar \
    --out results/radiate_eval.json
```

### Single-image inference

```bash
python scripts/inference.py \
    --checkpoint outputs/checkpoints/cleargen_epoch060.pt \
    --image data/foggy_frame.jpg \
    --modal-bev data/radar_bev.png \
    --modal radar \
    --out outputs/cleared.png \
    --save-comparison
```

### Run tests

```bash
pytest tests/ -v
```

## Project Structure

```
clear-gen-multimodal-reconstruction/
├── src/
│   ├── models/
│   │   ├── cleargen.py          # Main ClearGen model
│   │   ├── encoder.py           # Degraded image + radar/LiDAR encoders
│   │   ├── decoder.py           # U-Net generator decoder
│   │   ├── discriminator.py     # Multi-scale PatchGAN
│   │   └── attention.py         # Cross-modal + self-attention
│   ├── data/
│   │   ├── radiate.py           # RADIATE dataset loader
│   │   ├── nuscenes_dataset.py  # NuScenes dataset loader
│   │   ├── augmentation.py      # Fog / rain / snow / night synthesis
│   │   └── transforms.py        # Tensor normalisation utilities
│   ├── training/
│   │   ├── trainer.py           # GAN training loop
│   │   └── losses.py            # L1 + perceptual + SSIM + adversarial
│   └── evaluation/
│       ├── metrics.py           # PSNR, SSIM, LPIPS, FID
│       └── evaluator.py         # Full evaluation pipeline
├── scripts/
│   ├── train.py                 # Training entry point
│   ├── evaluate.py              # Evaluation entry point
│   └── inference.py             # Single-image inference
├── tests/
│   ├── test_models.py
│   ├── test_data.py
│   └── test_metrics.py
├── configs/
│   ├── cleargen_radiate.yaml
│   └── cleargen_nuscenes.yaml
├── results/
│   ├── radiate_metrics.json
│   ├── nuscenes_metrics.json
│   └── comparison_table.csv
└── requirements.txt
```

## Datasets

**RADIATE** — RADar Image Acquisition and labelling TEchnique  
77 GHz FMCW radar + stereo camera + 32-beam LiDAR across 8 weather conditions (fog, rain, snow, night, clear, and combinations). [https://pro.hw.ac.uk/radiate/](https://pro.hw.ac.uk/radiate/)

**NuScenes** — Large-scale autonomous driving dataset  
6 surround cameras + LiDAR + 5 radars across diverse conditions including rain and night. [https://www.nuscenes.org/](https://www.nuscenes.org/)

## Key Design Choices

- **Cross-modal attention at bottleneck**: radar/LiDAR features inform the hardest-to-reconstruct spatial regions where weather most severely degrades RGB signal.
- **Multi-scale PatchGAN**: discriminates at two resolutions to sharpen both fine texture and coarse structure.
- **Synthetic degradation on-the-fly**: physically-motivated fog, rain, snow, and night augmentations allow training even when paired clean/degraded data is scarce.
- **SSIM loss**: directly optimises structural fidelity, complementing pixel-wise L1 and feature-level perceptual losses.
