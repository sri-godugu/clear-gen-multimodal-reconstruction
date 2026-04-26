"""Tests for evaluation metrics."""
import numpy as np
import torch
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.evaluation.metrics import (
    compute_psnr, compute_ssim, metrics_per_condition
)


class TestPSNR:
    def test_identical_images_high_psnr(self):
        img = np.random.rand(64, 64, 3).astype(np.float32)
        assert compute_psnr(img, img) >= 99.0

    def test_noisy_image_lower_psnr(self):
        rng  = np.random.default_rng(0)
        img  = rng.random((64, 64, 3)).astype(np.float32)
        noisy = np.clip(img + rng.normal(0, 0.1, img.shape), 0, 1).astype(np.float32)
        assert compute_psnr(noisy, img) < 30.0

    def test_psnr_increases_with_less_noise(self):
        rng = np.random.default_rng(1)
        img = rng.random((64, 64, 3)).astype(np.float32)
        n1  = np.clip(img + rng.normal(0, 0.2, img.shape), 0, 1).astype(np.float32)
        n2  = np.clip(img + rng.normal(0, 0.05, img.shape), 0, 1).astype(np.float32)
        assert compute_psnr(n2, img) > compute_psnr(n1, img)


class TestSSIM:
    def test_identical_images(self):
        img = np.random.rand(64, 64, 3).astype(np.float32)
        val = compute_ssim(img, img)
        assert abs(val - 1.0) < 0.02

    def test_different_images_below_one(self):
        rng  = np.random.default_rng(2)
        img  = rng.random((64, 64, 3)).astype(np.float32)
        noisy = np.clip(img + rng.normal(0, 0.15, img.shape), 0, 1).astype(np.float32)
        val   = compute_ssim(noisy, img)
        assert 0.0 <= val < 1.0

    def test_ssim_grayscale(self):
        img = np.random.rand(64, 64, 1).astype(np.float32)
        val = compute_ssim(img, img)
        assert abs(val - 1.0) < 0.02


class TestMetricsPerCondition:
    def test_groups_correctly(self):
        results = [
            {'condition': 'fog',   'psnr': 25.0, 'ssim': 0.80, 'lpips': 0.15},
            {'condition': 'fog',   'psnr': 26.0, 'ssim': 0.82, 'lpips': 0.14},
            {'condition': 'rain',  'psnr': 22.0, 'ssim': 0.75, 'lpips': 0.20},
        ]
        summary = metrics_per_condition(results)
        assert 'fog'  in summary
        assert 'rain' in summary
        assert summary['fog']['n']         == 2
        assert summary['rain']['n']        == 1
        assert abs(summary['fog']['psnr_mean'] - 25.5) < 1e-5

    def test_empty_list(self):
        assert metrics_per_condition([]) == {}
