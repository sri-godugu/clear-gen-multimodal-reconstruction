"""Tests for data loading, augmentation, and transforms."""
import numpy as np
import torch
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data.augmentation import (
    add_fog, add_rain, add_snow, add_night, apply_weather, random_degrade
)
from src.data.transforms import (
    numpy_to_tensor, bev_to_tensor, tensor_to_numpy, resize_pair
)
from src.data.nuscenes_dataset import lidar_to_bev, NuScenesDataset
from src.data.radiate import RADIATEDataset


def _dummy_img(H=128, W=128) -> np.ndarray:
    return (np.random.default_rng(0).integers(50, 200, (H, W, 3))).astype(np.uint8)


class TestAugmentation:
    def test_fog_shape(self):
        img = _dummy_img()
        out = add_fog(img, severity=0.5)
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    def test_rain_shape(self):
        img = _dummy_img()
        out = add_rain(img, n_drops=200)
        assert out.shape == img.shape

    def test_snow_shape(self):
        img = _dummy_img()
        out = add_snow(img, n_flakes=100)
        assert out.shape == img.shape

    def test_night_darkens(self):
        img = _dummy_img()
        out = add_night(img, gamma=3.0, noise_std=0)
        assert out.mean() < img.mean()

    def test_apply_weather_all_modes(self):
        img = _dummy_img()
        for mode in ['fog', 'rain', 'snow', 'night', 'fog+rain']:
            out = apply_weather(img, mode, severity=0.5)
            assert out.shape == img.shape

    def test_random_degrade_returns_three(self):
        img = _dummy_img()
        degraded, mode, sev = random_degrade(img)
        assert degraded.shape == img.shape
        assert isinstance(mode, str)
        assert 0 < sev <= 1.0


class TestTransforms:
    def test_numpy_to_tensor_shape(self):
        img = _dummy_img()
        t   = numpy_to_tensor(img)
        assert t.shape == (3, 128, 128)
        assert t.dtype == torch.float32

    def test_numpy_to_tensor_range(self):
        img = _dummy_img()
        t   = numpy_to_tensor(img)
        assert t.min() >= -1.0 - 1e-5
        assert t.max() <=  1.0 + 1e-5

    def test_bev_to_tensor_2d(self):
        bev = np.random.rand(128, 128).astype(np.float32)
        t   = bev_to_tensor(bev[:, :, None])
        assert t.shape == (1, 128, 128)

    def test_bev_to_tensor_3d(self):
        bev = np.random.rand(128, 128, 3).astype(np.float32)
        t   = bev_to_tensor(bev)
        assert t.shape == (3, 128, 128)

    def test_tensor_to_numpy_roundtrip(self):
        img = _dummy_img()
        t   = numpy_to_tensor(img)
        back = tensor_to_numpy(t)
        assert back.shape == img.shape
        assert back.dtype == np.uint8

    def test_resize_pair(self):
        img = _dummy_img(256, 256)
        bev = np.zeros((256, 256), dtype=np.uint8)
        ri, rb = resize_pair(img, bev, size=(128, 128))
        assert ri.shape == (128, 128, 3)
        assert rb.shape == (128, 128)


class TestLiDARToBEV:
    def test_output_shape(self):
        pts = np.random.rand(1000, 4).astype(np.float32)
        pts[:, 0] = (pts[:, 0] - 0.5) * 100   # x in [-50, 50]
        pts[:, 1] = (pts[:, 1] - 0.5) * 100   # y in [-50, 50]
        pts[:, 2] = pts[:, 2] * 8 - 3          # z in [-3, 5]
        bev = lidar_to_bev(pts, bev_size=128)
        assert bev.shape == (128, 128, 3)

    def test_empty_pointcloud(self):
        pts = np.zeros((0, 4), dtype=np.float32)
        bev = lidar_to_bev(pts, bev_size=64)
        assert bev.shape == (64, 64, 3)
        assert bev.sum() == 0.0

    def test_output_range(self):
        pts = np.random.rand(500, 4).astype(np.float32)
        pts[:, 0] = (pts[:, 0] - 0.5) * 80
        pts[:, 1] = (pts[:, 1] - 0.5) * 80
        pts[:, 2] = pts[:, 2] * 7 - 2
        bev = lidar_to_bev(pts, bev_size=64)
        assert bev.min() >= 0.0
        assert bev.max() <= 1.0


class TestSyntheticDatasets:
    """Test datasets in synthetic fallback mode (no real data required)."""

    def test_nuscenes_synthetic_len(self):
        ds = NuScenesDataset('/nonexistent', split='train', img_size=(64, 64))
        assert len(ds) > 0

    def test_nuscenes_synthetic_item(self):
        ds   = NuScenesDataset('/nonexistent', split='train', img_size=(64, 64))
        item = ds[0]
        assert 'degraded'  in item
        assert 'lidar_bev' in item
        assert 'clear'     in item
        assert item['degraded'].shape  == (3, 64, 64)
        assert item['lidar_bev'].shape[0] >= 1

    def test_radiate_empty_root(self):
        ds   = RADIATEDataset('/nonexistent', split='train', img_size=(64, 64))
        item = ds[0]
        assert 'degraded'  in item
        assert 'radar_bev' in item
