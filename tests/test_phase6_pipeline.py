"""Phase 6 unit tests: zero-leakage split guard, Sim(3), 3D voxel allowed on voxelized output."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
NOPO4D_ROOT = ROOT / "upstream" / "NoPo4D"
if str(NOPO4D_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.types import Gaussians
from nopo4d_prune.multiview_eval import SceneSplit, assert_no_test_leakage, umeyama_sim3
from nopo4d_prune.v3_distribution import select_stratified


def test_split_leakage_rejected():
    bad = SceneSplit("s1", input_cameras=(0, 1, 2), val_cameras=(), test_cameras=(2, 3), frame_indices=(0, 1))
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        bad.validate()
    with pytest.raises(ValueError, match="DATA LEAKAGE"):
        assert_no_test_leakage(["cam0_t0.png", "cam3_t0.png"], held_out_cameras={3})
    good = SceneSplit("s1", input_cameras=(0, 1, 2), val_cameras=(), test_cameras=(3,), frame_indices=(0, 1))
    good.validate()
    assert_no_test_leakage(["cam0_t0.png", "cam1_t0.png", "cam2_t0.png"], held_out_cameras={3})


def test_umeyama_sim3_recovers_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(6, 3))
    theta = 0.7
    R_gt = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    s_gt = 2.5
    t_gt = np.array([1.0, -2.0, 0.5])
    dst = s_gt * (src @ R_gt.T) + t_gt
    s, R, t = umeyama_sim3(src, dst)
    assert np.isclose(s, s_gt, atol=1e-6)
    assert np.allclose(R, R_gt, atol=1e-6)
    assert np.allclose(t, t_gt, atol=1e-6)


def test_3d_voxel_allowed_on_voxelized_output_while_2d_blocked():
    n = 100
    g = Gaussians(
        means=torch.randn(1, n, 3, device="cuda") * 0.2,
        harmonics=torch.zeros(1, n, 3, 4, device="cuda"),
        opacities=torch.full((1, n), 0.5, device="cuda"),
        scales=torch.full((1, n, 3), 0.03, device="cuda"),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").expand(1, n, 4).clone(),
        t=torch.rand(1, n, device="cuda"),
        cov_t=torch.full((1, n), 0.04, device="cuda"),
        ms3_fwd=torch.zeros(1, n, 3, device="cuda"),
        ms3_bwd=torch.zeros(1, n, 3, device="cuda"),
        omega_fwd=torch.zeros(1, n, 3, device="cuda"),
        omega_bwd=torch.zeros(1, n, 3, device="cuda"),
        opacity_sh=torch.zeros(1, n, 4, device="cuda"),
    )
    # 2D tile MUST be blocked when voxelizer_active=True
    with pytest.raises(ValueError, match="voxelizer_active=False"):
        select_stratified(g, 0.3, "camera_time_tile", 2, 2, (10, 10), voxelizer_active=True)
    # 3D voxel MUST be allowed when voxelizer_active=True
    idx, st = select_stratified(g, 0.3, "voxel", 2, 2, (10, 10), voxel_size=0.1, time_bins=2, voxelizer_active=True, seed=0)
    assert idx.numel() == 70
    assert st["n_kept"] == 70
