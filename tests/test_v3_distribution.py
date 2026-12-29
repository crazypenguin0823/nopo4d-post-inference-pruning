"""Unit tests for Phase 5 Plan A v3 distribution-preserving pruning."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
NOPO4D_ROOT = ROOT / "upstream" / "NoPo4D"
if str(NOPO4D_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.types import Gaussians
from nopo4d_prune.v3_distribution import (
    apply_opacity_compensation,
    assert_pixel_aligned,
    largest_remainder_quotas,
    select_random_gpu,
    select_stratified,
    select_weighted_random,
)
from nopo4d_prune.pruner import prune_gaussians
from nopo4d_prune.renderer import build_decoder, render_gaussians


def make_grid_4d(num_cams: int = 2, num_frames: int = 2, h: int = 16, w: int = 16, device: str = "cuda", seed: int = 0) -> Gaussians:
    n = num_cams * num_frames * h * w
    g = torch.Generator(device="cpu").manual_seed(seed)
    means = (torch.randn(1, n, 3, generator=g) * 0.2).to(device)
    means[..., 2] += 3.0
    harmonics = (torch.randn(1, n, 3, 4, generator=g) * 0.2).to(device)
    opacities = torch.rand(1, n, generator=g).clamp(0.05, 0.95).to(device)
    scales = torch.full((1, n, 3), 0.03, device=device)
    rots = torch.zeros(1, n, 4, device=device)
    rots[..., 0] = 1.0
    ts_v = torch.linspace(0, 1, num_frames).repeat(num_cams)
    t = ts_v.view(num_cams * num_frames, 1, 1).expand(num_cams * num_frames, h, w).reshape(1, n).to(device)
    cov_t = (torch.rand(1, n, generator=g) * 0.1 + 0.02).to(device)
    ms3_fwd = (torch.randn(1, n, 3, generator=g) * 0.05).to(device)
    ms3_bwd = (torch.randn(1, n, 3, generator=g) * 0.05).to(device)
    omega_fwd = torch.zeros(1, n, 3, device=device)
    omega_bwd = torch.zeros(1, n, 3, device=device)
    osh = (torch.randn(1, n, 4, generator=g) * 0.02).to(device)
    return Gaussians(means=means, harmonics=harmonics, opacities=opacities, scales=scales, rotations=rots,
                     t=t, cov_t=cov_t, ms3_fwd=ms3_fwd, ms3_bwd=ms3_bwd, omega_fwd=omega_fwd, omega_bwd=omega_bwd, opacity_sh=osh)


def test_assert_pixel_aligned_blocks_voxelized():
    with pytest.raises(ValueError, match="voxelizer_active=False"):
        assert_pixel_aligned(1024, 2, 2, (16, 16), voxelizer_active=True)
    with pytest.raises(ValueError, match="requires N=1024"):
        assert_pixel_aligned(900, 2, 2, (16, 16), voxelizer_active=False)


def test_largest_remainder_exact_sum():
    counts = torch.tensor([10, 10, 10, 7, 3], dtype=torch.int64)
    for k in (0, 1, 12, 28, 39, 40):
        q = largest_remainder_quotas(counts, k)
        assert int(q.sum().item()) == k
        assert bool((q >= 0).all().item())
        assert bool((q <= counts).all().item())


@pytest.mark.parametrize("strata_mode", ["camera", "camera_time", "camera_time_tile", "voxel"])
@pytest.mark.parametrize("tile_size", [8, 16])
def test_v3a_v3c_exact_k_and_sorted(strata_mode: str, tile_size: int):
    g = make_grid_4d()
    n = g.means.shape[1]
    expected_k = int(round(n * 0.7))
    idx, st = select_stratified(
        g, prune_ratio=0.3, strata_mode=strata_mode, num_cameras=2, num_frames=2,
        image_shape=(16, 16), tile_size=tile_size, voxel_size=0.1, alpha=0.5, weight_mode="motion_lifespan", seed=7,
    )
    assert idx.numel() == expected_k
    assert st["n_kept"] == expected_k
    assert bool((idx[1:] > idx[:-1]).all().item())


def test_v3b_reproducibility_and_alpha_zero_uniform():
    g = make_grid_4d()
    i1, _ = select_weighted_random(g, prune_ratio=0.3, alpha=0.0, seed=42)
    i2, _ = select_weighted_random(g, prune_ratio=0.3, alpha=0.0, seed=42)
    i3, _ = select_weighted_random(g, prune_ratio=0.3, alpha=0.0, seed=99)
    assert torch.equal(i1, i2)
    assert not torch.equal(i1, i3)
    # Different weights change sampled set under same seed
    iw, _ = select_weighted_random(g, prune_ratio=0.3, alpha=1.0, seed=42)
    assert not torch.equal(i1, iw)


def test_v3_random_gpu_exact_and_repro():
    g = make_grid_4d()
    i1, _ = select_random_gpu(g, 0.3, seed=5)
    i2, _ = select_random_gpu(g, 0.3, seed=5)
    assert i1.numel() == int(round(g.means.shape[1] * 0.7))
    assert torch.equal(i1, i2)


def test_v3d_beta_zero_matches_uncompensated_render():
    g = make_grid_4d()
    idx, _ = select_random_gpu(g, 0.3, seed=0)
    pruned = prune_gaussians(g, idx)
    comp0 = apply_opacity_compensation(pruned, retention_ratio=0.7, beta=0.0)
    comp1 = apply_opacity_compensation(pruned, retention_ratio=0.7, beta=1.0)
    assert torch.equal(pruned.opacities, comp0.opacities)
    assert bool((comp1.opacities >= pruned.opacities).all().item())

    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 2, 4, 4).clone()
    K = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], device="cuda")
    intr = K.unsqueeze(0).unsqueeze(0).expand(1, 2, 3, 3).clone()
    ts = torch.tensor([[0.0, 1.0]], device="cuda")
    dec = build_decoder(device="cuda", chunk_size=2)
    o0 = render_gaussians(dec, pruned, ext, intr, (32, 32), ts)
    ob0 = render_gaussians(dec, comp0, ext, intr, (32, 32), ts)
    assert torch.equal(o0.color, ob0.color)
