"""Unit tests for Stage 2 & Stage 3 pruning invariants."""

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
from src.model.decoder.decoder_4dgs import Decoder4DGS
from src.utils.temporal import compute_marginal_t

from nopo4d_prune.io import GAUSSIAN_FIELDS, clone_gaussians, gaussian_bytes
from nopo4d_prune.pruner import exact_keep_count, prune_gaussians, select_topk_deterministic
from nopo4d_prune.scoring import (
    compute_effective_opacity,
    compute_scores,
    compute_valid_mask,
    cov_t_to_dt,
    select_keep_indices,
)
from nopo4d_prune.renderer import build_decoder, render_gaussians


def make_synthetic_4d(n: int = 200, batch: int = 1, device: str = "cpu", seed: int = 42, with_osh: bool = True) -> Gaussians:
    g = torch.Generator(device="cpu").manual_seed(seed)
    means = (torch.randn(batch, n, 3, generator=g) * 0.25).to(device)
    means[..., 2] += 3.0
    harmonics = (torch.randn(batch, n, 3, 4, generator=g) * 0.2).to(device)
    opacities = torch.rand(batch, n, generator=g).clamp(0.02, 0.99).to(device)
    scales = torch.full((batch, n, 3), 0.03, device=device)
    rots = torch.zeros(batch, n, 4, device=device)
    rots[..., 0] = 1.0
    t = torch.rand(batch, n, generator=g).to(device)
    cov_t = (torch.rand(batch, n, generator=g) * 0.2 + 0.01).to(device)
    ms3_fwd = (torch.randn(batch, n, 3, generator=g) * 0.1).to(device)
    ms3_bwd = (torch.randn(batch, n, 3, generator=g) * 0.1).to(device)
    omega_fwd = (torch.randn(batch, n, 3, generator=g) * 0.05).to(device)
    omega_bwd = (torch.randn(batch, n, 3, generator=g) * 0.05).to(device)
    osh = (torch.randn(batch, n, 4, generator=g) * 0.05).to(device) if with_osh else None
    return Gaussians(
        means=means, harmonics=harmonics, opacities=opacities, scales=scales, rotations=rots,
        t=t, cov_t=cov_t, ms3_fwd=ms3_fwd, ms3_bwd=ms3_bwd, omega_fwd=omega_fwd, omega_bwd=omega_bwd,
        opacity_sh=osh,
    )


def test_batch_size_not_one_raises():
    g2 = make_synthetic_4d(n=32, batch=2)
    with pytest.raises(ValueError, match="batch_size=1"):
        select_keep_indices(g2, "opacity", prune_ratio=0.3)
    with pytest.raises(ValueError, match="batch_size=1"):
        prune_gaussians(g2, torch.arange(10))


@pytest.mark.parametrize("ratio", [0.0, 0.1, 0.3, 0.5])
@pytest.mark.parametrize("method", ["random", "opacity", "effective_opacity", "motion_lifespan", "motion_only", "lifespan_only"])
def test_exact_keep_count_and_physical_shrink(ratio: float, method: str):
    n = 100
    g = make_synthetic_4d(n=n, device="cuda")
    orig = clone_gaussians(g)
    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 4, 4, 4).clone()
    ts = torch.linspace(0, 1, 4, device="cuda").unsqueeze(0)

    idx, stats = select_keep_indices(g, method, prune_ratio=ratio, seed=7, extrinsics_c2w=ext, timestamps=ts)
    expected_k = exact_keep_count(n, ratio)
    assert idx.numel() == expected_k
    assert stats["n_kept"] == expected_k
    # Ascending order preserved
    if idx.numel() > 1:
        assert bool((idx[1:] > idx[:-1]).all().item())

    pruned = prune_gaussians(g, idx)
    for field in GAUSSIAN_FIELDS:
        t_p = getattr(pruned, field)
        t_o = getattr(orig, field)
        assert (t_p is None) == (t_o is None)
        if t_p is not None:
            assert t_p.shape[1] == expected_k
        # Original unmutated
        if t_o is not None:
            assert torch.equal(getattr(g, field), t_o)

    if ratio > 0:
        assert gaussian_bytes(pruned) < gaussian_bytes(orig)


def test_deterministic_tie_breaking():
    scores = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])
    valid = torch.ones(5, dtype=torch.bool)
    idx = select_topk_deterministic(scores, valid, k=3)
    assert idx.tolist() == [0, 1, 2]


def test_tiny_cov_t_no_nan():
    g = make_synthetic_4d(n=50, device="cuda")
    g.cov_t[:] = 1e-30
    dt = cov_t_to_dt(g.cov_t[0])
    assert bool(torch.isfinite(dt).all().item())
    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 2, 4, 4).clone()
    ts = torch.tensor([[0.0, 1.0]], device="cuda")
    A = compute_effective_opacity(g, ext, ts, chunk_size=1)
    assert bool(torch.isfinite(A).all().item())


def test_nan_and_padding_filtered():
    g = make_synthetic_4d(n=20, device="cuda")
    g.means[0, 0, 0] = float("nan")
    g.means[0, 1, :] = -1e4  # upstream voxelizer padding sentinel
    g.t[0, 2] = -1e4
    g.cov_t[0, 3] = 0.0
    g.ms3_fwd[0, 4, 1] = float("inf")
    valid = compute_valid_mask(g)
    assert valid.sum().item() == 15
    idx, _ = select_keep_indices(g, "opacity", prune_ratio=0.3)
    for bad in (0, 1, 2, 3, 4):
        assert bad not in idx.tolist()


def test_missing_optional_fields():
    g = make_synthetic_4d(n=40, device="cuda", with_osh=False)
    # Works for opacity and effective_opacity without opacity_sh
    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 2, 4, 4).clone()
    ts = torch.tensor([[0.0, 1.0]], device="cuda")
    idx, _ = select_keep_indices(g, "effective_opacity", prune_ratio=0.3, extrinsics_c2w=ext, timestamps=ts)
    assert idx.numel() == 28
    # Missing motion fields raises clear error for motion_lifespan
    g.ms3_fwd = None
    with pytest.raises(ValueError, match="ms3_fwd"):
        select_keep_indices(g, "motion_lifespan", prune_ratio=0.3, extrinsics_c2w=ext, timestamps=ts)


def test_random_seed_reproducibility():
    g = make_synthetic_4d(n=200)
    idx1, _ = select_keep_indices(g, "random", prune_ratio=0.3, seed=123)
    idx2, _ = select_keep_indices(g, "random", prune_ratio=0.3, seed=123)
    idx3, _ = select_keep_indices(g, "random", prune_ratio=0.3, seed=456)
    assert torch.equal(idx1, idx2)
    assert not torch.equal(idx1, idx3)


def test_lambda_zero_exact_reduction():
    g = make_synthetic_4d(n=200, device="cuda")
    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 4, 4, 4).clone()
    ts = torch.linspace(0, 1, 4, device="cuda").unsqueeze(0)
    s_eff, _ = compute_scores(g, "effective_opacity", extrinsics_c2w=ext, timestamps=ts)
    s_ml0, _ = compute_scores(g, "motion_lifespan", extrinsics_c2w=ext, timestamps=ts, lam=0.0)
    assert torch.equal(s_eff, s_ml0)
    i_eff, _ = select_keep_indices(g, "effective_opacity", prune_ratio=0.3, extrinsics_c2w=ext, timestamps=ts)
    i_ml0, _ = select_keep_indices(g, "motion_lifespan", prune_ratio=0.3, extrinsics_c2w=ext, timestamps=ts, lam=0.0)
    assert torch.equal(i_eff, i_ml0)


def test_effective_opacity_matches_official_order():
    """Verify compute_effective_opacity matches Decoder4DGS: marginal_t THEN opacity_sh THEN clamp."""
    g = make_synthetic_4d(n=64, device="cuda", with_osh=True)
    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 3, 4, 4).clone()
    ext[0, 1, 0, 3] = 0.2
    ext[0, 2, 1, 3] = -0.15
    ts = torch.tensor([[0.0, 0.5, 1.0]], device="cuda")

    # Official path via transform_to_target_time + Decoder4DGS._apply_opacity_sh
    viewmats = ext[0].inverse()
    tr = g.transform_to_target_time(ts=ts, batch_idx=0)
    op_ref = Decoder4DGS._apply_opacity_sh(
        tr["opacities"],
        tr["means"],
        g.opacity_sh[0].unsqueeze(-1).float(),
        viewmats,
        sh_degree=1,
        num_views=3,
    ).max(dim=0).values

    op_ours = compute_effective_opacity(g, ext, ts, chunk_size=2, agg="max")
    assert torch.allclose(op_ref, op_ours, atol=1e-5, rtol=1e-5)


def test_zero_pruning_render_matches_official():
    g = make_synthetic_4d(n=128, device="cuda", with_osh=True)
    ext = torch.eye(4, device="cuda").unsqueeze(0).unsqueeze(0).expand(1, 2, 4, 4).clone()
    K = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]], device="cuda")
    intr = K.unsqueeze(0).unsqueeze(0).expand(1, 2, 3, 3).clone()
    ts = torch.tensor([[0.0, 1.0]], device="cuda")

    dec = build_decoder(background_color=(1.0, 1.0, 1.0), chunk_size=2, device="cuda")
    out_orig = render_gaussians(dec, g, ext, intr, (64, 64), ts)
    idx, _ = select_keep_indices(g, "none", prune_ratio=0.0)
    pruned = prune_gaussians(g, idx)
    out_zero = render_gaussians(dec, pruned, ext, intr, (64, 64), ts)
    assert torch.equal(out_orig.color, out_zero.color)
    assert torch.equal(out_orig.depth, out_zero.depth)
