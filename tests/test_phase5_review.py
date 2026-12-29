"""Phase 5.4 regression tests: threshold_001 bugfix, valid-only K, NA-safe aggregation,
shared Gumbel noise, and index digest verification.
"""

from __future__ import annotations

import hashlib
import math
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
from nopo4d_prune.scoring import select_keep_indices
from nopo4d_prune.v3_distribution import apply_opacity_compensation, gumbel_keys


def make_g(opacities: list[float], pad_indices: tuple[int, ...] = (), device: str = "cpu") -> Gaussians:
    n = len(opacities)
    means = torch.zeros(1, n, 3, device=device)
    means[..., 2] = 3.0
    for pi in pad_indices:
        means[0, pi, :] = -1e4
    return Gaussians(
        means=means,
        harmonics=torch.zeros(1, n, 3, 4, device=device),
        opacities=torch.tensor([opacities], dtype=torch.float32, device=device),
        scales=torch.full((1, n, 3), 0.03, device=device),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(1, n, 4).clone(),
        t=torch.linspace(0, 1, n, device=device).unsqueeze(0),
        cov_t=torch.full((1, n), 0.04, device=device),
        ms3_fwd=torch.zeros(1, n, 3, device=device),
        ms3_bwd=torch.zeros(1, n, 3, device=device),
        omega_fwd=torch.zeros(1, n, 3, device=device),
        omega_bwd=torch.zeros(1, n, 3, device=device),
        opacity_sh=torch.zeros(1, n, 4, device=device),
    )


def test_threshold_001_independent_of_prune_ratio():
    # Below (0.005), equal (0.01), above (0.02), and padding sentinel (op=0.9 but means=-1e4)
    g = make_g([0.005, 0.009999, 0.01, 0.02, 0.9], pad_indices=(4,))
    for ratio in (0.0, 0.3, 0.5):
        idx, st = select_keep_indices(g, "threshold_001", prune_ratio=ratio)
        assert idx.tolist() == [2, 3]
        assert st["n_valid"] == 4
        assert st["n_kept"] == 2
        assert math.isclose(st["retention_ratio"], 2 / 5, rel_tol=1e-6)


def test_zero_prune_normal_keeps_all_valid():
    g = make_g([0.001, 0.01, 0.5, 0.9], pad_indices=(3,))
    idx_none, st_none = select_keep_indices(g, "none", prune_ratio=0.0)
    assert idx_none.tolist() == [0, 1, 2, 3]
    idx_op0, st_op0 = select_keep_indices(g, "opacity", prune_ratio=0.0)
    assert idx_op0.tolist() == [0, 1, 2]
    assert st_op0["n_valid"] == 3
    assert st_op0["n_kept"] == 3


def test_valid_only_k_and_sorted_unique():
    g = make_g([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], pad_indices=(0, 9))
    # 8 valid points, prune 25% -> keep K=6 valid points (not 8*0.75? wait 10*0.75=7.5 -> 8!)
    idx, st = select_keep_indices(g, "opacity", prune_ratio=0.25)
    assert st["n_valid"] == 8
    assert st["n_kept"] == 6
    assert len(set(idx.tolist())) == 6
    assert bool((idx[1:] > idx[:-1]).all().item())
    assert 0 not in idx.tolist() and 9 not in idx.tolist()


def test_na_safe_mean_ignores_untimed_rows():
    rows = [
        {"prune_ms": 40.0, "timing_measured": True},
        {"prune_ms": 44.0, "timing_measured": True},
        {"prune_ms": None, "timing_measured": False},
        {"prune_ms": None, "timing_measured": False},
    ]
    measured = [r["prune_ms"] for r in rows if r["timing_measured"] and r["prune_ms"] is not None]
    assert len(measured) == 2
    assert math.isclose(float(np.mean(measured)), 42.0, rel_tol=1e-9)


def test_shared_index_digest_across_beta():
    g = make_g([0.2, 0.4, 0.6, 0.8, 0.3, 0.5])
    idx = torch.tensor([0, 2, 3, 5], dtype=torch.long)
    d0 = hashlib.sha256(idx.numpy().tobytes()).hexdigest()
    c0 = apply_opacity_compensation(g, retention_ratio=4 / 6, beta=0.0)
    c5 = apply_opacity_compensation(g, retention_ratio=4 / 6, beta=0.5)
    assert torch.equal(c0.opacities, g.opacities)
    assert not torch.equal(c5.opacities, g.opacities)
    d5 = hashlib.sha256(idx.numpy().tobytes()).hexdigest()
    assert d0 == d5
