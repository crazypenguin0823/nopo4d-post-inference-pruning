"""Importance scoring for NoPo4D post-inference pruning.

Strictly aligns with official upstream implementations:
- src/model/types.py (Gaussians.transform_to_target_time)
- src/utils/temporal.py (compute_marginal_t, dt_to_cov_t)
- src/model/decoder/decoder_4dgs.py (Decoder4DGS._apply_opacity_sh)

Only uses INPUT cameras and timestamps. Never touches test/held-out views.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

NOPO4D_ROOT = Path("/mnt/e/VP/upstream/NoPo4D")
if str(NOPO4D_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.types import Gaussians
from src.utils.geometry import angle_axis_to_quaternion, qmul
from src.utils.temporal import compute_marginal_t

from .io import GAUSSIAN_FIELDS, assert_batch_one
from .pruner import exact_keep_count, select_topk_deterministic

ScoringMethod = Literal[
    "none",
    "random",
    "opacity",
    "effective_opacity",
    "threshold_001",
    "motion_lifespan",
    "motion_only",
    "lifespan_only",
]

DEFAULT_MARGINAL_THRESH = 0.05
DT_COEFF = math.log(DEFAULT_MARGINAL_THRESH) / -0.5  # ≈ 5.991464547
COV_T_MIN_EPS = 1e-8


def compute_valid_mask(gaussians: Gaussians) -> Tensor:
    """Return boolean mask [N] of finite, non-padding Gaussians."""
    assert_batch_one(gaussians)
    n = int(gaussians.means.shape[1])
    device = gaussians.means.device
    valid = torch.ones(n, dtype=torch.bool, device=device)

    for field in GAUSSIAN_FIELDS:
        t = getattr(gaussians, field, None)
        if t is None:
            continue
        t0 = t[0]
        if t0.ndim == 1:
            valid &= torch.isfinite(t0)
        else:
            reduce_dims = tuple(range(1, t0.ndim))
            valid &= torch.isfinite(t0).all(dim=reduce_dims)

    # Guard against upstream voxelizer padding sentinels (e.g. -1e4 for means/times, -1e10 for feats)
    valid &= gaussians.means[0].min(dim=-1).values > -1e3
    if gaussians.t is not None:
        valid &= gaussians.t[0] > -1e3
    if gaussians.cov_t is not None:
        valid &= gaussians.cov_t[0] > 0.0

    return valid


def cov_t_to_dt(cov_t: Tensor, eps: float = COV_T_MIN_EPS) -> Tensor:
    """Inverse of official `dt_to_cov_t` with tiny-scale protection."""
    safe_cov = cov_t.float().clamp_min(eps)
    return torch.sqrt(safe_cov * DT_COEFF)


def compute_motion_magnitude(gaussians: Gaussians, mode: str = "max") -> Tensor:
    """Compute per-Gaussian 3D translational speed from ms3_fwd / ms3_bwd.

    Returns shape [N] float32. Missing velocity fields raise ValueError.
    """
    assert_batch_one(gaussians)
    if gaussians.ms3_fwd is None or gaussians.ms3_bwd is None:
        raise ValueError("Gaussians missing ms3_fwd/ms3_bwd required for motion scoring.")
    v_fwd = torch.linalg.norm(gaussians.ms3_fwd[0].float(), dim=-1)
    v_bwd = torch.linalg.norm(gaussians.ms3_bwd[0].float(), dim=-1)
    if mode == "max":
        return torch.maximum(v_fwd, v_bwd)
    elif mode == "mean":
        return 0.5 * (v_fwd + v_bwd)
    else:
        raise ValueError(f"Unknown motion mode: {mode}")


def robust_percentile_normalize(
    x: Tensor,
    valid_mask: Tensor,
    p_low: float = 0.05,
    p_high: float = 0.95,
    eps: float = 1e-8,
) -> Tensor:
    """Robustly normalize tensor x to [0, 1] using valid-only quantiles with clamping."""
    vals = x[valid_mask].float()
    if vals.numel() == 0:
        return torch.zeros_like(x, dtype=torch.float32)

    # torch.quantile has a limit on very large tensors (2^24 elements); subsample deterministically if > 2M
    if vals.numel() > 2_000_000:
        step = max(1, vals.numel() // 1_000_000)
        vals_q = vals[::step]
    else:
        vals_q = vals

    lo = torch.quantile(vals_q, p_low)
    hi = torch.quantile(vals_q, p_high)
    denom = (hi - lo).clamp_min(eps)
    out = ((x.float() - lo) / denom).clamp(0.0, 1.0)
    return torch.where(valid_mask, out, torch.zeros_like(out))


def compute_effective_opacity(
    gaussians: Gaussians,
    extrinsics_c2w: Tensor,
    timestamps: Tensor | None,
    chunk_size: int = 2,
    agg: str = "max",
) -> Tensor:
    """Compute view-and-time effective opacity A [N] on INPUT cameras & timestamps.

    Matches official Decoder4DGS order EXACTLY:
      1. op_t = opacities * compute_marginal_t(t_v, t, cov_t_safe)
      2. if opacity_sh is present: op_t = (op_t + sh_val).clamp(0, 1)
    Using chunking to keep GPU peak memory low.
    """
    assert_batch_one(gaussians)
    from gsplat import spherical_harmonics

    device = gaussians.means.device
    n = int(gaussians.means.shape[1])
    v_total = int(extrinsics_c2w.shape[1])
    is_4d = gaussians.is_4d() and timestamps is not None

    base_op = gaussians.opacities[0].float()
    means0 = gaussians.means[0].float()
    has_osh = gaussians.opacity_sh is not None
    sh_degree = int(math.sqrt(gaussians.harmonics.shape[-1])) - 1

    if has_osh:
        osh_features = gaussians.opacity_sh[0].unsqueeze(-1).float()  # [N, d_sh, 1]
    else:
        osh_features = None

    if is_4d:
        t0 = gaussians.t[0].float()
        cov_t0 = gaussians.cov_t[0].float().clamp_min(COV_T_MIN_EPS)
        ms3_fwd0 = gaussians.ms3_fwd[0].float()
        ms3_bwd0 = gaussians.ms3_bwd[0].float()
        ts_all = timestamps[0].to(device=device, dtype=torch.float32)

    viewmats = extrinsics_c2w[0].to(device=device, dtype=torch.float32).inverse()  # [V, 4, 4]
    R = viewmats[:, :3, :3]
    t_vec = viewmats[:, :3, 3:]
    cam_pos = -(R.mT @ t_vec).squeeze(-1)  # [V, 3]

    if agg == "max":
        acc = torch.zeros(n, dtype=torch.float32, device=device)
    elif agg == "mean":
        acc = torch.zeros(n, dtype=torch.float32, device=device)
    else:
        raise ValueError(f"Unknown agg mode: {agg}")

    for start in range(0, v_total, chunk_size):
        end = min(start + chunk_size, v_total)
        cur_v = end - start

        if is_4d:
            ts_c = ts_all[start:end].view(cur_v, 1)  # [cur_v, 1]
            delta_t = (ts_c - t0.unsqueeze(0)).unsqueeze(-1)  # [cur_v, N, 1]
            fwd = delta_t >= 0
            ms3 = torch.where(fwd, ms3_fwd0.unsqueeze(0), ms3_bwd0.unsqueeze(0))
            xyz_c = means0.unsqueeze(0) + ms3 * torch.abs(delta_t)
            op_c = base_op.unsqueeze(0) * compute_marginal_t(ts_c, t0.unsqueeze(0), cov_t0.unsqueeze(0))
        else:
            xyz_c = means0.unsqueeze(0).expand(cur_v, -1, -1)
            op_c = base_op.unsqueeze(0).expand(cur_v, -1)

        if has_osh and osh_features is not None:
            dirs = F.normalize(xyz_c - cam_pos[start:end].unsqueeze(1), dim=-1)
            osh_3 = osh_features.unsqueeze(0).expand(cur_v, -1, -1, 3)
            sh_val = spherical_harmonics(sh_degree, dirs, osh_3)[..., 0]
            op_c = (op_c + sh_val).clamp(0.0, 1.0)
        else:
            op_c = op_c.clamp(0.0, 1.0)

        if agg == "max":
            acc = torch.maximum(acc, op_c.max(dim=0).values)
        else:
            acc = acc + op_c.sum(dim=0)

    if agg == "mean":
        acc = acc / float(v_total)

    return acc


def compute_scores(
    gaussians: Gaussians,
    method: ScoringMethod,
    extrinsics_c2w: Tensor | None = None,
    timestamps: Tensor | None = None,
    lam: float = 0.5,
    p_low: float = 0.05,
    p_high: float = 0.95,
    chunk_size: int = 2,
    eff_agg: str = "max",
    cached_effective_opacity: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor | float]]:
    """Compute importance score vector [N] and diagnostic metadata."""
    assert_batch_one(gaussians)
    n = int(gaussians.means.shape[1])
    device = gaussians.means.device
    if valid_mask is None:
        valid_mask = compute_valid_mask(gaussians)

    diag: dict[str, Tensor | float] = {}

    if method == "none":
        return torch.ones(n, dtype=torch.float32, device=device), diag

    if method == "opacity":
        scores = gaussians.opacities[0].float()
        return scores, diag

    if method == "threshold_001":
        return gaussians.opacities[0].float(), diag

    if method in ("effective_opacity", "motion_lifespan", "motion_only", "lifespan_only"):
        if cached_effective_opacity is not None:
            A = cached_effective_opacity.to(device=device, dtype=torch.float32)
        else:
            if extrinsics_c2w is None:
                raise ValueError(f"method={method} requires extrinsics_c2w (input cameras).")
            A = compute_effective_opacity(
                gaussians, extrinsics_c2w, timestamps, chunk_size=chunk_size, agg=eff_agg
            )
        diag["effective_opacity"] = A

        if method == "effective_opacity" or lam == 0.0:
            # Exact reduction to effective_opacity when lambda == 0
            return A, diag

        if method == "motion_lifespan":
            m_raw = compute_motion_magnitude(gaussians)
            l_raw = cov_t_to_dt(gaussians.cov_t[0])
            M = robust_percentile_normalize(m_raw, valid_mask, p_low=p_low, p_high=p_high)
            L = robust_percentile_normalize(l_raw, valid_mask, p_low=p_low, p_high=p_high)
            diag["motion_norm"] = M
            diag["lifespan_norm"] = L
            scores = A * (1.0 + lam * M * (1.0 - L))
            return scores, diag

        if method == "motion_only":
            m_raw = compute_motion_magnitude(gaussians)
            M = robust_percentile_normalize(m_raw, valid_mask, p_low=p_low, p_high=p_high)
            diag["motion_norm"] = M
            scores = A * (1.0 + lam * M)
            return scores, diag

        if method == "lifespan_only":
            l_raw = cov_t_to_dt(gaussians.cov_t[0])
            L = robust_percentile_normalize(l_raw, valid_mask, p_low=p_low, p_high=p_high)
            diag["lifespan_norm"] = L
            scores = A * (1.0 + lam * (1.0 - L))
            return scores, diag

    raise ValueError(f"Unsupported scoring method: {method}")


def select_keep_indices(
    gaussians: Gaussians,
    method: ScoringMethod,
    prune_ratio: float,
    seed: int = 0,
    extrinsics_c2w: Tensor | None = None,
    timestamps: Tensor | None = None,
    lam: float = 0.5,
    p_low: float = 0.05,
    p_high: float = 0.95,
    chunk_size: int = 2,
    eff_agg: str = "max",
    cached_effective_opacity: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Return sorted keep_indices [K] and lightweight stats dict."""
    assert_batch_one(gaussians)
    n_total = int(gaussians.means.shape[1])
    device = gaussians.means.device
    valid_mask = compute_valid_mask(gaussians)
    n_valid = int(valid_mask.sum().item())

    if method == "none":
        idx = torch.arange(n_total, dtype=torch.long, device=device)
        return idx, {"n_total": n_total, "n_valid": n_valid, "n_kept": n_total, "retention_ratio": 1.0}

    if method == "threshold_001":
        keep_mask = valid_mask & (gaussians.opacities[0].float() >= 0.01)
        idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        n_kept = int(idx.numel())
        return idx, {"n_total": n_total, "n_valid": n_valid, "n_kept": n_kept, "retention_ratio": n_kept / n_total}

    if prune_ratio == 0.0:
        idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_kept = int(idx.numel())
        return idx, {"n_total": n_total, "n_valid": n_valid, "n_kept": n_kept, "retention_ratio": n_kept / n_total}

    k = exact_keep_count(n_valid, prune_ratio)
    k = min(k, n_valid)

    if method == "random":
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(int(valid_idx.numel()), generator=gen)[:k].to(device=device)
        idx = valid_idx.index_select(0, perm)
        idx, _ = torch.sort(idx)
        return idx, {"n_total": n_total, "n_valid": n_valid, "n_kept": int(idx.numel()), "retention_ratio": int(idx.numel()) / n_total}

    scores, _ = compute_scores(
        gaussians=gaussians,
        method=method,
        extrinsics_c2w=extrinsics_c2w,
        timestamps=timestamps,
        lam=lam,
        p_low=p_low,
        p_high=p_high,
        chunk_size=chunk_size,
        eff_agg=eff_agg,
        cached_effective_opacity=cached_effective_opacity,
        valid_mask=valid_mask,
    )
    idx = select_topk_deterministic(scores, valid_mask, k)
    n_kept = int(idx.numel())
    return idx, {"n_total": n_total, "n_valid": n_valid, "n_kept": n_kept, "retention_ratio": n_kept / n_total}
