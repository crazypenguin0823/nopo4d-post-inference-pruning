"""Phase 5 (Task 3): Plan A v3 — Distribution-Preserving Adaptive Gaussian Pruning.

Implements:
- GPU randperm baseline (matches exact uniform distribution on CUDA)
- V3-A: Stratified Random Pruning (camera, camera+time, camera+time+tile [8/16/32], voxel+random)
        using exact largest-remainder quota allocation so total kept == K exactly.
- V3-B: Weighted Random Pruning without replacement via Gumbel-Top-K
        w = 1 + alpha * M * (1 - L)   (alpha=0 degrades to uniform random!)
        plus motion-only & lifespan-only ablations.
- V3-C: Stratified Motion-Aware Pruning (V3-A strata + V3-B Gumbel-Top-K within strata).
- V3-D: Opacity Compensation (applied cleanly on a cloned Gaussians without mutating upstream)
        alpha_new = 1 - (1 - alpha_old)^(1/p), blended by beta in [0, 1].
        beta=0 is strictly identical to uncompensated Gaussians.
        NOTE: Compensating `base opacity` BEFORE `compute_marginal_t` and `opacity_sh`
        is an approximation of post-temporal/SH alpha compositing.

IMPORTANT: Pixel-aligned strata (camera/time/tile) strictly REQUIRE verified 1-to-1
flatten ordering (`voxelizer_active == False` and `N == V * H * W`).
"""

from __future__ import annotations

import torch
from torch import Tensor

from .io import assert_batch_one, clone_gaussians
from .pruner import exact_keep_count
from .scoring import (
    compute_motion_magnitude,
    compute_valid_mask,
    cov_t_to_dt,
    robust_percentile_normalize,
)
from .v2_voxel import voxel_hash_keys


def assert_pixel_aligned(n_total: int, num_cameras: int, num_frames: int, image_shape: tuple[int, int], voxelizer_active: bool = False) -> None:
    H, W = image_shape
    expected = num_cameras * num_frames * H * W
    if voxelizer_active:
        raise ValueError("Camera/time/tile stratified pruning requires voxelizer_active=False (1-to-1 pixel mapping).")
    if n_total != expected:
        raise ValueError(
            f"Camera/time/tile stratified pruning requires N={expected} (C={num_cameras}*T={num_frames}*H={H}*W={W}), got N={n_total}."
        )


def compute_group_ids(
    n_total: int,
    mode: str,
    num_cameras: int,
    num_frames: int,
    image_shape: tuple[int, int],
    tile_size: int = 16,
    means: Tensor | None = None,
    t: Tensor | None = None,
    voxel_size: float = 0.02,
    time_bins: int = 4,
    voxelizer_active: bool = False,
    device: torch.device | str = "cuda",
) -> Tensor:
    """Return int64 group_id tensor [N] for the requested stratification mode."""
    H, W = image_shape
    if mode == "voxel":
        if means is None:
            raise ValueError("mode='voxel' requires means tensor.")
        keys = voxel_hash_keys(means, t, voxel_size=voxel_size, time_bins=time_bins)
        _, inv = torch.unique(keys, return_inverse=True)
        return inv

    assert_pixel_aligned(n_total, num_cameras, num_frames, image_shape, voxelizer_active=voxelizer_active)
    idx = torch.arange(n_total, dtype=torch.int64, device=device)
    hw = H * W
    view_id = idx // hw
    cam_id = view_id // num_frames

    if mode == "camera":
        return cam_id
    if mode == "camera_time":
        return view_id  # cam_id * num_frames + frame_id
    if mode == "camera_time_tile":
        if H % tile_size != 0 or W % tile_size != 0:
            # Ceiling grid handles arbitrary H, W gracefully
            pass
        tw_count = (W + tile_size - 1) // tile_size
        th_count = (H + tile_size - 1) // tile_size
        pix = idx % hw
        y = pix // W
        x = pix % W
        ty = y // tile_size
        tx = x // tile_size
        return view_id * (th_count * tw_count) + ty * tw_count + tx

    raise ValueError(f"Unknown stratification mode: {mode}")


def largest_remainder_quotas(counts: Tensor, target_k: int) -> Tensor:
    """Allocate integer quotas summing EXACTLY to target_k using largest-remainder."""
    total = int(counts.sum().item())
    if target_k <= 0:
        return torch.zeros_like(counts)
    if target_k >= total:
        return counts.clone()

    raw = counts.double() * (float(target_k) / float(total))
    base = torch.floor(raw).to(torch.int64)
    base = torch.minimum(base, counts)
    rem = raw - base.double()
    deficit = target_k - int(base.sum().item())
    if deficit > 0:
        # Only groups with spare capacity (base < counts) can receive extra quota
        spare = counts > base
        rem_masked = torch.where(spare, rem, torch.full_like(rem, -1.0))
        # Stable descending sort by remainder
        order = torch.argsort(rem_masked, descending=True, stable=True)
        add_idx = order[:deficit]
        base[add_idx] += 1
    elif deficit < 0:
        excess = -deficit
        reducible = base > 0
        rem_masked = torch.where(reducible, rem, torch.full_like(rem, 2.0))
        order = torch.argsort(rem_masked, descending=False, stable=True)
        sub_idx = order[:excess]
        base[sub_idx] -= 1
    return base


def gumbel_keys(weights: Tensor, seed: int, device: torch.device | str) -> Tensor:
    """Compute Gumbel-Max / Gumbel-Top-K priority keys: log(w) + Gumbel(0, 1).

    When all weights are identical (e.g. w=1, alpha=0), reduces strictly to
    uniform random sampling without replacement!
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    u = torch.rand(weights.shape[0], generator=gen, device=device, dtype=torch.float32)
    u = u.clamp(min=1e-12, max=1.0 - 1e-7)
    gumbel = -torch.log(-torch.log(u))
    return torch.log(weights.float().clamp_min(1e-12)) + gumbel


def compute_v3_weights(
    gaussians,
    valid_mask: Tensor,
    alpha: float = 0.5,
    weight_mode: str = "motion_lifespan",
    p_low: float = 0.05,
    p_high: float = 0.95,
) -> Tensor:
    """Compute sampling weights w >= 1.0 for V3-B / V3-C.

    alpha=0 returns exact all-ones tensor (reduces to uniform random sampling).
    """
    n_total = int(gaussians.means.shape[1])
    device = gaussians.means.device
    if alpha == 0.0 or weight_mode == "uniform":
        return torch.ones(n_total, dtype=torch.float32, device=device)

    if weight_mode == "motion_lifespan":
        m = robust_percentile_normalize(compute_motion_magnitude(gaussians), valid_mask, p_low=p_low, p_high=p_high)
        l = robust_percentile_normalize(cov_t_to_dt(gaussians.cov_t[0]), valid_mask, p_low=p_low, p_high=p_high)
        return 1.0 + alpha * m * (1.0 - l)
    if weight_mode == "motion_only":
        m = robust_percentile_normalize(compute_motion_magnitude(gaussians), valid_mask, p_low=p_low, p_high=p_high)
        return 1.0 + alpha * m
    if weight_mode == "lifespan_only":
        l = robust_percentile_normalize(cov_t_to_dt(gaussians.cov_t[0]), valid_mask, p_low=p_low, p_high=p_high)
        return 1.0 + alpha * (1.0 - l)

    raise ValueError(f"Unknown weight_mode: {weight_mode}")


def select_random_gpu(gaussians, prune_ratio: float, seed: int = 0) -> tuple[Tensor, dict]:
    """GPU randperm baseline (exact uniform without replacement, sorted indices)."""
    assert_batch_one(gaussians)
    n_total = int(gaussians.means.shape[1])
    device = gaussians.means.device
    valid_mask = compute_valid_mask(gaussians)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    k = min(exact_keep_count(n_valid, prune_ratio), n_valid)

    if k >= n_valid:
        idx = valid_idx
    else:
        gen = torch.Generator(device=device).manual_seed(seed)
        perm = torch.randperm(n_valid, generator=gen, device=device)[:k]
        idx = valid_idx.index_select(0, perm)
    idx, _ = torch.sort(idx)
    return idx, {
        "n_total": n_total, "n_valid": n_valid, "n_kept": int(idx.numel()),
        "retention_ratio": int(idx.numel()) / n_total, "n_groups": 1,
    }


def select_weighted_random(
    gaussians,
    prune_ratio: float,
    alpha: float = 0.5,
    weight_mode: str = "motion_lifespan",
    seed: int = 0,
    p_low: float = 0.05,
    p_high: float = 0.95,
) -> tuple[Tensor, dict]:
    """V3-B: Weighted random sampling without replacement (Gumbel-Top-K)."""
    assert_batch_one(gaussians)
    n_total = int(gaussians.means.shape[1])
    device = gaussians.means.device
    valid_mask = compute_valid_mask(gaussians)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    k = min(exact_keep_count(n_valid, prune_ratio), n_valid)

    if k >= n_valid:
        idx = valid_idx
    else:
        w_all = compute_v3_weights(gaussians, valid_mask, alpha=alpha, weight_mode=weight_mode, p_low=p_low, p_high=p_high)
        keys = gumbel_keys(w_all.index_select(0, valid_idx), seed=seed, device=device)
        _, top_local = torch.topk(keys, k=k, sorted=False)
        idx = valid_idx.index_select(0, top_local)
    idx, _ = torch.sort(idx)
    return idx, {
        "n_total": n_total, "n_valid": n_valid, "n_kept": int(idx.numel()),
        "retention_ratio": int(idx.numel()) / n_total, "n_groups": 1,
    }


def select_stratified(
    gaussians,
    prune_ratio: float,
    strata_mode: str,
    num_cameras: int,
    num_frames: int,
    image_shape: tuple[int, int],
    tile_size: int = 16,
    voxel_size: float = 0.02,
    time_bins: int = 4,
    alpha: float = 0.0,
    weight_mode: str = "uniform",
    seed: int = 0,
    p_low: float = 0.05,
    p_high: float = 0.95,
    voxelizer_active: bool = False,
) -> tuple[Tensor, dict]:
    """V3-A (alpha=0, uniform) and V3-C (alpha>0, motion/lifespan weighted) stratified pruning.

    Uses exact largest-remainder quota allocation across groups and Gumbel-Top-K
    within each group. Always preserves original ascending index order.
    """
    assert_batch_one(gaussians)
    n_total = int(gaussians.means.shape[1])
    device = gaussians.means.device
    valid_mask = compute_valid_mask(gaussians)
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    k = min(exact_keep_count(n_valid, prune_ratio), n_valid)

    if k >= n_valid:
        idx = valid_idx
        idx, _ = torch.sort(idx)
        return idx, {
            "n_total": n_total, "n_valid": n_valid, "n_kept": int(idx.numel()),
            "retention_ratio": int(idx.numel()) / n_total, "n_groups": 1,
        }

    group_all = compute_group_ids(
        n_total=n_total,
        mode=strata_mode,
        num_cameras=num_cameras,
        num_frames=num_frames,
        image_shape=image_shape,
        tile_size=tile_size,
        means=gaussians.means[0] if strata_mode == "voxel" else None,
        t=gaussians.t[0] if (strata_mode == "voxel" and gaussians.t is not None) else None,
        voxel_size=voxel_size,
        time_bins=time_bins,
        voxelizer_active=voxelizer_active,
        device=device,
    )
    valid_groups = group_all.index_select(0, valid_idx)
    uniq_g, inverse, counts = torch.unique(valid_groups, return_inverse=True, return_counts=True)
    n_groups = int(uniq_g.numel())
    quotas = largest_remainder_quotas(counts, k)

    # Priority within each group via Gumbel-Top-K (uniform when alpha=0)
    w_all = compute_v3_weights(gaussians, valid_mask, alpha=alpha, weight_mode=weight_mode, p_low=p_low, p_high=p_high)
    keys = gumbel_keys(w_all.index_select(0, valid_idx), seed=seed, device=device)

    # Sort by (group_id ASC, key DESC) using two stable sorts
    ord_key = torch.argsort(keys, descending=True, stable=True)
    inv_k = inverse.index_select(0, ord_key)
    ord_grp = torch.argsort(inv_k, descending=False, stable=True)
    sorted_global_idx = valid_idx.index_select(0, ord_key.index_select(0, ord_grp))
    sorted_grp = inv_k.index_select(0, ord_grp)

    starts = torch.zeros(n_groups, dtype=torch.int64, device=device)
    if n_groups > 1:
        starts[1:] = torch.cumsum(counts[:-1], dim=0)
    ranks = torch.arange(n_valid, dtype=torch.int64, device=device) - starts.index_select(0, sorted_grp)
    keep_mask = ranks < quotas.index_select(0, sorted_grp)
    kept = sorted_global_idx[keep_mask]
    kept, _ = torch.sort(kept)

    return kept, {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_kept": int(kept.numel()),
        "retention_ratio": int(kept.numel()) / n_total,
        "n_groups": n_groups,
    }


def apply_opacity_compensation(gaussians, retention_ratio: float, beta: float = 0.0):
    """V3-D: Apply base opacity compensation on a NEW Gaussians copy (no upstream mutation).

    Candidate formula:
        alpha_target = 1 - (1 - alpha_old)^(1 / p)
        alpha_new    = alpha_old + beta * (alpha_target - alpha_old)
    When beta == 0.0, returns an exact uncompensated clone.
    NOTE: This modifies BASE opacity BEFORE `compute_marginal_t` and view-dependent
    `opacity_sh` addition + clamp(0, 1); it is therefore an approximation.
    """
    out = clone_gaussians(gaussians)
    if beta == 0.0 or retention_ratio >= 1.0:
        return out
    if retention_ratio <= 0.0:
        raise ValueError(f"retention_ratio must be in (0, 1], got {retention_ratio}")
    a_old = out.opacities.float().clamp(0.0, 1.0 - 1e-6)
    exponent = 1.0 / float(retention_ratio)
    a_target = 1.0 - torch.pow(1.0 - a_old, exponent)
    a_new = (a_old + float(beta) * (a_target - a_old)).clamp(0.0, 1.0)
    out.opacities = a_new.to(out.opacities.dtype)
    return out
