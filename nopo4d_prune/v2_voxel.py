"""Stage 3 v2: Spatial-temporal voxel-hash local quota pruning (NO N x N matrix).

Motivation from v1 failure analysis:
On NoPo4D (feed-forward pixel-aligned 4DGS with white background), global top-K
by opacity / effective_opacity systematically erases entire dark/low-texture
regions (e.g. windows, table shadows) composed of overlapping low-opacity Gaussians,
leaving massive white holes (14.2 dB vs Random 36.2 dB at r=30%).

v2 tests allocating the pruning budget PER spatial-temporal voxel cell (using
exact voxel hashing, O(N), zero N x N distance matrix), ranking inside each voxel
by:
  - v2_effop: effective_opacity A
  - v2_plan_a: A * (1 + lam * M * (1 - L))
Always guarantees every occupied region keeps at least `min_per_voxel >= 1`
Gaussian when budget allows.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .io import assert_batch_one
from .pruner import exact_keep_count


def voxel_hash_keys(means: Tensor, t: Tensor | None, voxel_size: float, time_bins: int = 4) -> Tensor:
    """Compute 1D int64 spatial-temporal voxel hash keys (O(N), no N x N matrix)."""
    coords = torch.floor(means.float() / max(voxel_size, 1e-6)).to(torch.int64)
    if t is not None:
        tb = torch.clamp(torch.floor(t.float() * time_bins), 0, time_bins - 1).to(torch.int64)
    else:
        tb = torch.zeros(coords.shape[0], dtype=torch.int64, device=coords.device)
    # Mix coordinates into 64-bit hash (collision negligible for ~3M points)
    p1 = 73856093
    p2 = 19349663
    p3 = 83492791
    p4 = 2654435761
    return coords[:, 0] * p1 ^ coords[:, 1] * p2 ^ coords[:, 2] * p3 ^ tb * p4


def select_local_voxel_topk(
    scores: Tensor,
    valid_mask: Tensor,
    means: Tensor,
    t: Tensor | None,
    prune_ratio: float,
    voxel_size: float = 0.05,
    time_bins: int = 4,
) -> tuple[Tensor, dict[str, float]]:
    """Keep proportional quota inside each (x, y, z, t) voxel, guaranteeing >=1 per voxel.

    All operations are O(N log N) via sorting on hash keys — zero N x N matrices.
    """
    n_total = int(scores.shape[0])
    device = scores.device
    target_k = exact_keep_count(n_total, prune_ratio)

    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    target_k = min(target_k, n_valid)

    if target_k == n_total:
        return torch.arange(n_total, dtype=torch.long, device=device), {
            "n_total": n_total, "n_valid": n_valid, "n_kept": n_total, "retention_ratio": 1.0, "n_voxels": 0,
        }

    keys = voxel_hash_keys(means[valid_idx], t[valid_idx] if t is not None else None, voxel_size, time_bins)
    unique_keys, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    n_voxels = int(unique_keys.numel())

    # Sort valid points by (voxel_id ASC, score DESC) using a single composite sort
    v_scores = scores[valid_idx].float()
    # First stable-sort by score descending
    ord_score = torch.argsort(v_scores, descending=True, stable=True)
    inv_s = inverse[ord_score]
    # Then stable-sort by voxel id ascending => preserves score DESC inside each voxel
    ord_vox = torch.argsort(inv_s, descending=False, stable=True)
    sorted_global_idx = valid_idx[ord_score[ord_vox]]
    sorted_vox = inv_s[ord_vox]

    # Compute rank within each voxel: 0, 1, ..., count_v - 1
    voxel_starts = torch.zeros(n_voxels, dtype=torch.long, device=device)
    if n_voxels > 1:
        voxel_starts[1:] = torch.cumsum(counts[:-1], dim=0)
    ranks = torch.arange(n_valid, dtype=torch.long, device=device) - voxel_starts[sorted_vox]

    # Proportional quota per voxel with min 1 (if budget allows)
    keep_frac = target_k / float(n_valid)
    raw_quota = counts.float() * keep_frac
    quotas = torch.clamp(torch.floor(raw_quota).to(torch.long), min=1)
    quotas = torch.minimum(quotas, counts)

    # Adjust total kept to match exact target_k
    cur_k = int(quotas.sum().item())
    if cur_k > target_k:
        # Reduce voxels with largest quota > 1 first
        excess = cur_k - target_k
        reducible = torch.nonzero(quotas > 1, as_tuple=False).squeeze(-1)
        if reducible.numel() > 0:
            # Take largest fractional shortfall (floor error)
            # Prioritize voxels whose quota - raw_quota is largest
            diff = quotas[reducible].float() - raw_quota[reducible]
            order = torch.argsort(diff, descending=True)
            chosen = reducible[order[: min(excess, reducible.numel())]]
            quotas[chosen] -= 1
            cur_k = int(quotas.sum().item())
            if cur_k > target_k:
                # Still over (rare): trim one more from any voxel with quota > 1
                reducible2 = torch.nonzero(quotas > 1, as_tuple=False).squeeze(-1)
                step = min(cur_k - target_k, int(reducible2.numel()))
                if step > 0:
                    quotas[reducible2[:step]] -= 1
    elif cur_k < target_k:
        deficit = target_k - cur_k
        growable = torch.nonzero(quotas < counts, as_tuple=False).squeeze(-1)
        if growable.numel() > 0:
            diff = raw_quota[growable] - quotas[growable].float()
            order = torch.argsort(diff, descending=True)
            chosen = growable[order[: min(deficit, growable.numel())]]
            quotas[chosen] += 1

    keep_mask = ranks < quotas[sorted_vox]
    kept = sorted_global_idx[keep_mask]
    # Exact tie trim/fill if tiny rounding residual remains
    if kept.numel() > target_k:
        kept = kept[:target_k]
    kept, _ = torch.sort(kept)
    n_kept = int(kept.numel())

    return kept, {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_kept": n_kept,
        "retention_ratio": n_kept / n_total,
        "n_voxels": n_voxels,
    }
