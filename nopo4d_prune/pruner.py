"""Physical pruning of NoPo4D Gaussians dataclass (no zero-opacity fakes)."""

from __future__ import annotations

import torch
from torch import Tensor

from .io import GAUSSIAN_FIELDS, assert_batch_one, NOPO4D_ROOT
import sys

if str(NOPO4D_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.types import Gaussians


def prune_gaussians(
    gaussians: Gaussians,
    keep_indices: Tensor,
    sort_indices: bool = True,
) -> Gaussians:
    """Return a NEW Gaussians instance containing only keep_indices.

    - Physically shrinks EVERY non-None field (including SH, bidirectional
      velocities, angular velocities, temporal center/cov, opacity_sh).
    - Never mutates the input Gaussians.
    - By default sorts kept indices ascending to preserve original index order.
    """
    assert_batch_one(gaussians)
    n_total = int(gaussians.means.shape[1])

    idx = keep_indices.reshape(-1).to(dtype=torch.long, device=gaussians.means.device)
    if idx.numel() > 0:
        if int(idx.min().item()) < 0 or int(idx.max().item()) >= n_total:
            raise ValueError(
                f"keep_indices out of bounds for N={n_total}: min={int(idx.min())}, max={int(idx.max())}"
            )
    if sort_indices and idx.numel() > 1:
        idx, _ = torch.sort(idx)

    kwargs = {}
    for field in GAUSSIAN_FIELDS:
        t = getattr(gaussians, field, None)
        if t is None:
            kwargs[field] = None
        else:
            kwargs[field] = t.index_select(dim=1, index=idx).contiguous()

    return Gaussians(**kwargs)


def exact_keep_count(n_total: int, prune_ratio: float) -> int:
    """Convert prune_ratio in [0, 1] to an exact integer keep count K."""
    if not (0.0 <= prune_ratio <= 1.0):
        raise ValueError(f"prune_ratio must be in [0, 1], got {prune_ratio}")
    if prune_ratio == 0.0:
        return n_total
    if prune_ratio == 1.0:
        return 0
    return int(round(n_total * (1.0 - prune_ratio)))


def select_topk_deterministic(scores: Tensor, valid_mask: Tensor, k: int) -> Tensor:
    """Select exact top-K indices from valid_mask with deterministic tie-breaking.

    Ties are broken by ascending original index (earlier index wins), using
    `torch.topk` on valid scores or stable argsort.
    """
    n_total = int(scores.shape[0])
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    if k >= n_total:
        return torch.arange(n_total, dtype=torch.long, device=scores.device)

    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        raise ValueError("No valid Gaussians available to select from.")
    if k > int(valid_idx.numel()):
        raise ValueError(
            f"Requested K={k} exceeds valid Gaussian count={int(valid_idx.numel())}"
        )

    valid_scores = scores.index_select(0, valid_idx)
    # Stable descending sort preserves ascending order for ties (smaller original index wins)
    order = torch.argsort(valid_scores, descending=True, stable=True)
    chosen = valid_idx.index_select(0, order[:k])
    chosen, _ = torch.sort(chosen)
    return chosen
