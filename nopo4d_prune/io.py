"""I/O utilities for cached NoPo4D encoder outputs and tensor inspection."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

NOPO4D_ROOT = Path("/mnt/e/VP/upstream/NoPo4D")
if str(NOPO4D_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPO4D_ROOT))

from src.model.types import Gaussians

GAUSSIAN_FIELDS: tuple[str, ...] = (
    "means",
    "harmonics",
    "opacities",
    "scales",
    "rotations",
    "t",
    "cov_t",
    "ms3_fwd",
    "ms3_bwd",
    "omega_fwd",
    "omega_bwd",
    "opacity_sh",
)


def assert_batch_one(gaussians: Gaussians) -> None:
    """Enforce batch size == 1 for pruning and evaluation."""
    if gaussians.means.ndim != 3:
        raise ValueError(f"Expected gaussians.means to have shape (B, N, 3), got {tuple(gaussians.means.shape)}")
    if gaussians.means.shape[0] != 1:
        raise ValueError(
            f"Only batch_size=1 is supported, got batch_size={gaussians.means.shape[0]}"
        )


def gaussian_bytes(gaussians: Gaussians) -> int:
    """Exact byte size of all non-None tensors in a Gaussians dataclass."""
    total = 0
    for field in GAUSSIAN_FIELDS:
        t = getattr(gaussians, field, None)
        if t is not None:
            total += t.numel() * t.element_size()
    return total


def move_gaussians(gaussians: Gaussians, device: torch.device | str) -> Gaussians:
    """Return a new Gaussians instance with all non-None tensors moved to device."""
    kwargs: dict[str, Any] = {}
    for field in GAUSSIAN_FIELDS:
        t = getattr(gaussians, field, None)
        kwargs[field] = t.to(device) if t is not None else None
    return Gaussians(**kwargs)


def clone_gaussians(gaussians: Gaussians) -> Gaussians:
    """Return a deep clone of a Gaussians instance."""
    kwargs: dict[str, Any] = {}
    for field in GAUSSIAN_FIELDS:
        t = getattr(gaussians, field, None)
        kwargs[field] = t.clone() if t is not None else None
    return Gaussians(**kwargs)


def load_cache(cache_path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Load a cached encoder output produced by run_official_baseline.py or cli encode."""
    payload = torch.load(Path(cache_path), map_location="cpu", weights_only=False)
    g_dict = payload["gaussians"]
    kwargs = {
        field: (g_dict[field].to(device) if g_dict.get(field) is not None else None)
        for field in GAUSSIAN_FIELDS
    }
    gaussians = Gaussians(**kwargs)
    assert_batch_one(gaussians)
    return {
        "meta": payload["meta"],
        "gaussians": gaussians,
        "extrinsic_c2w": payload["extrinsic_c2w"].to(device),
        "intrinsic": payload["intrinsic"].to(device),
        "input_timestamps": payload["input_timestamps"].to(device),
    }
