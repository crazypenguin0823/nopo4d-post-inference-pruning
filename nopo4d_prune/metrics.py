"""Image quality and dynamic-region evaluation metrics.

NOTE: Dynamic motion masks derived from fixed-camera GT frame differences
are STRICTLY for evaluation reporting, NEVER for pruning or scoring.
"""

from __future__ import annotations

import torch
from torch import Tensor
import numpy as np
from skimage.metrics import structural_similarity as sk_ssim


def compute_psnr(pred: Tensor, target: Tensor, mask: Tensor | None = None, eps: float = 1e-10) -> float:
    """Compute PSNR (dB) on tensors of shape (V, 3, H, W) or (3, H, W) in [0, 1]."""
    p = pred.detach().float().clamp(0.0, 1.0)
    t = target.detach().float().clamp(0.0, 1.0)
    if p.ndim == 3:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
    sq_err = (p - t) ** 2  # [V, 3, H, W]

    if mask is not None:
        m = mask.detach().to(device=p.device, dtype=torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            m = m.unsqueeze(1)
        m = m.expand_as(sq_err)
        denom = m.sum().clamp_min(1.0)
        mse = (sq_err * m).sum() / denom
    else:
        mse = sq_err.mean()

    return float((-10.0 * torch.log10(mse.clamp_min(eps))).item())


def compute_ssim(pred: Tensor, target: Tensor) -> float:
    """Compute mean SSIM across frames (V, 3, H, W) in [0, 1] using scikit-image."""
    p = pred.detach().float().clamp(0.0, 1.0).cpu().numpy()
    t = target.detach().float().clamp(0.0, 1.0).cpu().numpy()
    if p.ndim == 3:
        p = p[None]
        t = t[None]
    vals = []
    for i in range(p.shape[0]):
        img_p = np.transpose(p[i], (1, 2, 0))
        img_t = np.transpose(t[i], (1, 2, 0))
        vals.append(float(sk_ssim(img_t, img_p, data_range=1.0, channel_axis=2)))
    return float(np.mean(vals))


class LPIPSMetric:
    """Lazy-loaded LPIPS metric (AlexNet) for tensors in [0, 1]."""

    def __init__(self, device: torch.device | str = "cuda", net: str = "alex") -> None:
        import lpips
        self.device = torch.device(device)
        self.fn = lpips.LPIPS(net=net, verbose=False).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, pred: Tensor, target: Tensor, chunk_size: int = 8) -> float:
        p = pred.detach().float().clamp(0.0, 1.0).to(self.device) * 2.0 - 1.0
        t = target.detach().float().clamp(0.0, 1.0).to(self.device) * 2.0 - 1.0
        if p.ndim == 3:
            p = p.unsqueeze(0)
            t = t.unsqueeze(0)
        vals = []
        for s in range(0, p.shape[0], chunk_size):
            e = min(s + chunk_size, p.shape[0])
            v = self.fn(p[s:e], t[s:e])
            vals.append(v.view(-1).cpu())
        return float(torch.cat(vals).mean().item())


def build_gt_motion_mask(
    images: Tensor,
    num_cameras: int,
    threshold: float = 0.04,
) -> tuple[Tensor, float]:
    """Build per-frame dynamic motion mask [V, H, W] from fixed-camera GT frame diffs.

    images: camera-major [V, 3, H, W] in [0, 1].
    For each frame (c, t), computes max absolute RGB difference against adjacent
    frame(s) in the same camera. Returns (bool mask [V, H, W], pixel_coverage_ratio).
    """
    v_total, _, h, w = images.shape
    num_frames = v_total // num_cameras
    imgs = images.detach().float().clamp(0.0, 1.0).view(num_cameras, num_frames, 3, h, w)
    mask = torch.zeros(num_cameras, num_frames, h, w, dtype=torch.bool, device=images.device)

    for t in range(num_frames):
        diff = torch.zeros(num_cameras, h, w, dtype=torch.float32, device=images.device)
        if t > 0:
            diff = torch.maximum(diff, (imgs[:, t] - imgs[:, t - 1]).abs().amax(dim=1))
        if t + 1 < num_frames:
            diff = torch.maximum(diff, (imgs[:, t] - imgs[:, t + 1]).abs().amax(dim=1))
        mask[:, t] = diff >= threshold

    mask_flat = mask.view(v_total, h, w)
    coverage = float(mask_flat.float().mean().item())
    return mask_flat, coverage
