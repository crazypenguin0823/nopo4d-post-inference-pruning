"""Task 2: Deep distribution analysis of NoPo4D Gaussians and pruning effects.

Computes full quantiles (min, p1, p5, p10, p25, p50, p75, p90, p95, p99, p99.9, max, mean, std)
for opacity, effective_opacity, cov_t, lifespan (dt), velocity, scale, temporal center,
checks cov_t concentration around 0.037, exact duplicate values/ties, correlation with
GT dynamic mask (STRICTLY post-hoc evaluation only), per-camera/time/tile retention rates,
and RGB brightness / dark-region error / white-hole ratio.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nopo4d_prune.io import load_cache, move_gaussians
from nopo4d_prune.metrics import build_gt_motion_mask
from nopo4d_prune.scoring import (
    compute_effective_opacity,
    compute_motion_magnitude,
    compute_valid_mask,
    cov_t_to_dt,
    select_keep_indices,
)
from nopo4d_prune.v2_voxel import select_local_voxel_topk
from PIL import Image
from torchvision import transforms

OUT_DIR = ROOT / "results" / "phase5_v3" / "distribution"
CACHE_PATH = ROOT / "cache" / "official_example_encoded.pt"

QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 1.0)
Q_NAMES = ("min", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "p99.9", "max")


def summarize_tensor(x: torch.Tensor) -> dict[str, float]:
    f = x.detach().float().reshape(-1)
    # Deterministic subsample for torch.quantile limit if > 1.5M
    if f.numel() > 1_500_000:
        step = max(1, f.numel() // 1_500_000)
        fq = f[::step]
    else:
        fq = f
    qs = torch.quantile(fq, torch.tensor(QUANTILES, device=fq.device, dtype=torch.float32)).cpu().tolist()
    out = {k: round(float(v), 7) for k, v in zip(Q_NAMES, qs)}
    out["mean"] = round(float(f.mean().item()), 7)
    out["std"] = round(float(f.std().item()), 7)
    # Exact tie / duplicate diagnostics on full rounded? Check exact unique ratio on subsample for speed
    u_count = int(torch.unique(fq).numel())
    out["unique_count_sub"] = u_count
    out["sub_size"] = int(fq.numel())
    out["unique_ratio_sub"] = round(u_count / max(1, int(fq.numel())), 6)
    return out


def verify_flatten_mapping(gaussians, input_timestamps: torch.Tensor, meta: dict) -> dict:
    """Mathematically verify 1-to-1 pixel-aligned flatten order from gaussian_head.py."""
    voxelizer_active = bool(meta.get("voxelizer_active", False))
    n = int(gaussians.means.shape[1])
    num_cameras = int(meta["num_cameras"])
    num_frames = int(meta["num_frames"])
    H, W = int(meta["image_shape"][0]), int(meta["image_shape"][1])
    v_total = num_cameras * num_frames
    expected_n = v_total * H * W
    if voxelizer_active or n != expected_n:
        return {"one_to_one_valid": False, "voxelizer_active": voxelizer_active, "n": n, "expected_n": expected_n}

    # Verify timestamps tensor matches view_id = idx // (H * W)
    expected_t = input_timestamps[0].view(v_total, 1, 1).expand(v_total, H, W).reshape(n).to(gaussians.t.device)
    max_t_err = float((gaussians.t[0].float() - expected_t.float()).abs().max().item())
    return {
        "one_to_one_valid": max_t_err < 1e-6,
        "voxelizer_active": False,
        "n": n,
        "expected_n": expected_n,
        "max_timestamp_mismatch": max_t_err,
        "layout": "(cam, frame, y, x) row-major",
    }


def retention_breakdown(kept_idx: torch.Tensor, n_total: int, num_cameras: int, num_frames: int, H: int, W: int) -> dict:
    mask = torch.zeros(n_total, dtype=torch.bool, device=kept_idx.device)
    mask[kept_idx] = True
    m4 = mask.view(num_cameras, num_frames, H, W).float()
    per_cam = [round(float(m4[c].mean().item()), 5) for c in range(num_cameras)]
    per_frame = [round(float(m4[:, t].mean().item()), 5) for t in range(num_frames)]
    # 16x16 tiles retention stats across all views
    th, tw = H // 16, W // 16
    tiles = m4.view(num_cameras * num_frames, th, 16, tw, 16).mean(dim=(2, 4)).reshape(-1)
    return {
        "overall": round(float(mask.float().mean().item()), 6),
        "per_camera": per_cam,
        "per_frame": per_frame,
        "tile16_min": round(float(tiles.min().item()), 4),
        "tile16_p5": round(float(torch.quantile(tiles, 0.05).item()), 4),
        "tile16_p50": round(float(torch.quantile(tiles, 0.50).item()), 4),
        "tile16_p95": round(float(torch.quantile(tiles, 0.95).item()), 4),
        "tile16_max": round(float(tiles.max().item()), 4),
        "tile16_std": round(float(tiles.std().item()), 4),
        "tile16_zero_frac": round(float((tiles == 0).float().mean().item()), 5),
    }


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float() - a.float().mean()
    bf = b.float() - b.float().mean()
    denom = (af.norm() * bf.norm()).clamp_min(1e-12)
    return round(float((af * bf).sum().item() / denom.item()), 6)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_cache(CACHE_PATH, device="cuda")
    meta = data["meta"]
    g = data["gaussians"]
    ext = data["extrinsic_c2w"]
    ts = data["input_timestamps"]
    H, W = meta["image_shape"]
    num_cameras = meta["num_cameras"]
    num_frames = meta["num_frames"]
    n_total = int(g.means.shape[1])

    # 1. Verify exact pixel-aligned flatten mapping
    mapping = verify_flatten_mapping(g, ts, meta)
    print("Flatten mapping:", mapping)

    valid = compute_valid_mask(g)
    op = g.opacities[0].float()
    eff_op = compute_effective_opacity(g, ext, ts, chunk_size=2, agg="max")
    cov_t = g.cov_t[0].float()
    dt = cov_t_to_dt(cov_t)
    vel = compute_motion_magnitude(g)
    scale_max = g.scales[0].float().amax(dim=-1)
    scale_mean = g.scales[0].float().mean(dim=-1)
    t_center = g.t[0].float()

    # 2. Full parameter stats
    param_stats = {
        "opacity": summarize_tensor(op[valid]),
        "effective_opacity": summarize_tensor(eff_op[valid]),
        "cov_t": summarize_tensor(cov_t[valid]),
        "lifespan_dt": summarize_tensor(dt[valid]),
        "velocity_max": summarize_tensor(vel[valid]),
        "scale_max": summarize_tensor(scale_max[valid]),
        "scale_mean": summarize_tensor(scale_mean[valid]),
        "t_center": summarize_tensor(t_center[valid]),
    }

    # 3. Special cov_t concentration & ties checks
    near_037_001 = float(((cov_t >= 0.036) & (cov_t <= 0.038)).float().mean().item())
    near_037_005 = float(((cov_t >= 0.032) & (cov_t <= 0.042)).float().mean().item())
    exact_top_cov_t_vals, exact_top_cov_t_cnts = torch.unique(cov_t, return_counts=True)
    top5_c = torch.topk(exact_top_cov_t_cnts, k=min(5, int(exact_top_cov_t_cnts.numel())))
    top_cov_t_modes = [
        {"value": round(float(exact_top_cov_t_vals[i].item()), 7), "count": int(c.item()), "frac": round(float(c.item()) / n_total, 5)}
        for c, i in zip(top5_c.values, top5_c.indices)
    ]

    # Top-K boundary tie checks for opacity & effective_opacity at r=0.3
    k70 = int(round(n_total * 0.7))
    op_sorted, _ = torch.sort(op, descending=True)
    op_thresh = float(op_sorted[k70 - 1].item())
    op_ties_at_k = int((op == op_thresh).sum().item())
    eff_sorted, _ = torch.sort(eff_op, descending=True)
    eff_thresh = float(eff_sorted[k70 - 1].item())
    eff_ties_at_k = int((eff_op == eff_thresh).sum().item())

    # 4. Post-hoc correlation with GT dynamic motion mask (STRICTLY evaluation only!)
    img_dir = Path(meta["image_dir"])
    to_t = transforms.ToTensor()
    input_imgs = torch.stack([to_t(Image.open(img_dir / fn).convert("RGB")) for fn in meta["filenames"]]).to("cuda")
    gt_mask, coverage = build_gt_motion_mask(input_imgs, num_cameras=num_cameras, threshold=0.04)
    gt_mask_flat = gt_mask.reshape(-1).float()
    img_luma = input_imgs.mean(dim=1).reshape(-1)  # pixel brightness [N]

    corr_with_dynamic_mask = {
        "motion_mask_coverage": round(coverage, 6),
        "opacity_vs_dyn": pearson_corr(op, gt_mask_flat),
        "eff_opacity_vs_dyn": pearson_corr(eff_op, gt_mask_flat),
        "velocity_vs_dyn": pearson_corr(vel, gt_mask_flat),
        "cov_t_vs_dyn": pearson_corr(cov_t, gt_mask_flat),
        "lifespan_dt_vs_dyn": pearson_corr(dt, gt_mask_flat),
        "opacity_vs_luma": pearson_corr(op, img_luma),
        "eff_opacity_vs_luma": pearson_corr(eff_op, img_luma),
        "vel_mean_dyn": round(float(vel[gt_mask_flat > 0.5].mean().item()), 6),
        "vel_mean_static": round(float(vel[gt_mask_flat <= 0.5].mean().item()), 6),
        "op_mean_dyn": round(float(op[gt_mask_flat > 0.5].mean().item()), 6),
        "op_mean_static": round(float(op[gt_mask_flat <= 0.5].mean().item()), 6),
        "op_mean_dark_luma_lt_0.2": round(float(op[img_luma < 0.2].mean().item()), 6),
        "op_mean_bright_luma_gt_0.6": round(float(op[img_luma > 0.6].mean().item()), 6),
    }

    # 5. Per-camera / per-time / per-tile retention rates for Random, Opacity, v2 (r=0.3)
    idx_rand, _ = select_keep_indices(g, "random", 0.3, seed=0)
    idx_op, _ = select_keep_indices(g, "opacity", 0.3)
    idx_eff, _ = select_keep_indices(g, "effective_opacity", 0.3, extrinsics_c2w=ext, timestamps=ts)
    idx_v2, _ = select_local_voxel_topk(eff_op, valid, g.means[0], g.t[0], prune_ratio=0.3, voxel_size=0.02, time_bins=4)

    retention = {
        "random_s0_r30": retention_breakdown(idx_rand, n_total, num_cameras, num_frames, H, W),
        "opacity_r30": retention_breakdown(idx_op, n_total, num_cameras, num_frames, H, W),
        "eff_opacity_r30": retention_breakdown(idx_eff, n_total, num_cameras, num_frames, H, W),
        "v2_vox0.02_effop_r30": retention_breakdown(idx_v2, n_total, num_cameras, num_frames, H, W),
    }

    report = {
        "flatten_mapping": mapping,
        "n_total": n_total,
        "n_valid": int(valid.sum().item()),
        "param_stats": param_stats,
        "cov_t_diagnostics": {
            "frac_in_0.036_0.038": round(near_037_001, 5),
            "frac_in_0.032_0.042": round(near_037_005, 5),
            "top5_exact_modes": top_cov_t_modes,
        },
        "topk_tie_diagnostics_r30": {
            "opacity_k70_threshold": round(op_thresh, 7),
            "opacity_exact_ties_at_k70": op_ties_at_k,
            "eff_opacity_k70_threshold": round(eff_thresh, 7),
            "eff_opacity_exact_ties_at_k70": eff_ties_at_k,
        },
        "posthoc_correlations": corr_with_dynamic_mask,
        "retention_breakdown_r30": retention,
    }
    out_path = OUT_DIR / "distribution_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "cov_t_0.036_0.038": report["cov_t_diagnostics"]["frac_in_0.036_0.038"],
        "cov_t_0.032_0.042": report["cov_t_diagnostics"]["frac_in_0.032_0.042"],
        "op_ties_at_k70": op_ties_at_k,
        "eff_ties_at_k70": eff_ties_at_k,
        "corr": corr_with_dynamic_mask,
        "retention_tile16_zero_frac": {k: v["tile16_zero_frac"] for k, v in retention.items()},
        "retention_per_cam": {k: v["per_camera"] for k, v in retention.items()},
        "retention_per_frame": {k: v["per_frame"] for k, v in retention.items()},
    }, indent=2))
    print(f"Saved full distribution report to {out_path}")


if __name__ == "__main__":
    main()
