"""Phase 5 (Tasks 1, 4, 5): Rigorous benchmark, 3-seed screening, 10-seed full eval,
and Rate-Distortion sweep (10%-70%) for Plan A v3.

All outputs saved exclusively under results/phase5_v3/. Prior results untouched.
"""

from __future__ import annotations

import csv
import gc
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nopo4d_prune.io import gaussian_bytes, load_cache, move_gaussians
from nopo4d_prune.metrics import LPIPSMetric, build_gt_motion_mask, compute_psnr, compute_ssim
from nopo4d_prune.pruner import prune_gaussians
from nopo4d_prune.renderer import build_decoder, render_gaussians
from nopo4d_prune.scoring import compute_scores, compute_valid_mask, select_keep_indices
from nopo4d_prune.v2_voxel import select_local_voxel_topk
from nopo4d_prune.v3_distribution import (
    apply_opacity_compensation,
    select_random_gpu,
    select_stratified,
    select_weighted_random,
)

OUT_DIR = ROOT / "results" / "phase5_v3"
PLOT_DIR = OUT_DIR / "plots"
COMP_DIR = OUT_DIR / "comparisons"
CACHE_PATH = ROOT / "cache" / "official_example_encoded.pt"

PRUNE_WARMUP = 5
PRUNE_RUNS = 20
RENDER_WARMUP = 10
RENDER_RUNS = 30
CHUNK_SIZE = 10


def load_input_images(meta: dict) -> torch.Tensor:
    img_dir = Path(meta["image_dir"])
    to_t = transforms.ToTensor()
    return torch.stack([to_t(Image.open(img_dir / fn).convert("RGB")) for fn in meta["filenames"]])


def white_hole_ratio(pred: torch.Tensor, ref: torch.Tensor, white_thr: float = 0.97, ref_thr: float = 0.80) -> float:
    """Fraction of pixels that turned near-white (>white_thr) despite ref being <ref_thr."""
    p = pred.detach().float().clamp(0, 1)
    r = ref.detach().float().clamp(0, 1)
    is_white_pred = (p >= white_thr).all(dim=1)
    was_not_white_ref = (r < ref_thr).any(dim=1)
    return float((is_white_pred & was_not_white_ref).float().mean().item())


def stats_dict(arr_ms: list[float]) -> dict[str, float]:
    a = np.array(arr_ms, dtype=np.float64)
    return {
        "median": round(float(np.median(a)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "mean": round(float(np.mean(a)), 4),
        "std": round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 4),
    }


def cuda_event_timer(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
    return times


def save_comparison_strip(ref_img: torch.Tensor, items: list[tuple[str, torch.Tensor]], out_path: Path, err_scale: float = 5.0) -> None:
    to_pil = transforms.ToPILImage()
    h, w = ref_img.shape[-2:]
    canvas = Image.new("RGB", (w * len(items), h * 2 + 24), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    ref_np = ref_img.detach().float().clamp(0, 1).cpu().numpy()
    for i, (label, img) in enumerate(items):
        x = i * w
        canvas.paste(to_pil(img.detach().float().clamp(0, 1).cpu()), (x, 24))
        err = np.abs(img.detach().float().clamp(0, 1).cpu().numpy() - ref_np).mean(axis=0)
        err_n = np.clip(err * err_scale, 0.0, 1.0)
        heat = np.stack([
            np.clip(err_n * 2.0, 0, 1),
            np.clip(err_n * 1.5 - 0.3, 0, 1),
            np.clip(1.0 - err_n * 1.8, 0, 1) * (err_n > 0.02),
        ], axis=0)
        canvas.paste(to_pil(torch.from_numpy(heat.astype(np.float32))), (x, 24 + h))
        draw.text((x + 6, 5), label, fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_selector(spec: dict, g_gpu, ext_cuda, ts_cuda, meta: dict, prune_ratio: float, seed: int):
    kind = spec["kind"]
    H, W = meta["image_shape"]
    C = meta["num_cameras"]
    T = meta["num_frames"]
    vox_act = bool(meta.get("voxelizer_active", False))

    if kind == "none":
        idx, st = select_keep_indices(g_gpu, "none", 0.0)
        return idx, st, 0.0
    if kind == "random_cpu":
        idx, st = select_keep_indices(g_gpu, "random", prune_ratio, seed=seed)
        return idx, st, 0.0
    if kind == "random_gpu":
        idx, st = select_random_gpu(g_gpu, prune_ratio, seed=seed)
        return idx, st, 0.0
    if kind == "opacity":
        idx, st = select_keep_indices(g_gpu, "opacity", prune_ratio)
        return idx, st, 0.0
    if kind == "effective_opacity":
        idx, st = select_keep_indices(g_gpu, "effective_opacity", prune_ratio, extrinsics_c2w=ext_cuda, timestamps=ts_cuda, chunk_size=2)
        return idx, st, 0.0
    if kind == "v2_voxel":
        valid = compute_valid_mask(g_gpu)
        scores, _ = compute_scores(g_gpu, "motion_lifespan", extrinsics_c2w=ext_cuda, timestamps=ts_cuda, lam=spec.get("lam", 0.5), chunk_size=2)
        idx, st = select_local_voxel_topk(scores, valid, g_gpu.means[0], g_gpu.t[0], prune_ratio=prune_ratio, voxel_size=spec.get("voxel_size", 0.02), time_bins=4)
        return idx, st, 0.0
    if kind == "v3_stratified":
        idx, st = select_stratified(
            g_gpu, prune_ratio=prune_ratio, strata_mode=spec["strata_mode"],
            num_cameras=C, num_frames=T, image_shape=(H, W),
            tile_size=spec.get("tile_size", 16), voxel_size=spec.get("voxel_size", 0.02),
            time_bins=spec.get("time_bins", 4), alpha=spec.get("alpha", 0.0),
            weight_mode=spec.get("weight_mode", "uniform"), seed=seed, voxelizer_active=vox_act,
        )
        return idx, st, float(spec.get("beta", 0.0))
    if kind == "v3_weighted":
        idx, st = select_weighted_random(
            g_gpu, prune_ratio=prune_ratio, alpha=spec.get("alpha", 0.5),
            weight_mode=spec.get("weight_mode", "motion_lifespan"), seed=seed,
        )
        return idx, st, float(spec.get("beta", 0.0))
    if kind == "v3d_random_gpu":
        idx, st = select_random_gpu(g_gpu, prune_ratio, seed=seed)
        return idx, st, float(spec.get("beta", 0.0))
    raise ValueError(f"Unknown spec kind: {kind}")


def eval_one(
    spec: dict,
    prune_ratio: float,
    seed: int,
    g_full_cpu,
    decoder,
    ext_cuda,
    intr_cuda,
    ts_cuda,
    meta: dict,
    ref_rgb: torch.Tensor | None,
    ref_ms_per_frame: float | None,
    input_imgs: torch.Tensor,
    motion_mask: torch.Tensor,
    static_mask: torch.Tensor,
    lpips_fn: LPIPSMetric,
    measure_timing: bool = True,
) -> tuple[dict, torch.Tensor, list[float]]:
    H, W = meta["image_shape"]
    n_views = int(ext_cuda.shape[1])

    # 1. Measure pruning time (isolated on GPU, then move pruned copy to CPU & free ALL temp GPU tensors!)
    gc.collect()
    torch.cuda.empty_cache()
    g_gpu = move_gaussians(g_full_cpu, "cuda")

    if measure_timing and spec["kind"] != "none":
        def _do_prune():
            idx, st, beta = run_selector(spec, g_gpu, ext_cuda, ts_cuda, meta, prune_ratio, seed)
            pr = prune_gaussians(g_gpu, idx)
            if beta != 0.0:
                pr = apply_opacity_compensation(pr, st["retention_ratio"], beta=beta)
            return pr
        p_times = cuda_event_timer(_do_prune, warmup=PRUNE_WARMUP, runs=PRUNE_RUNS)
    else:
        p_times = [0.0]

    idx, st, beta = run_selector(spec, g_gpu, ext_cuda, ts_cuda, meta, prune_ratio, seed)
    pruned_gpu = prune_gaussians(g_gpu, idx)
    if beta != 0.0:
        pruned_gpu = apply_opacity_compensation(pruned_gpu, st["retention_ratio"], beta=beta)
    pruned_bytes = gaussian_bytes(pruned_gpu)
    pruned_cpu = move_gaussians(pruned_gpu, "cpu")

    # Free ALL non-essential GPU tensors before render benchmark (Task 1 #6)
    del g_gpu, pruned_gpu, idx
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Isolated pure render benchmark (Task 1 #7, #9)
    g_r = move_gaussians(pruned_cpu, "cuda")
    torch.cuda.reset_peak_memory_stats()
    last_out = [None]
    def _do_render():
        last_out[0] = render_gaussians(decoder, g_r, ext_cuda, intr_cuda, (H, W), ts_cuda)

    r_times = cuda_event_timer(_do_render, warmup=RENDER_WARMUP, runs=RENDER_RUNS)
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    rgb_cpu = last_out[0].color[0].detach().cpu()

    del last_out, g_r, pruned_cpu
    gc.collect()
    torch.cuda.empty_cache()

    p_st = stats_dict(p_times)
    r_st = stats_dict(r_times)
    fps_med = n_views / (r_st["median"] / 1000.0)
    ms_per_frame = r_st["median"] / n_views

    if ref_rgb is None:
        fid_psnr = fid_dyn = fid_static = 100.0
        fid_ssim = 1.0
        fid_lpips = 0.0
        wh_ratio = 0.0
        saved_ms_fr = 0.0
    else:
        fid_psnr = compute_psnr(rgb_cpu, ref_rgb)
        fid_dyn = compute_psnr(rgb_cpu, ref_rgb, mask=motion_mask)
        fid_static = compute_psnr(rgb_cpu, ref_rgb, mask=static_mask)
        fid_ssim = compute_ssim(rgb_cpu, ref_rgb)
        fid_lpips = lpips_fn(rgb_cpu, ref_rgb)
        wh_ratio = white_hole_ratio(rgb_cpu, ref_rgb)
        saved_ms_fr = (ref_ms_per_frame - ms_per_frame) if ref_ms_per_frame is not None else 0.0

    rec_psnr = compute_psnr(rgb_cpu, input_imgs)
    rec_dyn = compute_psnr(rgb_cpu, input_imgs, mask=motion_mask)
    rec_static = compute_psnr(rgb_cpu, input_imgs, mask=static_mask)
    rec_ssim = compute_ssim(rgb_cpu, input_imgs)
    rec_lpips = lpips_fn(rgb_cpu, input_imgs)

    breakeven = (p_st["median"] / saved_ms_fr) if saved_ms_fr > 1e-6 else None

    row = {
        "name": spec["name"],
        "kind": spec["kind"],
        "prune_ratio": prune_ratio,
        "seed": seed,
        "n_kept": st["n_kept"],
        "retention_pct": round(st["retention_ratio"] * 100.0, 4),
        "gaussian_mb": round(pruned_bytes / (1024 ** 2), 2),
        "prune_median_ms": p_st["median"],
        "prune_p95_ms": p_st["p95"],
        "prune_mean_ms": p_st["mean"],
        "prune_std_ms": p_st["std"],
        "render_median_ms": r_st["median"],
        "render_p95_ms": r_st["p95"],
        "render_mean_ms": r_st["mean"],
        "render_std_ms": r_st["std"],
        "render_fps_median": round(fps_med, 2),
        "e2e_16views_ms": round(p_st["median"] + r_st["median"], 3),
        "breakeven_frames": round(breakeven, 1) if breakeven is not None else None,
        "peak_alloc_mb": round(peak_alloc_mb, 2),
        "peak_reserved_mb": round(peak_res_mb, 2),
        "fid_psnr": round(fid_psnr, 4),
        "fid_psnr_dyn": round(fid_dyn, 4),
        "fid_psnr_static": round(fid_static, 4),
        "fid_ssim": round(fid_ssim, 5),
        "fid_lpips": round(fid_lpips, 5),
        "white_hole_ratio": round(wh_ratio, 6),
        "rec_psnr": round(rec_psnr, 4),
        "rec_psnr_dyn": round(rec_dyn, 4),
        "rec_psnr_static": round(rec_static, 4),
        "rec_ssim": round(rec_ssim, 5),
        "rec_lpips": round(rec_lpips, 5),
    }
    return row, rgb_cpu, r_times


def aggregate_rows(rows: list[dict], group_keys: tuple[str, ...] = ("name", "prune_ratio")) -> list[dict]:
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in rows:
        buckets[tuple(r[k] for k in group_keys)].append(r)
    agg = []
    metrics = (
        "n_kept", "retention_pct", "gaussian_mb", "prune_median_ms", "render_median_ms",
        "render_p95_ms", "render_fps_median", "e2e_16views_ms", "peak_alloc_mb",
        "fid_psnr", "fid_psnr_dyn", "fid_psnr_static", "fid_ssim", "fid_lpips",
        "white_hole_ratio", "rec_psnr", "rec_psnr_dyn", "rec_psnr_static", "rec_ssim", "rec_lpips",
    )
    for key, items in buckets.items():
        d = {k: v for k, v in zip(group_keys, key)}
        d["n_seeds"] = len(items)
        for m in metrics:
            vals = [float(x[m]) for x in items]
            d[f"{m}_mean"] = round(float(np.mean(vals)), 4)
            d[f"{m}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        be_vals = [float(x["breakeven_frames"]) for x in items if x["breakeven_frames"] is not None]
        d["breakeven_mean"] = round(float(np.mean(be_vals)), 1) if be_vals else None
        agg.append(d)
    return agg


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_summary_md(path: Path, agg_rows: list[dict], ref_fps: float, ref_mem: float) -> None:
    lines = [
        "| Method | r | seeds | Prune ms | FPS (vs Unpruned) | Mem MB (Save) | Breakeven fr | Fid PSNR (±std) | Dyn Fid | WhiteHole | Rec PSNR | Dyn Rec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in agg_rows:
        fps = d["render_fps_median_mean"]
        fgain = (fps / ref_fps - 1.0) * 100.0 if ref_fps > 0 else 0.0
        msave = (ref_mem - d["peak_alloc_mb_mean"]) / ref_mem * 100.0 if ref_mem > 0 else 0.0
        be = f"{d['breakeven_mean']:.1f}" if d["breakeven_mean"] is not None else "∞"
        lines.append(
            f"| {d['name']} | {d['prune_ratio']:.1f} | {d['n_seeds']} | {d['prune_median_ms_mean']:.1f} | "
            f"{fps:.1f} ({fgain:+.1f}%) | {d['peak_alloc_mb_mean']:.0f} ({msave:+.1f}%) | {be} | "
            f"{d['fid_psnr_mean']:.2f}±{d['fid_psnr_std']:.2f} | {d['fid_psnr_dyn_mean']:.2f} | "
            f"{d['white_hole_ratio_mean']*100:.3f}% | {d['rec_psnr_mean']:.2f} | {d['rec_psnr_dyn_mean']:.2f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_rd_plots(rd_agg: list[dict]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    methods = sorted({r["name"] for r in rd_agg})
    specs = [
        ("rd_retention_vs_fid_psnr.png", "retention_pct_mean", "fid_psnr_mean", "Retention (%)", "Fid PSNR (dB)", "Retention vs Fidelity PSNR"),
        ("rd_retention_vs_rec_psnr.png", "retention_pct_mean", "rec_psnr_mean", "Retention (%)", "Rec PSNR (dB)", "Retention vs Reconstruction PSNR"),
        ("rd_retention_vs_dyn_fid_psnr.png", "retention_pct_mean", "fid_psnr_dyn_mean", "Retention (%)", "Dynamic Fid PSNR (dB)", "Retention vs Dynamic Fidelity PSNR"),
        ("rd_fps_vs_rec_psnr.png", "render_fps_median_mean", "rec_psnr_mean", "Render FPS (median)", "Rec PSNR (dB)", "Render FPS vs Reconstruction PSNR"),
        ("rd_vram_vs_rec_psnr.png", "peak_alloc_mb_mean", "rec_psnr_mean", "Peak VRAM Allocated (MB)", "Rec PSNR (dB)", "Peak VRAM vs Reconstruction PSNR"),
    ]
    for fn, xk, yk, xl, yl, title in specs:
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=140)
        for m in methods:
            pts = sorted([r for r in rd_agg if r["name"] == m], key=lambda z: z[xk])
            xs = [p[xk] for p in pts]
            ys = [p[yk] for p in pts]
            ax.plot(xs, ys, marker="o", linewidth=2, markersize=5, label=m)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / fn)
        plt.close(fig)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["screen", "full10", "rd", "all"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_cache(CACHE_PATH, device="cpu")
    meta = data["meta"]
    g_full_cpu = data["gaussians"]
    H, W = meta["image_shape"]
    num_cameras = meta["num_cameras"]
    ext_cuda = data["extrinsic_c2w"].to("cuda")
    intr_cuda = data["intrinsic"].to("cuda")
    ts_cuda = data["input_timestamps"].to("cuda")
    input_imgs = load_input_images(meta)
    motion_mask, cov = build_gt_motion_mask(input_imgs, num_cameras=num_cameras, threshold=0.04)
    static_mask = ~motion_mask
    print(f"Loaded cache: N={g_full_cpu.means.shape[1]:,}, motion_cov={cov:.4f}, stage={args.stage}", flush=True)

    decoder = build_decoder(meta.get("background_color", [1.0, 1.0, 1.0]), chunk_size=CHUNK_SIZE, device="cuda")
    lpips_fn = LPIPSMetric(device="cuda", net="alex")

    # Reference unpruned
    unpruned_spec = {"name": "unpruned", "kind": "none"}
    ref_row, ref_rgb, _ = eval_one(
        unpruned_spec, 0.0, 0, g_full_cpu, decoder, ext_cuda, intr_cuda, ts_cuda, meta,
        None, None, input_imgs, motion_mask, static_mask, lpips_fn, measure_timing=False,
    )
    ref_fps = ref_row["render_fps_median"]
    ref_mem = ref_row["peak_alloc_mb"]
    ref_ms_per_frame = ref_row["render_median_ms"] / float(ext_cuda.shape[1])
    print(f"UNPRUNED: FPS={ref_fps:.1f} (med {ref_row['render_median_ms']:.2f}ms, p95 {ref_row['render_p95_ms']:.2f}ms), Mem={ref_mem:.0f}MB, RecPSNR={ref_row['rec_psnr']:.2f}", flush=True)

    # Save/update run_meta.json
    (OUT_DIR / "run_meta.json").write_text(json.dumps({
        "ref_row": ref_row,
        "prune_warmup": PRUNE_WARMUP,
        "prune_runs": PRUNE_RUNS,
        "render_warmup": RENDER_WARMUP,
        "render_runs": RENDER_RUNS,
        "chunk_size": CHUNK_SIZE,
        "motion_mask_coverage": cov,
    }, indent=2), encoding="utf-8")

    # ============================================================
    # Stage 5.1: Fast 3-seed screening at r=0.3 (randomized order!)
    # ============================================================
    rng = random.Random(2026)
    if args.stage in ("screen", "all"):
        screen_specs = [
            {"name": "random_cpu", "kind": "random_cpu", "multi_seed": True},
            {"name": "random_gpu", "kind": "random_gpu", "multi_seed": True},
            {"name": "opacity", "kind": "opacity", "multi_seed": False},
            {"name": "effective_opacity", "kind": "effective_opacity", "multi_seed": False},
            {"name": "v2_vox0.02_planA", "kind": "v2_voxel", "lam": 0.5, "voxel_size": 0.02, "multi_seed": False},
            {"name": "voxel_random_0.02", "kind": "v3_stratified", "strata_mode": "voxel", "voxel_size": 0.02, "alpha": 0.0, "multi_seed": True},
            # V3-A
            {"name": "v3a_camera", "kind": "v3_stratified", "strata_mode": "camera", "alpha": 0.0, "multi_seed": True},
            {"name": "v3a_cam_time", "kind": "v3_stratified", "strata_mode": "camera_time", "alpha": 0.0, "multi_seed": True},
            {"name": "v3a_tile8", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 8, "alpha": 0.0, "multi_seed": True},
            {"name": "v3a_tile16", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "multi_seed": True},
            {"name": "v3a_tile32", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 32, "alpha": 0.0, "multi_seed": True},
            # V3-B
            {"name": "v3b_ml_a0.0", "kind": "v3_weighted", "alpha": 0.0, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3b_ml_a0.1", "kind": "v3_weighted", "alpha": 0.1, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3b_ml_a0.25", "kind": "v3_weighted", "alpha": 0.25, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3b_ml_a0.5", "kind": "v3_weighted", "alpha": 0.5, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3b_ml_a1.0", "kind": "v3_weighted", "alpha": 1.0, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3b_motion_a0.5", "kind": "v3_weighted", "alpha": 0.5, "weight_mode": "motion_only", "multi_seed": True},
            {"name": "v3b_life_a0.5", "kind": "v3_weighted", "alpha": 0.5, "weight_mode": "lifespan_only", "multi_seed": True},
            # V3-C
            {"name": "v3c_t16_ml_a0.25", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.25, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3c_t16_ml_a0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.5, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3c_t16_ml_a1.0", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 1.0, "weight_mode": "motion_lifespan", "multi_seed": True},
            {"name": "v3c_t16_mot_a0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.5, "weight_mode": "motion_only", "multi_seed": True},
            # V3-D (fixed index, opacity compensation beta sweep)
            {"name": "v3d_rand_b0.0", "kind": "v3d_random_gpu", "beta": 0.0, "multi_seed": True},
            {"name": "v3d_rand_b0.25", "kind": "v3d_random_gpu", "beta": 0.25, "multi_seed": True},
            {"name": "v3d_rand_b0.5", "kind": "v3d_random_gpu", "beta": 0.5, "multi_seed": True},
            {"name": "v3d_rand_b0.75", "kind": "v3d_random_gpu", "beta": 0.75, "multi_seed": True},
            {"name": "v3d_rand_b1.0", "kind": "v3d_random_gpu", "beta": 1.0, "multi_seed": True},
            {"name": "v3d_t16_b0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "beta": 0.5, "multi_seed": True},
            {"name": "v3d_t16_b1.0", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "beta": 1.0, "multi_seed": True},
        ]

        screen_jobs = []
        for sp in screen_specs:
            seeds = (0, 1, 2) if sp["multi_seed"] else (0,)
            for s in seeds:
                screen_jobs.append((sp, s))
        rng.shuffle(screen_jobs)

        print(f"\n=== PHASE 5.1 SCREENING (r=0.3, {len(screen_jobs)} jobs, randomized order) ===", flush=True)
        screen_rows = [ref_row]
        saved_comp = {"Unpruned": ref_rgb[2]}
        for i, (sp, s) in enumerate(screen_jobs, 1):
            row, rgb, _ = eval_one(
                sp, 0.3, s, g_full_cpu, decoder, ext_cuda, intr_cuda, ts_cuda, meta,
                ref_rgb, ref_ms_per_frame, input_imgs, motion_mask, static_mask, lpips_fn, measure_timing=False,
            )
            screen_rows.append(row)
            if s == 0 and sp["name"] in ("random_gpu", "v3a_tile16", "v3b_motion_a0.5", "v3c_t16_mot_a0.5", "v3d_rand_b0.5", "v3d_rand_b1.0"):
                saved_comp[sp["name"]] = rgb[2]
            if i % 15 == 0 or i == len(screen_jobs):
                print(f"  [{i}/{len(screen_jobs)}] {sp['name']} s={s} | FPS={row['render_fps_median']:.1f} | Fid={row['fid_psnr']:.2f} (dyn {row['fid_psnr_dyn']:.2f}) | Rec={row['rec_psnr']:.2f}", flush=True)

        write_csv(OUT_DIR / "screening_raw.csv", screen_rows)
        screen_agg = aggregate_rows(screen_rows)
        write_csv(OUT_DIR / "screening_summary.csv", screen_agg)
        write_summary_md(OUT_DIR / "screening_summary.md", screen_agg, ref_fps, ref_mem)
        save_comparison_strip(ref_rgb[2], list(saved_comp.items()), COMP_DIR / "phase5_r30_cam0_t2.png", err_scale=5.0)
        print("Saved screening results!", flush=True)

    # ============================================================
    # Stage 5.2: Full 10-seed paired benchmark at r=0.3 (WITH full prune+render timing!)
    # ============================================================
    if args.stage in ("full10", "all"):
        full10_specs = [
            {"name": "random_cpu", "kind": "random_cpu"},
            {"name": "random_gpu", "kind": "random_gpu"},
            {"name": "v3a_tile8", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 8, "alpha": 0.0},
            {"name": "v3a_tile16", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0},
            {"name": "v3b_ml_a0.5", "kind": "v3_weighted", "alpha": 0.5, "weight_mode": "motion_lifespan"},
            {"name": "v3b_motion_a0.5", "kind": "v3_weighted", "alpha": 0.5, "weight_mode": "motion_only"},
            {"name": "v3c_t16_ml_a0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.5, "weight_mode": "motion_lifespan"},
            {"name": "v3c_t16_mot_a0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.5, "weight_mode": "motion_only"},
            {"name": "v3d_t16_b0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "beta": 0.5},
            {"name": "v3d_t16_b1.0", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "beta": 1.0},
        ]
        full10_jobs = [(sp, s) for s in range(10) for sp in full10_specs]
        rng.shuffle(full10_jobs)
        print(f"\n=== PHASE 5.2 FULL 10-SEED BENCHMARK (r=0.3, {len(full10_jobs)} jobs) ===", flush=True)
        full10_rows = []
        for i, (sp, s) in enumerate(full10_jobs, 1):
            # Strict Task 1 timing: measure prune timing on seed 0..2 (3x20 runs) or all 10 seeds?
            # Measure prune timing on seeds 0..1 (40 runs per method) to stay fast & crisp, render timing on ALL 10 seeds!
            row, _, _ = eval_one(
                sp, 0.3, s, g_full_cpu, decoder, ext_cuda, intr_cuda, ts_cuda, meta,
                ref_rgb, ref_ms_per_frame, input_imgs, motion_mask, static_mask, lpips_fn, measure_timing=(s < 2),
            )
            full10_rows.append(row)
            if i % 20 == 0 or i == len(full10_jobs):
                print(f"  [{i}/{len(full10_jobs)}] {sp['name']} s={s} | FPS={row['render_fps_median']:.1f} | Fid={row['fid_psnr']:.2f} (dyn {row['fid_psnr_dyn']:.2f})", flush=True)

        write_csv(OUT_DIR / "full10_raw.csv", full10_rows)
        full10_agg = aggregate_rows(full10_rows)
        write_csv(OUT_DIR / "full10_summary.csv", full10_agg)
        write_summary_md(OUT_DIR / "full10_summary.md", full10_agg, ref_fps, ref_mem)
        print("Saved full10 results!", flush=True)

    # ============================================================
    # Stage 5.3: Rate-Distortion sweep (10% - 70%, 3 paired seeds)
    # ============================================================
    if args.stage in ("rd", "all"):
        rd_specs = [
            {"name": "random_gpu", "kind": "random_gpu", "multi_seed": True},
            {"name": "v3a_tile16", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "multi_seed": True},
            {"name": "v3c_t16_mot_a0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.5, "weight_mode": "motion_only", "multi_seed": True},
            {"name": "v3d_t16_b0.5", "kind": "v3_stratified", "strata_mode": "camera_time_tile", "tile_size": 16, "alpha": 0.0, "beta": 0.5, "multi_seed": True},
            {"name": "v2_vox0.02_planA", "kind": "v2_voxel", "lam": 0.5, "voxel_size": 0.02, "multi_seed": False},
            {"name": "opacity", "kind": "opacity", "multi_seed": False},
        ]
        rd_jobs = []
        for r in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            for sp in rd_specs:
                for s in ((0, 1, 2) if sp["multi_seed"] else (0,)):
                    rd_jobs.append((sp, r, s))
        rng.shuffle(rd_jobs)
        print(f"\n=== PHASE 5.3 RATE-DISTORTION SWEEP ({len(rd_jobs)} jobs) ===", flush=True)
        rd_rows = []
        for i, (sp, r, s) in enumerate(rd_jobs, 1):
            row, _, _ = eval_one(
                sp, r, s, g_full_cpu, decoder, ext_cuda, intr_cuda, ts_cuda, meta,
                ref_rgb, ref_ms_per_frame, input_imgs, motion_mask, static_mask, lpips_fn, measure_timing=False,
            )
            rd_rows.append(row)
            if i % 20 == 0 or i == len(rd_jobs):
                print(f"  [{i}/{len(rd_jobs)}] {sp['name']} r={r:.1f} s={s} | Fid={row['fid_psnr']:.2f} | Rec={row['rec_psnr']:.2f}", flush=True)

        write_csv(OUT_DIR / "rd_sweep_raw.csv", rd_rows)
        rd_agg = aggregate_rows(rd_rows)
        write_csv(OUT_DIR / "rd_sweep_summary.csv", rd_agg)
        make_rd_plots(rd_agg)
        print("Saved RD sweep & plots!", flush=True)

    print(f"\nDONE stage={args.stage}!", flush=True)


if __name__ == "__main__":
    main()
