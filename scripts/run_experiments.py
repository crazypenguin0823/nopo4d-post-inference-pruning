"""Stage 2, 3, and 4 automated benchmark & evaluation suite.

Uses the SINGLE cached official NoPo4D encoder output (`cache/official_example_encoded.pt`)
for ALL methods and pruning ratios so comparisons are 100% fair.

Outputs:
- results/stage4_eval/raw_runs.csv
- results/stage4_eval/summary.csv
- results/stage4_eval/summary.md
- results/stage4_eval/all_results.json
- results/stage4_eval/comparisons/*.png  (side-by-side + error heatmap)
- results/stage4_eval/distribution_stats.json (motion/cov_t/opacity distributions)
"""

from __future__ import annotations

import csv
import gc
import json
import sys
import time
from pathlib import Path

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
from nopo4d_prune.scoring import (
    compute_effective_opacity,
    compute_motion_magnitude,
    compute_valid_mask,
    cov_t_to_dt,
    select_keep_indices,
)

OUT_DIR = ROOT / "results" / "stage4_eval"
COMP_DIR = OUT_DIR / "comparisons"
CACHE_PATH = ROOT / "cache" / "official_example_encoded.pt"

WARMUP_RUNS = 5
TIMED_RUNS = 20
CHUNK_SIZE = 10


def load_input_images(meta: dict) -> torch.Tensor:
    img_dir = Path(meta["image_dir"])
    to_t = transforms.ToTensor()
    imgs = [to_t(Image.open(img_dir / fn).convert("RGB")) for fn in meta["filenames"]]
    return torch.stack(imgs)  # [V, 3, H, W] in [0, 1]


def save_comparison_strip(
    ref_img: torch.Tensor,
    imgs_by_label: list[tuple[str, torch.Tensor]],
    out_path: Path,
    err_scale: float = 5.0,
) -> None:
    """Save a 2-row comparison: top = RGB, bottom = |pred - ref| * err_scale heatmap."""
    to_pil = transforms.ToPILImage()
    h, w = ref_img.shape[-2:]
    cols = len(imgs_by_label)
    canvas = Image.new("RGB", (w * cols, h * 2 + 24), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    ref_np = ref_img.detach().float().clamp(0, 1).cpu().numpy()
    for i, (label, img) in enumerate(imgs_by_label):
        x = i * w
        pil_rgb = to_pil(img.detach().float().clamp(0, 1).cpu())
        canvas.paste(pil_rgb, (x, 24))

        err = np.abs(img.detach().float().clamp(0, 1).cpu().numpy() - ref_np).mean(axis=0)
        err_n = np.clip(err * err_scale, 0.0, 1.0)
        # simple inferno-like colormap (R, G, B)
        heat = np.stack([
            np.clip(err_n * 2.0, 0, 1),
            np.clip(err_n * 1.5 - 0.3, 0, 1),
            np.clip(1.0 - err_n * 1.8, 0, 1) * (err_n > 0.02),
        ], axis=0)
        pil_err = to_pil(torch.from_numpy(heat.astype(np.float32)))
        canvas.paste(pil_err, (x, 24 + h))
        draw.text((x + 6, 5), label, fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def benchmark_render_isolated(
    pruned_cpu,
    decoder,
    ext_cuda: torch.Tensor,
    intr_cuda: torch.Tensor,
    image_shape: tuple[int, int],
    ts_cuda: torch.Tensor,
    warmup: int = WARMUP_RUNS,
    runs: int = TIMED_RUNS,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Measure pure render latency & isolated peak GPU memory without unpruned copy on GPU."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    g_cuda = move_gaussians(pruned_cpu, "cuda")
    # Warmup
    for _ in range(warmup):
        out = render_gaussians(decoder, g_cuda, ext_cuda, intr_cuda, image_shape, ts_cuda)
    torch.cuda.synchronize()

    # Reset peak right before timed runs? Actually measure full isolated render peak including g_cuda resident
    # Keep track of both alloc/reserved across timed runs
    torch.cuda.reset_peak_memory_stats()
    times_ms = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = render_gaussians(decoder, g_cuda, ext_cuda, intr_cuda, image_shape, ts_cuda)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
    rgb_cpu = out.color[0].detach().cpu()

    del out, g_cuda
    gc.collect()
    torch.cuda.empty_cache()

    arr = np.array(times_ms, dtype=np.float64)
    n_views = int(ext_cuda.shape[1])
    med_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    return rgb_cpu, {
        "render_median_ms": med_ms,
        "render_p95_ms": p95_ms,
        "render_ms_per_frame_median": med_ms / n_views,
        "render_fps_median": n_views / (med_ms / 1000.0),
        "peak_alloc_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "times_ms": times_ms,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cached encoder output...")
    data = load_cache(CACHE_PATH, device="cpu")
    meta = data["meta"]
    g_full_cpu = data["gaussians"]
    H, W = meta["image_shape"]
    num_cameras = meta["num_cameras"]
    num_frames = meta["num_frames"]
    n_total = int(g_full_cpu.means.shape[1])

    ext_cuda = data["extrinsic_c2w"].to("cuda")
    intr_cuda = data["intrinsic"].to("cuda")
    ts_cuda = data["input_timestamps"].to("cuda")
    input_imgs = load_input_images(meta)  # [V, 3, H, W]

    # Independent evaluation-only dynamic motion mask from GT fixed-camera frame differences
    motion_mask, motion_coverage = build_gt_motion_mask(input_imgs, num_cameras=num_cameras, threshold=0.04)
    print(f"Loaded N={n_total:,} Gaussians, V={ext_cuda.shape[1]}, HxW={H}x{W}, motion_mask_coverage={motion_coverage:.4f}")

    # Compute & record distribution statistics (on GPU briefly, then free)
    g_tmp = move_gaussians(g_full_cpu, "cuda")
    valid_mask = compute_valid_mask(g_tmp)
    m_raw = compute_motion_magnitude(g_tmp)
    dt_raw = cov_t_to_dt(g_tmp.cov_t[0])
    torch.cuda.synchronize()
    t_eff0 = time.perf_counter()
    eff_op_cuda = compute_effective_opacity(g_tmp, ext_cuda, ts_cuda, chunk_size=2, agg="max")
    torch.cuda.synchronize()
    eff_op_ms = (time.perf_counter() - t_eff0) * 1000.0
    eff_op_cpu = eff_op_cuda.cpu()

    def quantiles(x: torch.Tensor) -> dict[str, float]:
        sub = x[valid_mask].float()
        if sub.numel() > 2_000_000:
            sub = sub[:: max(1, sub.numel() // 1_000_000)]
        return {str(q): round(float(torch.quantile(sub, q).item()), 6) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)}

    dist_stats = {
        "n_total": n_total,
        "n_valid": int(valid_mask.sum().item()),
        "eff_opacity_compute_ms": round(eff_op_ms, 2),
        "motion_mask_coverage": round(motion_coverage, 6),
        "opacity_quantiles": quantiles(g_tmp.opacities[0]),
        "effective_opacity_quantiles": quantiles(eff_op_cuda),
        "motion_mag_quantiles": quantiles(m_raw),
        "cov_t_quantiles": quantiles(g_tmp.cov_t[0]),
        "dt_quantiles": quantiles(dt_raw),
    }
    (OUT_DIR / "distribution_stats.json").write_text(json.dumps(dist_stats, indent=2), encoding="utf-8")
    del g_tmp, valid_mask, m_raw, dt_raw, eff_op_cuda
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Distribution stats saved. effective_opacity compute time: {eff_op_ms:.1f} ms")

    decoder = build_decoder(meta.get("background_color", [1.0, 1.0, 1.0]), chunk_size=CHUNK_SIZE, device="cuda")
    lpips_fn = LPIPSMetric(device="cuda", net="alex")

    # Define experiment matrix
    configs: list[dict] = [
        {"name": "none", "method": "none", "ratio": 0.0, "lam": 0.0, "seed": 0},
        {"name": "threshold_001", "method": "threshold_001", "ratio": 0.0, "lam": 0.0, "seed": 0},
    ]
    for r in (0.1, 0.3, 0.5):
        for s in (0, 1, 2):
            configs.append({"name": f"random_s{s}", "method": "random", "ratio": r, "lam": 0.0, "seed": s})
        configs.append({"name": "opacity", "method": "opacity", "ratio": r, "lam": 0.0, "seed": 0})
        configs.append({"name": "effective_opacity", "method": "effective_opacity", "ratio": r, "lam": 0.0, "seed": 0})
        for lam in (0.0, 0.25, 0.5, 1.0):
            configs.append({"name": f"motion_lifespan_lam{lam}", "method": "motion_lifespan", "ratio": r, "lam": lam, "seed": 0})
        configs.append({"name": "motion_only_lam0.5", "method": "motion_only", "ratio": r, "lam": 0.5, "seed": 0})
        configs.append({"name": "lifespan_only_lam0.5", "method": "lifespan_only", "ratio": r, "lam": 0.5, "seed": 0})

    # First run unpruned reference
    all_rows: list[dict] = []
    raw_csv_rows: list[dict] = []
    saved_frames_r30: dict[str, torch.Tensor] = {}

    ref_rgb: torch.Tensor | None = None
    ref_ms_per_frame: float = 0.0
    ref_peak_alloc: float = 0.0

    for cfg in configs:
        name = cfg["name"]
        method = cfg["method"]
        ratio = cfg["ratio"]
        lam = cfg["lam"]
        seed = cfg["seed"]
        label = f"{name} (r={ratio:.1f})" if method not in ("none", "threshold_001") else name
        print(f"--> Running {label} ...", flush=True)

        # Measure one-time pruning cost on GPU (including effective_opacity compute when needed!)
        gc.collect()
        torch.cuda.empty_cache()
        g_score_gpu = move_gaussians(g_full_cpu, "cuda")
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        if method in ("effective_opacity", "motion_lifespan", "motion_only", "lifespan_only"):
            # Include full fresh score computation in one-time prune cost for fair amortization!
            idx, pstats = select_keep_indices(
                g_score_gpu, method=method, prune_ratio=ratio, seed=seed,
                extrinsics_c2w=ext_cuda, timestamps=ts_cuda, lam=lam,
                p_low=0.05, p_high=0.95, chunk_size=2,
            )
        else:
            idx, pstats = select_keep_indices(
                g_score_gpu, method=method, prune_ratio=ratio, seed=seed,
            )
        pruned_gpu = prune_gaussians(g_score_gpu, idx)
        torch.cuda.synchronize()
        prune_ms = (time.perf_counter() - tp0) * 1000.0
        pruned_bytes = gaussian_bytes(pruned_gpu)
        pruned_cpu = move_gaussians(pruned_gpu, "cpu")
        del g_score_gpu, pruned_gpu, idx
        gc.collect()
        torch.cuda.empty_cache()

        # Isolated render benchmark
        rgb_cpu, bench = benchmark_render_isolated(
            pruned_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda,
            warmup=WARMUP_RUNS, runs=TIMED_RUNS,
        )
        del pruned_cpu

        if method == "none":
            ref_rgb = rgb_cpu
            ref_ms_per_frame = bench["render_ms_per_frame_median"]
            ref_peak_alloc = bench["peak_alloc_mb"]

        # Fidelity metrics vs unpruned render
        assert ref_rgb is not None
        fid_psnr = compute_psnr(rgb_cpu, ref_rgb)
        fid_psnr_dyn = compute_psnr(rgb_cpu, ref_rgb, mask=motion_mask)
        fid_ssim = compute_ssim(rgb_cpu, ref_rgb)
        fid_lpips = lpips_fn(rgb_cpu, ref_rgb)

        # Input-camera replay reconstruction metrics vs input PNGs
        rec_psnr = compute_psnr(rgb_cpu, input_imgs)
        rec_psnr_dyn = compute_psnr(rgb_cpu, input_imgs, mask=motion_mask)
        rec_ssim = compute_ssim(rgb_cpu, input_imgs)
        rec_lpips = lpips_fn(rgb_cpu, input_imgs)

        # Speedup / memory / amortization
        fps_gain_pct = ((bench["render_fps_median"] / (1000.0 / ref_ms_per_frame)) - 1.0) * 100.0 if method != "none" else 0.0
        mem_save_pct = ((ref_peak_alloc - bench["peak_alloc_mb"]) / ref_peak_alloc) * 100.0 if method != "none" else 0.0
        saved_ms_per_frame = ref_ms_per_frame - bench["render_ms_per_frame_median"]
        breakeven_frames = (prune_ms / saved_ms_per_frame) if saved_ms_per_frame > 1e-6 else float("inf")

        row = {
            "name": name,
            "method": method,
            "prune_ratio_target": ratio,
            "lam": lam,
            "seed": seed,
            "n_total": pstats["n_total"],
            "n_kept": pstats["n_kept"],
            "retention_ratio": round(pstats["retention_ratio"], 6),
            "gaussian_mb": round(pruned_bytes / (1024 ** 2), 2),
            "prune_ms": round(prune_ms, 2),
            "render_median_ms": round(bench["render_median_ms"], 3),
            "render_p95_ms": round(bench["render_p95_ms"], 3),
            "render_fps_median": round(bench["render_fps_median"], 2),
            "fps_gain_pct": round(fps_gain_pct, 2),
            "peak_alloc_mb": round(bench["peak_alloc_mb"], 2),
            "peak_reserved_mb": round(bench["peak_reserved_mb"], 2),
            "mem_save_pct": round(mem_save_pct, 2),
            "breakeven_frames": (round(breakeven_frames, 1) if np.isfinite(breakeven_frames) else None),
            "fid_psnr": round(fid_psnr, 4),
            "fid_psnr_dyn": round(fid_psnr_dyn, 4),
            "fid_ssim": round(fid_ssim, 5),
            "fid_lpips": round(fid_lpips, 5),
            "rec_psnr": round(rec_psnr, 4),
            "rec_psnr_dyn": round(rec_psnr_dyn, 4),
            "rec_ssim": round(rec_ssim, 5),
            "rec_lpips": round(rec_lpips, 5),
            "gt_novel_view": "unverified",
        }
        all_rows.append(row)

        for run_i, t_ms in enumerate(bench["times_ms"]):
            raw_csv_rows.append({
                "name": name,
                "method": method,
                "prune_ratio_target": ratio,
                "lam": lam,
                "seed": seed,
                "run_idx": run_i,
                "render_ms_16views": round(t_ms, 4),
                "render_fps": round(ext_cuda.shape[1] / (t_ms / 1000.0), 3),
                "peak_alloc_mb": round(bench["peak_alloc_mb"], 2),
                "peak_reserved_mb": round(bench["peak_reserved_mb"], 2),
            })

        # Keep representative r=0.3 frames for comparison strip (cam0 t=2, index 2)
        if method == "none":
            saved_frames_r30["Unpruned"] = rgb_cpu[2]
        elif ratio == 0.3 and name in ("random_s0", "opacity", "effective_opacity", "motion_lifespan_lam0.5", "motion_lifespan_lam1.0"):
            short_map = {
                "random_s0": "Random 30%",
                "opacity": "Opacity 30%",
                "effective_opacity": "EffOp 30%",
                "motion_lifespan_lam0.5": "PlanA λ=0.5",
                "motion_lifespan_lam1.0": "PlanA λ=1.0",
            }
            saved_frames_r30[short_map[name]] = rgb_cpu[2]

        print(
            f"   kept={row['n_kept']:,} ({row['retention_ratio']*100:.2f}%) | "
            f"FPS={row['render_fps_median']:.1f} ({row['fps_gain_pct']:+.1f}%) | "
            f"Mem={row['peak_alloc_mb']:.0f}MB ({row['mem_save_pct']:+.1f}%) | "
            f"FidPSNR={row['fid_psnr']:.2f} (dyn {row['fid_psnr_dyn']:.2f}) | "
            f"RecPSNR={row['rec_psnr']:.2f} (dyn {row['rec_psnr_dyn']:.2f})"
        )

    # Save raw CSV
    raw_csv_path = OUT_DIR / "raw_runs.csv"
    with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_csv_rows)

    # Save summary CSV
    sum_csv_path = OUT_DIR / "summary.csv"
    with sum_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Save full JSON
    (OUT_DIR / "all_results.json").write_text(json.dumps({
        "meta": meta,
        "dist_stats": dist_stats,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "results": all_rows,
    }, indent=2), encoding="utf-8")

    # Save comparison strip image
    strip_items = list(saved_frames_r30.items())
    save_comparison_strip(saved_frames_r30["Unpruned"], strip_items, COMP_DIR / "compare_r30_cam0_t2.png", err_scale=5.0)

    # Save markdown table
    md_lines = [
        "| Method | r | Kept (%) | MB | Prune ms | FPS (Gain) | Peak Alloc MB (Save) | Breakeven fr | Fid PSNR (Dyn) | Fid SSIM | Fid LPIPS | Rec PSNR (Dyn) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        be = f"{r['breakeven_frames']:.0f}" if r["breakeven_frames"] is not None else "∞"
        md_lines.append(
            f"| {r['name']} | {r['prune_ratio_target']:.1f} | {r['retention_ratio']*100:.2f}% | "
            f"{r['gaussian_mb']:.1f} | {r['prune_ms']:.1f} | {r['render_fps_median']:.1f} ({r['fps_gain_pct']:+.1f}%) | "
            f"{r['peak_alloc_mb']:.0f} ({r['mem_save_pct']:+.1f}%) | {be} | "
            f"{r['fid_psnr']:.2f} ({r['fid_psnr_dyn']:.2f}) | {r['fid_ssim']:.4f} | {r['fid_lpips']:.4f} | "
            f"{r['rec_psnr']:.2f} ({r['rec_psnr_dyn']:.2f}) |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nDONE! Saved results to {OUT_DIR}")


if __name__ == "__main__":
    main()
