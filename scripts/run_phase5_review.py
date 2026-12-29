"""Phase 5.4 Review & Verification Suite.

Saves ALL outputs exclusively to results/phase5_review/ without modifying prior results.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import stats as sp_stats
from torchvision import transforms

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nopo4d_prune.io import gaussian_bytes, load_cache, move_gaussians
from nopo4d_prune.metrics import LPIPSMetric, build_gt_motion_mask, compute_psnr, compute_ssim
from nopo4d_prune.pruner import prune_gaussians
from nopo4d_prune.renderer import build_decoder, render_gaussians
from nopo4d_prune.scoring import (
    compute_valid_mask,
    select_keep_indices,
)
from nopo4d_prune.v3_distribution import (
    apply_opacity_compensation,
    compute_group_ids,
    compute_v3_weights,
    gumbel_keys,
    select_random_gpu,
    select_stratified,
)

OUT_DIR = ROOT / "results" / "phase5_review"
CACHE_PATH = ROOT / "cache" / "official_example_encoded.pt"
OLD_FULL10_RAW = ROOT / "results" / "phase5_v3" / "full10_raw.csv"

PRUNE_WARMUP = 5
PRUNE_RUNS = 20
RENDER_WARMUP = 10
RENDER_RUNS = 30
CHUNK_SIZE = 10
SEEDS = list(range(10))
PRUNE_RATIO = 0.3

# Unrounded research targets for r=0.3
TARGETS = {
    "fid_psnr": 37.0,
    "fid_psnr_dyn": 31.50,
    "rec_psnr": 27.65,
    "rec_psnr_dyn": 21.86,
    "render_fps_median": 205.0,
    "vram_reduction_pct": 27.0,
}


def sha256_idx(idx: torch.Tensor) -> str:
    return hashlib.sha256(idx.detach().cpu().to(torch.int64).numpy().tobytes()).hexdigest()[:16]


def cuda_event_timer(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(runs):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        out.append(float(e0.elapsed_time(e1)))
    return out


def stat4(vals: list[float]) -> dict[str, float]:
    a = np.array(vals, dtype=np.float64)
    return {
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
    }


def white_hole_ratio(pred: torch.Tensor, ref: torch.Tensor, w_thr: float = 0.97, r_thr: float = 0.80) -> float:
    p = pred.detach().float().clamp(0, 1)
    r = ref.detach().float().clamp(0, 1)
    return float(((p >= w_thr).all(dim=1) & (r < r_thr).any(dim=1)).float().mean().item())


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def generate_corrected_old_full10() -> None:
    """Fix NA/zero bug from old results/phase5_v3/full10_raw.csv without altering old file."""
    rows = list(csv.DictReader(OLD_FULL10_RAW.open(encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["name"]].append(r)

    out_rows = []
    md = [
        "# Old `full10_raw.csv` Corrected Timing Summary (NA-safe)",
        "",
        "> 註：舊 `full10` 僅在 `s ∈ {0, 1}` 實際量測剪枝時間（`n_timed_seeds = 2`），其餘 8 個 seed 未測卻誤補 `0.0`，導致原 `full10_summary.md` 平均被縮小為 `1/5`。以下為只計 `timing_measured == True` 的更正表：",
        "",
        "| Method | n_total_seeds | n_timed_seeds | Prune med ms (timed mean) | Breakeven fr (timed mean) | Untimed marked NA |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in sorted(by.keys()):
        items = by[name]
        p_vals = [float(x["prune_median_ms"]) for x in items if float(x["prune_median_ms"]) > 0.0]
        be_vals = [float(x["breakeven_frames"]) for x in items if float(x["prune_median_ms"]) > 0.0 and x["breakeven_frames"] not in ("", "None")]
        p_mean = float(np.mean(p_vals)) if p_vals else None
        be_mean = float(np.mean(be_vals)) if be_vals else None
        n_untimed = len(items) - len(p_vals)
        out_rows.append({
            "name": name,
            "n_total_seeds": len(items),
            "n_timed_seeds": len(p_vals),
            "n_untimed_na": n_untimed,
            "prune_median_ms_timed_mean": round(p_mean, 4) if p_mean is not None else "NA",
            "breakeven_frames_timed_mean": round(be_mean, 2) if be_mean is not None else "NA",
        })
        md.append(
            f"| {name} | {len(items)} | {len(p_vals)} | "
            f"{f'{p_mean:.2f}' if p_mean is not None else 'NA'} | "
            f"{f'{be_mean:.2f}' if be_mean is not None else 'NA'} | {n_untimed} |"
        )
    write_csv(OUT_DIR / "corrected_old_full10_timing.csv", out_rows)
    (OUT_DIR / "corrected_old_full10_timing.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def bench_unpruned_block(g_full_cpu, decoder, ext, intr, shape, ts):
    gc.collect()
    torch.cuda.empty_cache()
    g_r = move_gaussians(g_full_cpu, "cuda")
    torch.cuda.reset_peak_memory_stats()
    last = [None]
    def _r():
        last[0] = render_gaussians(decoder, g_r, ext, intr, shape, ts)
    t_ms = cuda_event_timer(_r, RENDER_WARMUP, RENDER_RUNS)
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
    rgb = last[0].color[0].detach().cpu()
    del last, g_r
    gc.collect()
    torch.cuda.empty_cache()
    st = stat4(t_ms)
    fps = ext.shape[1] / (st["median"] / 1000.0)
    return rgb, {
        "median_ms": st["median"], "p95_ms": st["p95"], "mean_ms": st["mean"], "std_ms": st["std"],
        "fps_median": fps, "ms_per_frame": st["median"] / ext.shape[1],
        "peak_alloc_mb": peak_alloc, "peak_res_mb": peak_res,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_corrected_old_full10()
    print("Generated corrected_old_full10_timing.csv/.md", flush=True)

    data = load_cache(CACHE_PATH, device="cpu")
    meta = data["meta"]
    g_full_cpu = data["gaussians"]
    H, W = meta["image_shape"]
    C = meta["num_cameras"]
    T = meta["num_frames"]
    n_total = int(g_full_cpu.means.shape[1])
    ext_cuda = data["extrinsic_c2w"].to("cuda")
    intr_cuda = data["intrinsic"].to("cuda")
    ts_cuda = data["input_timestamps"].to("cuda")
    n_views = int(ext_cuda.shape[1])

    img_dir = Path(meta["image_dir"])
    to_t = transforms.ToTensor()
    input_imgs = torch.stack([to_t(Image.open(img_dir / fn).convert("RGB")) for fn in meta["filenames"]])
    motion_mask, mot_cov = build_gt_motion_mask(input_imgs, num_cameras=C, threshold=0.04)
    static_mask = ~motion_mask

    decoder = build_decoder(meta.get("background_color", [1.0, 1.0, 1.0]), chunk_size=CHUNK_SIZE, device="cuda")
    lpips_fn = LPIPSMetric(device="cuda", net="alex")

    # 1. Direct threshold_001 recount & retest (fixed bug!)
    g_tmp = move_gaussians(g_full_cpu, "cuda")
    valid_mask = compute_valid_mask(g_tmp)
    n_valid = int(valid_mask.sum().item())
    t_idx, t_st = select_keep_indices(g_tmp, "threshold_001", prune_ratio=0.0)
    t_pruned = move_gaussians(prune_gaussians(g_tmp, t_idx), "cpu")
    direct_count = int((valid_mask & (g_tmp.opacities[0].float() >= 0.01)).sum().item())
    # Verify voxel_random_0.02 grouping
    vox_grp = compute_group_ids(n_total, "voxel", C, T, (H, W), means=g_tmp.means[0], t=g_tmp.t[0], voxel_size=0.02, time_bins=4, device="cuda")
    _, vox_cnts = torch.unique(vox_grp, return_counts=True)
    vox_info = {
        "voxel_size": 0.02,
        "time_bins": 4,
        "n_voxels": int(vox_cnts.numel()),
        "group_size_min": int(vox_cnts.min().item()),
        "group_size_p50": float(torch.quantile(vox_cnts.float(), 0.5).item()),
        "group_size_p95": float(torch.quantile(vox_cnts.float(), 0.95).item()),
        "group_size_max": int(vox_cnts.max().item()),
    }
    (OUT_DIR / "voxel_grouping_verification.json").write_text(json.dumps(vox_info, indent=2), encoding="utf-8")
    del g_tmp, t_idx, vox_grp, vox_cnts
    gc.collect()
    torch.cuda.empty_cache()

    ref_rgb_init, ref_b_init = bench_unpruned_block(g_full_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
    t_rgb, t_b = bench_unpruned_block(t_pruned, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
    del t_pruned
    thr_report = {
        "n_total": n_total,
        "n_valid": n_valid,
        "direct_count_ge_001": direct_count,
        "selector_n_kept": t_st["n_kept"],
        "retention_ratio": t_st["retention_ratio"],
        "exact_match": direct_count == t_st["n_kept"],
        "fid_psnr": compute_psnr(t_rgb, ref_rgb_init),
        "fid_psnr_dyn": compute_psnr(t_rgb, ref_rgb_init, mask=motion_mask),
        "rec_psnr": compute_psnr(t_rgb, input_imgs),
        "render_fps_median": t_b["fps_median"],
        "peak_alloc_mb": t_b["peak_alloc_mb"],
    }
    (OUT_DIR / "threshold_001_retest.json").write_text(json.dumps(thr_report, indent=2), encoding="utf-8")
    print("threshold_001 retest:", thr_report["selector_n_kept"], "/", thr_report["n_total"], f"({thr_report['retention_ratio']*100:.4f}%)", flush=True)

    # ============================================================
    # 2. Phase 5.4 Seed-Bracketed 10-Seed Paired Matrix (r=0.3)
    # ============================================================
    betas = (0.0, 0.25, 0.5, 1.0)
    samplers = ("random_gpu", "v3a_tile16", "voxel_random_0.02")
    v3b_configs = (
        ("v3b_s_a0.0", 0.0, "uniform"),
        ("v3b_s_motion_a0.5", 0.5, "motion_only"),
        ("v3b_s_life_a0.5", 0.5, "lifespan_only"),
        ("v3b_s_ml_a0.5", 0.5, "motion_lifespan"),
        ("v3b_s_ml_a1.0", 1.0, "motion_lifespan"),
    )

    rng = random.Random(542026)
    raw_rows: list[dict] = []
    block_baselines: list[dict] = []
    index_digests: list[dict] = []

    for seed in SEEDS:
        print(f"\n--- Seed block {seed}/9 ---", flush=True)
        ref_rgb_s, b_start = bench_unpruned_block(g_full_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)

        # Build shared keep-indices for Part A (guaranteed identical across betas!)
        g_cpu_idx_check = move_gaussians(g_full_cpu, "cuda")
        shared_indices: dict[str, tuple[torch.Tensor, dict, str]] = {}
        # random_gpu
        idx_r, st_r = select_random_gpu(g_cpu_idx_check, PRUNE_RATIO, seed=seed)
        shared_indices["random_gpu"] = (idx_r.cpu(), st_r, sha256_idx(idx_r))
        # v3a_tile16
        idx_t, st_t = select_stratified(
            g_cpu_idx_check, PRUNE_RATIO, "camera_time_tile", C, T, (H, W),
            tile_size=16, alpha=0.0, weight_mode="uniform", seed=seed, voxelizer_active=False,
        )
        shared_indices["v3a_tile16"] = (idx_t.cpu(), st_t, sha256_idx(idx_t))
        # voxel_random_0.02
        idx_v, st_v = select_stratified(
            g_cpu_idx_check, PRUNE_RATIO, "voxel", C, T, (H, W),
            voxel_size=0.02, time_bins=4, alpha=0.0, weight_mode="uniform", seed=seed, voxelizer_active=False,
        )
        shared_indices["voxel_random_0.02"] = (idx_v.cpu(), st_v, sha256_idx(idx_v))

        # Precompute shared Gumbel noise u for Part B (EXACT same random noise across alpha/modes!)
        vm_tmp = compute_valid_mask(g_cpu_idx_check)
        v_idx_tmp = torch.nonzero(vm_tmp, as_tuple=False).squeeze(-1)
        gen_g = torch.Generator(device="cuda").manual_seed(10000 + seed)
        u_shared = torch.rand(v_idx_tmp.numel(), generator=gen_g, device="cuda", dtype=torch.float32).clamp(1e-12, 1.0 - 1e-7)
        gumbel_noise = -torch.log(-torch.log(u_shared))
        k_target = int(round(int(v_idx_tmp.numel()) * (1.0 - PRUNE_RATIO)))
        del idx_r, idx_t, idx_v, g_cpu_idx_check, vm_tmp, v_idx_tmp
        gc.collect()
        torch.cuda.empty_cache()

        # Build interleaved job list for this seed block
        jobs = []
        for smp in samplers:
            for b in betas:
                jobs.append(("partA", f"{smp}_b{b}", smp, b, 0.0, "uniform"))
        for vname, alp, wmode in v3b_configs:
            jobs.append(("partB", vname, "v3b_shared", 0.0, alp, wmode))
        rng.shuffle(jobs)

        seed_rows = []
        for part, mname, smp, beta, alp, wmode in jobs:
            gc.collect()
            torch.cuda.empty_cache()
            g_gpu = move_gaussians(g_full_cpu, "cuda")

            if part == "partA":
                def _do_p():
                    if smp == "random_gpu":
                        idx, st = select_random_gpu(g_gpu, PRUNE_RATIO, seed=seed)
                    elif smp == "v3a_tile16":
                        idx, st = select_stratified(g_gpu, PRUNE_RATIO, "camera_time_tile", C, T, (H, W), tile_size=16, alpha=0.0, seed=seed)
                    else:
                        idx, st = select_stratified(g_gpu, PRUNE_RATIO, "voxel", C, T, (H, W), voxel_size=0.02, time_bins=4, alpha=0.0, seed=seed)
                    pr = prune_gaussians(g_gpu, idx)
                    if beta != 0.0:
                        pr = apply_opacity_compensation(pr, st["retention_ratio"], beta=beta)
                    return pr
                p_times = cuda_event_timer(_do_p, PRUNE_WARMUP, PRUNE_RUNS)

                # Use verified shared index & check SHA-256 digest!
                idx_s_cpu, st, dig = shared_indices[smp]
                idx_s = idx_s_cpu.to("cuda")
                assert sha256_idx(idx_s) == dig
                index_digests.append({"seed": seed, "sampler": smp, "beta": beta, "method": mname, "index_sha256": dig, "n_kept": st["n_kept"]})
                pr_gpu = prune_gaussians(g_gpu, idx_s)
                if beta != 0.0:
                    pr_gpu = apply_opacity_compensation(pr_gpu, st["retention_ratio"], beta=beta)
                del idx_s
            else:
                def _do_pb():
                    vm = compute_valid_mask(g_gpu)
                    vi = torch.nonzero(vm, as_tuple=False).squeeze(-1)
                    w = compute_v3_weights(g_gpu, vm, alpha=alp, weight_mode=wmode)
                    keys = torch.log(w.index_select(0, vi).clamp_min(1e-12)) + gumbel_noise
                    _, top_loc = torch.topk(keys, k=k_target, sorted=False)
                    idx = torch.sort(vi.index_select(0, top_loc)).values
                    return prune_gaussians(g_gpu, idx)
                p_times = cuda_event_timer(_do_pb, PRUNE_WARMUP, PRUNE_RUNS)

                vm = compute_valid_mask(g_gpu)
                vi = torch.nonzero(vm, as_tuple=False).squeeze(-1)
                w = compute_v3_weights(g_gpu, vm, alpha=alp, weight_mode=wmode)
                keys = torch.log(w.index_select(0, vi).clamp_min(1e-12)) + gumbel_noise
                _, top_loc = torch.topk(keys, k=k_target, sorted=False)
                idx = torch.sort(vi.index_select(0, top_loc)).values
                dig = sha256_idx(idx)
                st = {"n_total": n_total, "n_valid": int(vi.numel()), "n_kept": int(idx.numel()), "retention_ratio": int(idx.numel()) / n_total}
                index_digests.append({"seed": seed, "sampler": "v3b_shared", "beta": 0.0, "method": mname, "index_sha256": dig, "n_kept": st["n_kept"]})
                pr_gpu = prune_gaussians(g_gpu, idx)
                del vm, vi, w, keys, top_loc, idx

            # Sanity checks: exact K, unique, sorted (checked by index creation)
            assert st["n_kept"] == k_target, f"Mismatch K: {st['n_kept']} != {k_target}"
            pr_bytes = gaussian_bytes(pr_gpu)
            pr_cpu = move_gaussians(pr_gpu, "cpu")
            del g_gpu, pr_gpu
            gc.collect()
            torch.cuda.empty_cache()

            # Isolated pure render benchmark
            g_r = move_gaussians(pr_cpu, "cuda")
            torch.cuda.reset_peak_memory_stats()
            last = [None]
            def _do_r():
                last[0] = render_gaussians(decoder, g_r, ext_cuda, intr_cuda, (H, W), ts_cuda)
            r_times = cuda_event_timer(_do_r, RENDER_WARMUP, RENDER_RUNS)
            peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
            rgb = last[0].color[0].detach().cpu()
            del last, g_r, pr_cpu
            gc.collect()
            torch.cuda.empty_cache()

            p_st = stat4(p_times)
            r_st = stat4(r_times)
            fps = n_views / (r_st["median"] / 1000.0)
            ms_per_fr = r_st["median"] / n_views

            seed_rows.append({
                "seed": seed,
                "part": part,
                "method": mname,
                "sampler": smp,
                "beta": beta,
                "alpha": alp,
                "weight_mode": wmode,
                "index_sha256": dig,
                "timing_measured": True,
                "n_kept": st["n_kept"],
                "retention_ratio": st["retention_ratio"],
                "gaussian_mb": pr_bytes / (1024 ** 2),
                "prune_median_ms": p_st["median"],
                "prune_p95_ms": p_st["p95"],
                "prune_mean_ms": p_st["mean"],
                "prune_std_ms": p_st["std"],
                "render_median_ms": r_st["median"],
                "render_p95_ms": r_st["p95"],
                "render_mean_ms": r_st["mean"],
                "render_std_ms": r_st["std"],
                "render_fps_median": fps,
                "render_ms_per_frame": ms_per_fr,
                "e2e_est_no_enc_ms": p_st["median"] + r_st["median"],
                "peak_alloc_mb": peak_alloc,
                "peak_res_mb": peak_res,
                "fid_psnr": compute_psnr(rgb, ref_rgb_s),
                "fid_psnr_dyn": compute_psnr(rgb, ref_rgb_s, mask=motion_mask),
                "fid_psnr_static": compute_psnr(rgb, ref_rgb_s, mask=static_mask),
                "fid_ssim": compute_ssim(rgb, ref_rgb_s),
                "fid_lpips": lpips_fn(rgb, ref_rgb_s),
                "white_hole_ratio": white_hole_ratio(rgb, ref_rgb_s),
                "rec_psnr": compute_psnr(rgb, input_imgs),
                "rec_psnr_dyn": compute_psnr(rgb, input_imgs, mask=motion_mask),
                "rec_psnr_static": compute_psnr(rgb, input_imgs, mask=static_mask),
                "rec_ssim": compute_ssim(rgb, input_imgs),
                "rec_lpips": lpips_fn(rgb, input_imgs),
            })

        # Bracket end unpruned baseline
        _, b_end = bench_unpruned_block(g_full_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
        blk_ms_fr = 0.5 * (b_start["ms_per_frame"] + b_end["ms_per_frame"])
        blk_fps = 1000.0 / blk_ms_fr
        blk_mem = 0.5 * (b_start["peak_alloc_mb"] + b_end["peak_alloc_mb"])
        block_baselines.append({
            "seed": seed,
            "start_fps": b_start["fps_median"],
            "end_fps": b_end["fps_median"],
            "block_avg_fps": blk_fps,
            "block_ms_per_frame": blk_ms_fr,
            "block_peak_alloc_mb": blk_mem,
        })
        for r in seed_rows:
            saved = blk_ms_fr - r["render_ms_per_frame"]
            r["block_ref_fps"] = blk_fps
            r["speedup_vs_block_pct"] = (r["render_fps_median"] / blk_fps - 1.0) * 100.0
            r["vram_reduction_vs_block_pct"] = (blk_mem - r["peak_alloc_mb"]) / blk_mem * 100.0
            r["breakeven_frames"] = (r["prune_median_ms"] / saved) if saved > 1e-6 else None
        raw_rows.extend(seed_rows)
        del gumbel_noise, shared_indices
        print(f"  block ref FPS={blk_fps:.1f} (start {b_start['fps_median']:.1f}, end {b_end['fps_median']:.1f}), mem={blk_mem:.0f}MB", flush=True)

    write_csv(OUT_DIR / "raw_runs.csv", raw_rows)
    write_csv(OUT_DIR / "block_baselines.csv", block_baselines)
    write_csv(OUT_DIR / "index_digests.csv", index_digests)

    # ============================================================
    # 3. Summary, Paired vs random_gpu_b0.0, and Unrounded Target Check
    # ============================================================
    by_m = defaultdict(list)
    for r in raw_rows:
        by_m[r["method"]].append(r)

    summary_rows = []
    target_rows = []
    for m, items in sorted(by_m.items()):
        d = {"method": m, "n_seeds": len(items), "n_timed_seeds": sum(1 for x in items if x["timing_measured"])}
        for k in (
            "prune_median_ms", "render_median_ms", "render_fps_median", "speedup_vs_block_pct",
            "peak_alloc_mb", "vram_reduction_vs_block_pct", "e2e_est_no_enc_ms",
            "fid_psnr", "fid_psnr_dyn", "fid_psnr_static", "fid_ssim", "fid_lpips", "white_hole_ratio",
            "rec_psnr", "rec_psnr_dyn", "rec_psnr_static", "rec_ssim", "rec_lpips",
        ):
            vals = [float(x[k]) for x in items]
            d[f"{k}_mean"] = float(np.mean(vals))
            d[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        bes = [float(x["breakeven_frames"]) for x in items if x["breakeven_frames"] is not None]
        d["breakeven_mean"] = float(np.mean(bes)) if bes else None
        d["breakeven_unachievable_count"] = len(items) - len(bes)
        summary_rows.append(d)

        # Strict UNROUNDED target check (NO mixing across methods!)
        tcheck = {"method": m}
        all_ok = True
        for tk, thr in TARGETS.items():
            val = d["vram_reduction_vs_block_pct_mean"] if tk == "vram_reduction_pct" else d[f"{tk}_mean"]
            ok = val >= thr
            tcheck[tk] = val
            tcheck[f"{tk}_pass"] = ok
            all_ok &= ok
        tcheck["ALL_6_PASS"] = all_ok
        target_rows.append(tcheck)

    write_csv(OUT_DIR / "summary.csv", summary_rows)
    write_csv(OUT_DIR / "target_check.csv", target_rows)

    # Paired deltas vs random_gpu_b0.0
    ref_by_seed = {r["seed"]: r for r in raw_rows if r["method"] == "random_gpu_b0.0"}
    t_crit = float(sp_stats.t.ppf(0.975, df=len(SEEDS) - 1))
    paired_rows = []
    paired_md = [
        "| Method | ΔFid PSNR [95% CI] (wins) | ΔDyn Fid [95% CI] (wins) | ΔRec PSNR [95% CI] (wins) | ΔDyn Rec [95% CI] (wins) |",
        "|---|---|---|---|---|",
    ]
    for m, items in sorted(by_m.items()):
        if m == "random_gpu_b0.0":
            continue
        items_s = sorted(items, key=lambda x: x["seed"])
        pr = {"method": m}
        cols = []
        for metric in ("fid_psnr", "fid_psnr_dyn", "rec_psnr", "rec_psnr_dyn"):
            diffs = np.array([x[metric] - ref_by_seed[x["seed"]][metric] for x in items_s], dtype=np.float64)
            mu = float(np.mean(diffs))
            sd = float(np.std(diffs, ddof=1))
            half = t_crit * sd / math.sqrt(len(diffs))
            wins = int(np.sum(diffs > 0.0))
            pr[f"d_{metric}_mean"] = mu
            pr[f"d_{metric}_std"] = sd
            pr[f"d_{metric}_ci_lo"] = mu - half
            pr[f"d_{metric}_ci_hi"] = mu + half
            pr[f"d_{metric}_wins"] = wins
            cols.append(f"{mu:+.3f} [{mu-half:+.3f}, {mu+half:+.3f}] ({wins}/10)")
        paired_rows.append(pr)
        paired_md.append(f"| {m} | " + " | ".join(cols) + " |")

    write_csv(OUT_DIR / "paired_vs_random_gpu.csv", paired_rows)
    (OUT_DIR / "paired_vs_random_gpu.md").write_text("\n".join(paired_md) + "\n", encoding="utf-8")

    # Summary Markdown
    smd = [
        "| Method | Prune ms | FPS (Δ vs blk) | VRAM Save | Breakeven fr | Fid PSNR (±std) | Dyn Fid | Rec PSNR | Dyn Rec | ALL 6 PASS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    tmap = {x["method"]: x["ALL_6_PASS"] for x in target_rows}
    for d in summary_rows:
        be = f"{d['breakeven_mean']:.2f}" if d["breakeven_mean"] is not None else "NA (無法回本)"
        smd.append(
            f"| {d['method']} | {d['prune_median_ms_mean']:.2f} | "
            f"{d['render_fps_median_mean']:.1f} ({d['speedup_vs_block_pct_mean']:+.1f}%) | "
            f"{d['vram_reduction_vs_block_pct_mean']:.2f}% | {be} | "
            f"{d['fid_psnr_mean']:.3f}±{d['fid_psnr_std']:.3f} | {d['fid_psnr_dyn_mean']:.3f} | "
            f"{d['rec_psnr_mean']:.3f} | {d['rec_psnr_dyn_mean']:.3f} | {'✅' if tmap[d['method']] else '❌'} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(smd) + "\n", encoding="utf-8")

    # Run metadata
    (OUT_DIR / "run_meta.json").write_text(json.dumps({
        "prune_warmup": PRUNE_WARMUP,
        "prune_runs": PRUNE_RUNS,
        "render_warmup": RENDER_WARMUP,
        "render_runs": RENDER_RUNS,
        "chunk_size": CHUNK_SIZE,
        "seeds": SEEDS,
        "prune_ratio": PRUNE_RATIO,
        "motion_mask_coverage": mot_cov,
        "n_total": n_total,
        "n_valid": n_valid,
        "targets_unrounded": TARGETS,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }, indent=2), encoding="utf-8")
    print(f"\nPHASE 5.4 COMPLETE! All outputs saved under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
