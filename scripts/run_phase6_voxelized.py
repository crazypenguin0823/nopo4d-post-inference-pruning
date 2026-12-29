"""Phase 6 Task 3 & 4: Official Voxelized 10-seed bracketed benchmark + LOCO pipeline test.

Outputs saved strictly under results/phase6/.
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
from PIL import Image, ImageDraw
from scipy import stats as sp_stats
from torchvision import transforms

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nopo4d_prune.io import gaussian_bytes, load_cache, move_gaussians
from nopo4d_prune.metrics import LPIPSMetric, build_gt_motion_mask, compute_psnr, compute_ssim
from nopo4d_prune.multiview_eval import assert_no_test_leakage
from nopo4d_prune.pruner import prune_gaussians
from nopo4d_prune.renderer import build_decoder, render_gaussians
from nopo4d_prune.scoring import compute_valid_mask, select_keep_indices
from nopo4d_prune.v3_distribution import (
    apply_opacity_compensation,
    compute_group_ids,
    compute_v3_weights,
    select_random_gpu,
    select_stratified,
)

CACHE_VOX = ROOT / "cache" / "official_example_voxelized_encoded.pt"
OUT_DIR = ROOT / "results" / "phase6"
COMP_DIR = OUT_DIR / "comparisons"

PRUNE_WARMUP = 5
PRUNE_RUNS = 20
RENDER_WARMUP = 10
RENDER_RUNS = 30
CHUNK_SIZE = 10
SEEDS = list(range(10))
PRUNE_RATIO = 0.3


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_strip(ref_img: torch.Tensor, items: list[tuple[str, torch.Tensor]], out_path: Path, err_scale: float = 5.0) -> None:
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


def bench_unpruned(g_full_cpu, decoder, ext, intr, shape, ts):
    gc.collect()
    torch.cuda.empty_cache()
    g_r = move_gaussians(g_full_cpu, "cuda")
    torch.cuda.reset_peak_memory_stats()
    last = [None]
    def _r():
        last[0] = render_gaussians(decoder, g_r, ext, intr, shape, ts)
    t_ms = cuda_event_timer(_r, RENDER_WARMUP, RENDER_RUNS)
    alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    res = torch.cuda.max_memory_reserved() / (1024 ** 2)
    rgb = last[0].color[0].detach().cpu()
    del last, g_r
    gc.collect()
    torch.cuda.empty_cache()
    st = stat4(t_ms)
    return rgb, {
        "median_ms": st["median"], "p95_ms": st["p95"], "fps_median": ext.shape[1] / (st["median"] / 1000.0),
        "ms_per_frame": st["median"] / ext.shape[1], "peak_alloc_mb": alloc, "peak_res_mb": res,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    data = load_cache(CACHE_VOX, device="cpu")
    meta = data["meta"]
    assert meta["voxelizer_active"] is True, "Expected official voxelized cache!"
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

    # Verify voxelized coordinate scale, padding, and grouping
    g_chk = move_gaussians(g_full_cpu, "cuda")
    vm_chk = compute_valid_mask(g_chk)
    n_valid = int(vm_chk.sum().item())
    m_min = g_chk.means[0][vm_chk].min(dim=0).values.cpu().tolist()
    m_max = g_chk.means[0][vm_chk].max(dim=0).values.cpu().tolist()
    vox_grp = compute_group_ids(n_total, "voxel", C, T, (H, W), means=g_chk.means[0], t=g_chk.t[0], voxel_size=0.02, time_bins=4, voxelizer_active=True, device="cuda")
    _, vox_cnts = torch.unique(vox_grp, return_counts=True)
    # Record encode_s from official baseline summary
    enc_summary = json.loads((OUT_DIR / "official_voxelized_baseline" / "summary.json").read_text(encoding="utf-8"))
    encode_ms_ref = float(enc_summary["encode_s"]) * 1000.0
    vox_verify = {
        "voxelizer_active": True,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_padding": n_total - n_valid,
        "coord_min": [round(x, 4) for x in m_min],
        "coord_max": [round(x, 4) for x in m_max],
        "voxel_size": 0.02,
        "time_bins": 4,
        "n_voxels_002": int(vox_cnts.numel()),
        "group_size_p50": float(torch.quantile(vox_cnts.float(), 0.5).item()),
        "group_size_p95": float(torch.quantile(vox_cnts.float(), 0.95).item()),
        "group_size_max": int(vox_cnts.max().item()),
        "encode_ms_from_stage_baseline": encode_ms_ref,
    }
    (OUT_DIR / "voxelized_cache_verification.json").write_text(json.dumps(vox_verify, indent=2), encoding="utf-8")
    print("Voxelized cache verified:", vox_verify["n_valid"], "valid,", vox_verify["n_voxels_002"], "voxels", flush=True)
    del g_chk, vm_chk, vox_grp, vox_cnts
    gc.collect()
    torch.cuda.empty_cache()

    decoder = build_decoder(meta.get("background_color", [1.0, 1.0, 1.0]), chunk_size=CHUNK_SIZE, device="cuda")
    lpips_fn = LPIPSMetric(device="cuda", net="alex")

    # 10-seed paired bracketed benchmark on OFFICIAL VOXELIZED cache (r=0.3)
    rng = random.Random(62026)
    raw_rows: list[dict] = []
    block_rows: list[dict] = []
    digests: list[dict] = []
    saved_s0: dict[str, torch.Tensor] = {}

    v3b_cfgs = (
        ("v3b_s_a0.0", 0.0, "uniform"),
        ("v3b_s_motion_a0.5", 0.5, "motion_only"),
        ("v3b_s_life_a0.5", 0.5, "lifespan_only"),
        ("v3b_s_ml_a0.5", 0.5, "motion_lifespan"),
    )

    for seed in SEEDS:
        print(f"--- Official Voxelized Seed block {seed}/9 ---", flush=True)
        ref_rgb, b_start = bench_unpruned(g_full_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
        if seed == 0:
            saved_s0["Unpruned(vox)"] = ref_rgb[2]

        # Build shared keep-indices per (sampler, seed)
        g_idx = move_gaussians(g_full_cpu, "cuda")
        shared = {}
        ir, sr = select_random_gpu(g_idx, PRUNE_RATIO, seed=seed)
        shared["random_gpu"] = (ir.cpu(), sr, sha256_idx(ir))
        iv, sv = select_stratified(g_idx, PRUNE_RATIO, "voxel", C, T, (H, W), voxel_size=0.02, time_bins=4, alpha=0.0, seed=seed, voxelizer_active=True)
        shared["voxel_random_0.02"] = (iv.cpu(), sv, sha256_idx(iv))
        ie, se = select_keep_indices(g_idx, "effective_opacity", PRUNE_RATIO, extrinsics_c2w=ext_cuda, timestamps=ts_cuda, chunk_size=2)
        shared["effective_opacity"] = (ie.cpu(), se, sha256_idx(ie))

        vm = compute_valid_mask(g_idx)
        vi = torch.nonzero(vm, as_tuple=False).squeeze(-1)
        gen_g = torch.Generator(device="cuda").manual_seed(20000 + seed)
        u_sh = torch.rand(vi.numel(), generator=gen_g, device="cuda", dtype=torch.float32).clamp(1e-12, 1.0 - 1e-7)
        gumbel_noise = -torch.log(-torch.log(u_sh))
        k_target = int(round(int(vi.numel()) * (1.0 - PRUNE_RATIO)))
        del g_idx, ir, iv, ie, vm, vi, u_sh
        gc.collect()
        torch.cuda.empty_cache()

        jobs = [
            ("effop", "effective_opacity", "effective_opacity", 0.0, 0.0, "none"),
            ("partA", "random_gpu_b0.0", "random_gpu", 0.0, 0.0, "uniform"),
            ("partA", "random_gpu_b0.25", "random_gpu", 0.25, 0.0, "uniform"),
            ("partA", "voxel_random_0.02_b0.0", "voxel_random_0.02", 0.0, 0.0, "uniform"),
            ("partA", "voxel_random_0.02_b0.25", "voxel_random_0.02", 0.25, 0.0, "uniform"),
        ] + [("partB", n, "v3b_shared", 0.0, a, wm) for n, a, wm in v3b_cfgs]
        rng.shuffle(jobs)

        seed_rows = []
        for part, mname, smp, beta, alp, wmode in jobs:
            gc.collect()
            torch.cuda.empty_cache()
            g_gpu = move_gaussians(g_full_cpu, "cuda")

            def _prune_once():
                if smp == "effective_opacity":
                    idx, st = select_keep_indices(g_gpu, "effective_opacity", PRUNE_RATIO, extrinsics_c2w=ext_cuda, timestamps=ts_cuda, chunk_size=2)
                    return prune_gaussians(g_gpu, idx), idx, st
                if smp == "random_gpu":
                    idx, st = select_random_gpu(g_gpu, PRUNE_RATIO, seed=seed)
                    pr = prune_gaussians(g_gpu, idx)
                    if beta != 0.0:
                        pr = apply_opacity_compensation(pr, st["retention_ratio"], beta=beta)
                    return pr, idx, st
                if smp == "voxel_random_0.02":
                    idx, st = select_stratified(g_gpu, PRUNE_RATIO, "voxel", C, T, (H, W), voxel_size=0.02, time_bins=4, alpha=0.0, seed=seed, voxelizer_active=True)
                    pr = prune_gaussians(g_gpu, idx)
                    if beta != 0.0:
                        pr = apply_opacity_compensation(pr, st["retention_ratio"], beta=beta)
                    return pr, idx, st
                # partB shared gumbel
                vm_l = compute_valid_mask(g_gpu)
                vi_l = torch.nonzero(vm_l, as_tuple=False).squeeze(-1)
                w = compute_v3_weights(g_gpu, vm_l, alpha=alp, weight_mode=wmode)
                keys = torch.log(w.index_select(0, vi_l).clamp_min(1e-12)) + gumbel_noise
                _, tl = torch.topk(keys, k=k_target, sorted=False)
                idx = torch.sort(vi_l.index_select(0, tl)).values
                st = {"n_total": n_total, "n_valid": int(vi_l.numel()), "n_kept": int(idx.numel()), "retention_ratio": int(idx.numel()) / n_total}
                return prune_gaussians(g_gpu, idx), idx, st

            # Measure pure prune
            p_times = cuda_event_timer(lambda: _prune_once()[0], PRUNE_WARMUP, PRUNE_RUNS)
            # ACTUALLY measure prune+render end-to-end (not just sum!)
            def _e2e_pr():
                pr, _, _ = _prune_once()
                render_gaussians(decoder, pr, ext_cuda, intr_cuda, (H, W), ts_cuda)
            e2e_pr_times = cuda_event_timer(_e2e_pr, 2, 5)

            # Produce pruned copy using verified shared index for partA/effop
            if part in ("partA", "effop"):
                idx_s_cpu, st, dig = shared[smp]
                idx_s = idx_s_cpu.to("cuda")
                assert sha256_idx(idx_s) == dig
                pr_gpu = prune_gaussians(g_gpu, idx_s)
                if beta != 0.0:
                    pr_gpu = apply_opacity_compensation(pr_gpu, st["retention_ratio"], beta=beta)
                del idx_s
            else:
                pr_gpu, idx_b, st = _prune_once()
                dig = sha256_idx(idx_b)
                del idx_b

            assert st["n_kept"] == k_target
            digests.append({"seed": seed, "method": mname, "sampler": smp, "beta": beta, "index_sha256": dig, "n_kept": st["n_kept"]})
            pr_bytes = gaussian_bytes(pr_gpu)
            pr_cpu = move_gaussians(pr_gpu, "cpu")
            del g_gpu, pr_gpu
            gc.collect()
            torch.cuda.empty_cache()

            # Isolated pure render
            g_r = move_gaussians(pr_cpu, "cuda")
            torch.cuda.reset_peak_memory_stats()
            last = [None]
            r_times = cuda_event_timer(lambda: last.__setitem__(0, render_gaussians(decoder, g_r, ext_cuda, intr_cuda, (H, W), ts_cuda)), RENDER_WARMUP, RENDER_RUNS)
            peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
            rgb = last[0].color[0].detach().cpu()
            del last, g_r, pr_cpu
            gc.collect()
            torch.cuda.empty_cache()

            if seed == 0 and mname in ("effective_opacity", "random_gpu_b0.0", "random_gpu_b0.25", "voxel_random_0.02_b0.0", "voxel_random_0.02_b0.25"):
                saved_s0[mname] = rgb[2]

            p_st = stat4(p_times)
            r_st = stat4(r_times)
            e2e_st = stat4(e2e_pr_times)
            fps = n_views / (r_st["median"] / 1000.0)
            seed_rows.append({
                "seed": seed, "method": mname, "sampler": smp, "beta": beta, "alpha": alp,
                "index_sha256": dig, "n_kept": st["n_kept"], "gaussian_mb": pr_bytes / (1024 ** 2),
                "prune_median_ms": p_st["median"], "render_median_ms": r_st["median"],
                "render_p95_ms": r_st["p95"], "render_fps_median": fps,
                "render_ms_per_frame": r_st["median"] / n_views,
                "e2e_prune_render_measured_ms": e2e_st["median"],
                "e2e_component_sum_no_enc_ms": p_st["median"] + r_st["median"],
                "e2e_est_with_enc_ms": encode_ms_ref + e2e_st["median"],
                "peak_alloc_mb": peak_alloc, "peak_res_mb": peak_res,
                "fid_psnr": compute_psnr(rgb, ref_rgb),
                "fid_psnr_dyn": compute_psnr(rgb, ref_rgb, mask=motion_mask),
                "fid_ssim": compute_ssim(rgb, ref_rgb),
                "fid_lpips": lpips_fn(rgb, ref_rgb),
                "white_hole_ratio": white_hole_ratio(rgb, ref_rgb),
                "rec_psnr": compute_psnr(rgb, input_imgs),
                "rec_psnr_dyn": compute_psnr(rgb, input_imgs, mask=motion_mask),
                "rec_ssim": compute_ssim(rgb, input_imgs),
                "rec_lpips": lpips_fn(rgb, input_imgs),
            })

        _, b_end = bench_unpruned(g_full_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
        blk_ms_fr = 0.5 * (b_start["ms_per_frame"] + b_end["ms_per_frame"])
        blk_fps = 1000.0 / blk_ms_fr
        blk_mem = 0.5 * (b_start["peak_alloc_mb"] + b_end["peak_alloc_mb"])
        block_rows.append({"seed": seed, "start_fps": b_start["fps_median"], "end_fps": b_end["fps_median"], "block_fps": blk_fps, "block_mem_mb": blk_mem})
        for r in seed_rows:
            saved = blk_ms_fr - r["render_ms_per_frame"]
            r["block_ref_fps"] = blk_fps
            r["speedup_vs_block_pct"] = (r["render_fps_median"] / blk_fps - 1.0) * 100.0
            r["vram_reduction_vs_block_pct"] = (blk_mem - r["peak_alloc_mb"]) / blk_mem * 100.0
            r["breakeven_frames"] = (r["prune_median_ms"] / saved) if saved > 1e-6 else None
        raw_rows.extend(seed_rows)
        del gumbel_noise, shared

    write_csv(OUT_DIR / "voxelized_raw_runs.csv", raw_rows)
    write_csv(OUT_DIR / "voxelized_block_baselines.csv", block_rows)
    write_csv(OUT_DIR / "voxelized_index_digests.csv", digests)

    # Summary & paired tables
    by_m = defaultdict(list)
    for r in raw_rows:
        by_m[r["method"]].append(r)

    s_rows = []
    smd = [
        "# Phase 6 Official Voxelized 10-Seed Summary (`r=0.3`, `N=2,969,174`)",
        "",
        "| Method | Prune ms | Render ms | Meas. Prune+Render ms | FPS (Δ vs blk) | VRAM Save | BE fr | Fid PSNR (±std) | Dyn Fid | WhiteHole | Rec PSNR | Dyn Rec |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, items in sorted(by_m.items()):
        d = {"method": m, "n_seeds": len(items)}
        for k in ("prune_median_ms", "render_median_ms", "e2e_prune_render_measured_ms", "e2e_component_sum_no_enc_ms", "e2e_est_with_enc_ms", "render_fps_median", "speedup_vs_block_pct", "vram_reduction_vs_block_pct", "peak_alloc_mb", "fid_psnr", "fid_psnr_dyn", "fid_ssim", "fid_lpips", "white_hole_ratio", "rec_psnr", "rec_psnr_dyn", "rec_ssim", "rec_lpips"):
            vals = [float(x[k]) for x in items]
            d[f"{k}_mean"] = float(np.mean(vals))
            d[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        bes = [float(x["breakeven_frames"]) for x in items if x["breakeven_frames"] is not None]
        d["breakeven_mean"] = float(np.mean(bes)) if bes else None
        s_rows.append(d)
        be = f"{d['breakeven_mean']:.2f}" if d["breakeven_mean"] is not None else "NA"
        smd.append(
            f"| {m} | {d['prune_median_ms_mean']:.2f} | {d['render_median_ms_mean']:.2f} | {d['e2e_prune_render_measured_ms_mean']:.2f} | "
            f"{d['render_fps_median_mean']:.1f} ({d['speedup_vs_block_pct_mean']:+.1f}%) | {d['vram_reduction_vs_block_pct_mean']:.2f}% | {be} | "
            f"{d['fid_psnr_mean']:.3f}±{d['fid_psnr_std']:.3f} | {d['fid_psnr_dyn_mean']:.3f} | {d['white_hole_ratio_mean']*100:.3f}% | "
            f"{d['rec_psnr_mean']:.3f} | {d['rec_psnr_dyn_mean']:.3f} |"
        )
    write_csv(OUT_DIR / "voxelized_summary.csv", s_rows)
    (OUT_DIR / "voxelized_summary.md").write_text("\n".join(smd) + "\n", encoding="utf-8")

    # Save comparison strip
    if "Unpruned(vox)" in saved_s0:
        order = [k for k in ("Unpruned(vox)", "effective_opacity", "random_gpu_b0.0", "random_gpu_b0.25", "voxel_random_0.02_b0.0", "voxel_random_0.02_b0.25") if k in saved_s0]
        save_strip(saved_s0["Unpruned(vox)"], [(k, saved_s0[k]) for k in order], COMP_DIR / "phase6_voxelized_r30_cam0_t2.png")

    # True same-beta paired comparisons
    t_crit = float(sp_stats.t.ppf(0.975, df=len(SEEDS) - 1))
    pairs = [
        ("voxel_random_0.02_b0.0", "random_gpu_b0.0"),
        ("voxel_random_0.02_b0.25", "random_gpu_b0.25"),
        ("voxel_random_0.02_b0.25", "voxel_random_0.02_b0.0"),
        ("random_gpu_b0.25", "random_gpu_b0.0"),
        ("voxel_random_0.02_b0.25", "effective_opacity"),
        ("v3b_s_motion_a0.5", "v3b_s_a0.0"),
        ("v3b_s_life_a0.5", "v3b_s_a0.0"),
        ("v3b_s_ml_a0.5", "v3b_s_a0.0"),
        ("v3b_s_life_a0.5", "v3b_s_motion_a0.5"),
    ]
    p_md = [
        "# Phase 6 Official Voxelized Paired Comparisons (10 paired seeds)",
        "",
        "| Comparison (A − B) | ΔFid PSNR [95% CI] (wins) | ΔDyn Fid [95% CI] (wins) | ΔRec PSNR [95% CI] (wins) | ΔDyn Rec [95% CI] (wins) |",
        "|---|---|---|---|---|",
    ]
    for a, b in pairs:
        ba = {x["seed"]: x for x in by_m[a]}
        bb = {x["seed"]: x for x in by_m[b]}
        cols = []
        for m in ("fid_psnr", "fid_psnr_dyn", "rec_psnr", "rec_psnr_dyn"):
            diffs = np.array([ba[s][m] - bb[s][m] for s in SEEDS], dtype=np.float64)
            mu, sd = float(diffs.mean()), float(diffs.std(ddof=1))
            half = t_crit * sd / math.sqrt(len(diffs))
            wins = int((diffs > 0).sum())
            cols.append(f"{mu:+.3f} [{mu-half:+.3f}, {mu+half:+.3f}] ({wins}/10)")
        p_md.append(f"| {a} − {b} | " + " | ".join(cols) + " |")
    (OUT_DIR / "voxelized_paired.md").write_text("\n".join(p_md) + "\n", encoding="utf-8")

    # Task 4: Leave-One-Camera-Out (LOCO) pipeline smoke test on assets/examples (cam0,1,2 -> input only)
    print("\nRunning LOCO pipeline test (cam0,1,2 -> encoder, cam3 strictly held out)...", flush=True)
    in_fns = [fn for fn in meta["filenames"] if not fn.startswith("cam3_")]
    assert_no_test_leakage(in_fns, held_out_cameras={3})
    sys.path.insert(0, str(ROOT / "upstream" / "NoPo4D"))
    from src.model.nopo4d import NoPo4D
    model = NoPo4D.from_pretrained("bralani01/nopo4d").to("cuda").eval()
    imgs_3cam = torch.stack([to_t(Image.open(img_dir / fn).convert("RGB")) for fn in in_fns]).unsqueeze(0).to("cuda")
    ts_3cam = torch.linspace(0, 1, T, device="cuda").repeat(3).unsqueeze(0)
    with torch.no_grad():
        enc3 = model.forward(imgs_3cam, timestamps=ts_3cam, num_cameras=3)
    loco_res = {
        "input_cameras": [0, 1, 2],
        "held_out_camera": 3,
        "leakage_check_passed": True,
        "input_shape": list(imgs_3cam.shape),
        "encoder_3cam_ok": enc3.gaussians is not None,
        "num_gaussians_3cam": int(enc3.gaussians.means.shape[1]),
        "note": "Pipeline test only on dev example assets/examples. Held-out cam3 RGB NOT fed to encoder or pose fitting; true held-out novel-view GT evaluation requires external multi-view dataset with known/aligned rig extrinsics.",
    }
    (OUT_DIR / "loco_pipeline_test.json").write_text(json.dumps(loco_res, indent=2), encoding="utf-8")
    print("LOCO pipeline test OK:", loco_res["num_gaussians_3cam"], "Gaussians (3 cams, official voxelizer)", flush=True)
    print("\nPHASE 6 COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
