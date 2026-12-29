"""Independent recomputation & verification script for Phase 6C tables."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

ROOT = Path("/mnt/e/VP")
IN_DIR = ROOT / "results" / "phase6c"


def main() -> None:
    rows = list(csv.DictReader((IN_DIR / "raw_runs.csv").open(encoding="utf-8")))
    # Seed -> Clip -> Scene -> Equal-weight mean across 3 scenes
    by_cm = defaultdict(list)
    for r in rows:
        by_cm[(r["scene"], int(r["clip_idx"]), r["method"])].append(r)

    clip_rows = []
    for (sc, ci, m), items in sorted(by_cm.items()):
        clip_rows.append({
            "scene": sc, "clip_idx": ci, "method": m, "n_seeds": len(items),
            "gt_psnr": float(np.mean([float(x["gt_psnr"]) for x in items])),
            "gt_psnr_dyn": float(np.mean([float(x["gt_psnr_dyn"]) for x in items])),
            "gt_ssim": float(np.mean([float(x["gt_ssim"]) for x in items])),
            "gt_lpips": float(np.mean([float(x["gt_lpips"]) for x in items])),
            "fid_psnr": float(np.mean([float(x["fid_psnr"]) for x in items])),
            "fid_psnr_dyn": float(np.mean([float(x["fid_psnr_dyn"]) for x in items])),
        })

    by_sm = defaultdict(list)
    for cr in clip_rows:
        by_sm[(cr["scene"], cr["method"])].append(cr)

    scene_rows = []
    for (sc, m), items in sorted(by_sm.items()):
        scene_rows.append({
            "scene": sc, "method": m, "n_clips": len(items),
            "gt_psnr": float(np.mean([x["gt_psnr"] for x in items])),
            "gt_psnr_dyn": float(np.mean([x["gt_psnr_dyn"] for x in items])),
            "gt_ssim": float(np.mean([x["gt_ssim"] for x in items])),
            "gt_lpips": float(np.mean([x["gt_lpips"] for x in items])),
            "fid_psnr": float(np.mean([x["fid_psnr"] for x in items])),
            "fid_psnr_dyn": float(np.mean([x["fid_psnr_dyn"] for x in items])),
        })

    by_m = defaultdict(list)
    for sr in scene_rows:
        by_m[sr["method"]].append(sr)

    unp_gt = float(np.mean([x["gt_psnr"] for x in by_m["unpruned"]]))
    md = [
        "# Phase 6C Independent Recomputation Summary (`test_K_cal`, 10 seeds, 3 scenes equal-weight)",
        "",
        "| Method | GT PSNR | Δ vs Unpruned | GT Dyn PSNR | GT SSIM | GT LPIPS | Fid PSNR | Dyn Fid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, srs in sorted(by_m.items()):
        gt_p = float(np.mean([x["gt_psnr"] for x in srs]))
        gt_d = float(np.mean([x["gt_psnr_dyn"] for x in srs]))
        gt_s = float(np.mean([x["gt_ssim"] for x in srs]))
        gt_l = float(np.mean([x["gt_lpips"] for x in srs]))
        fd_p = float(np.mean([x["fid_psnr"] for x in srs]))
        fd_d = float(np.mean([x["fid_psnr_dyn"] for x in srs]))
        md.append(f"| {m} | {gt_p:.3f} | {gt_p - unp_gt:+.3f} | {gt_d:.3f} | {gt_s:.4f} | {gt_l:.4f} | {fd_p:.2f} | {fd_d:.2f} |")

    # Scene-level 95% CI (n=3 scenes, df=2)
    t2 = float(sp_stats.t.ppf(0.975, df=2))
    md += ["", "## Scene-Level Paired Deltas (n=3 scenes, df=2; exploratory small sample!)", "", "| Comparison | ΔGT PSNR [95% CI] | ΔGT Dyn [95% CI] |", "|---|---|---|"]
    for a, b in (
        ("voxel_random_0.02_b0.25", "unpruned"),
        ("voxel_random_0.02_b0.25", "random_gpu_b0.25"),
        ("voxel_random_0.02_b0.25", "random_gpu_b0.0"),
        ("voxel_random_0.02_b0.25", "voxel_random_0.02_b0.0"),
        ("random_gpu_b0.25", "random_gpu_b0.0"),
        ("voxel_random_0.02_b0.25", "effective_opacity"),
    ):
        ba = {x["scene"]: x for x in by_m[a]}
        bb = {x["scene"]: x for x in by_m[b]}
        sc_list = sorted(ba.keys())
        dp = np.array([ba[s]["gt_psnr"] - bb[s]["gt_psnr"] for s in sc_list])
        dd = np.array([ba[s]["gt_psnr_dyn"] - bb[s]["gt_psnr_dyn"] for s in sc_list])
        mp, hp = float(dp.mean()), t2 * float(dp.std(ddof=1)) / math.sqrt(3)
        md_v, hd = float(dd.mean()), t2 * float(dd.std(ddof=1)) / math.sqrt(3)
        md.append(f"| {a} − {b} | {mp:+.3f} [{mp-hp:+.3f}, {mp+hp:+.3f}] | {md_v:+.3f} [{md_v-hd:+.3f}, {md_v+hd:+.3f}] |")

    # Timing summary across 15 clips
    trows = list(csv.DictReader((IN_DIR / "timing_summary_15clips.csv").open(encoding="utf-8")))
    md += ["", "## Direct N3DV 15-Clip Timing & Peak VRAM (Unpruned vs `voxel_random_0.02_b0.25`)", ""]
    u_fps = float(np.mean([float(x["unpruned_render_fps"]) for x in trows]))
    v_fps = float(np.mean([float(x["voxel_random_0.02_b0.25_render_fps"]) for x in trows]))
    spd = float(np.mean([float(x["speedup_pct"]) for x in trows]))
    vram = float(np.mean([float(x["vram_save_pct"]) for x in trows]))
    p_ms = float(np.mean([float(x["prune_med_ms"]) for x in trows]))
    pr_ms = float(np.mean([float(x["prune_plus_render_4v_med_ms"]) for x in trows]))
    enc_ms = float(np.mean([float(x["encode_ms_no_io"]) for x in trows]))
    bes = [float(x["breakeven_frames"]) for x in trows if x["breakeven_frames"] not in ("", "None")]
    md.append(f"- Unpruned 4-view render FPS (mean 15 clips): **{u_fps:.2f} FPS**")
    md.append(f"- `voxel_random_0.02_b0.25` 4-view render FPS: **{v_fps:.2f} FPS** (**{spd:+.2f}%**)")
    md.append(f"- Isolated peak VRAM allocated saving: **{vram:.2f}%**")
    md.append(f"- One-time prune median: **{p_ms:.2f} ms** | prune+render 4v: **{pr_ms:.2f} ms** | encode (no I/O): **{enc_ms:.1f} ms**")
    md.append(f"- Break-even frames: **{float(np.mean(bes)):.2f} frames** (range {min(bes):.1f}–{max(bes):.1f})")

    out_md = IN_DIR / "recomputed_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
