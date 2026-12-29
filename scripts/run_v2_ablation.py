"""Run Stage 3 v2 local spatial-temporal voxel quota ablation at r=0.3 and r=0.5."""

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
from nopo4d_prune.scoring import compute_scores, compute_valid_mask, select_keep_indices
from nopo4d_prune.v2_voxel import select_local_voxel_topk

OUT_DIR = ROOT / "results" / "stage4_eval"
COMP_DIR = OUT_DIR / "comparisons"
CACHE_PATH = ROOT / "cache" / "official_example_encoded.pt"


def load_input_images(meta: dict) -> torch.Tensor:
    img_dir = Path(meta["image_dir"])
    to_t = transforms.ToTensor()
    return torch.stack([to_t(Image.open(img_dir / fn).convert("RGB")) for fn in meta["filenames"]])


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


def bench_render(pruned_cpu, decoder, ext, intr, shape, ts, warmup=5, runs=20):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    g_cuda = move_gaussians(pruned_cpu, "cuda")
    for _ in range(warmup):
        out = render_gaussians(decoder, g_cuda, ext, intr, shape, ts)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = render_gaussians(decoder, g_cuda, ext, intr, shape, ts)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    res = torch.cuda.max_memory_reserved() / (1024 ** 2)
    rgb = out.color[0].detach().cpu()
    del out, g_cuda
    gc.collect()
    torch.cuda.empty_cache()
    med = float(np.median(times))
    return rgb, {
        "render_median_ms": med,
        "render_p95_ms": float(np.percentile(times, 95)),
        "render_fps_median": ext.shape[1] / (med / 1000.0),
        "peak_alloc_mb": alloc,
        "peak_reserved_mb": res,
    }


def main() -> None:
    data = load_cache(CACHE_PATH, device="cpu")
    meta = data["meta"]
    g_full_cpu = data["gaussians"]
    H, W = meta["image_shape"]
    num_cameras = meta["num_cameras"]
    ext_cuda = data["extrinsic_c2w"].to("cuda")
    intr_cuda = data["intrinsic"].to("cuda")
    ts_cuda = data["input_timestamps"].to("cuda")
    input_imgs = load_input_images(meta)
    motion_mask, _ = build_gt_motion_mask(input_imgs, num_cameras=num_cameras, threshold=0.04)

    decoder = build_decoder(meta.get("background_color", [1.0, 1.0, 1.0]), chunk_size=10, device="cuda")
    lpips_fn = LPIPSMetric(device="cuda", net="alex")

    # Reference unpruned render
    ref_rgb, ref_b = bench_render(g_full_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
    print(f"Ref: FPS={ref_b['render_fps_median']:.1f}, Mem={ref_b['peak_alloc_mb']:.0f}MB")

    experiments = []
    for r in (0.3, 0.5):
        experiments.append(("random_s0", "random", r, 0.0, 0.0, 0))
        experiments.append(("v2_vox0.05_opacity", "opacity", r, 0.0, 0.05, 0))
        experiments.append(("v2_vox0.05_effop", "effective_opacity", r, 0.0, 0.05, 0))
        experiments.append(("v2_vox0.05_planA_lam0.5", "motion_lifespan", r, 0.5, 0.05, 0))
        experiments.append(("v2_vox0.05_planA_lam1.0", "motion_lifespan", r, 1.0, 0.05, 0))
        experiments.append(("v2_vox0.02_effop", "effective_opacity", r, 0.0, 0.02, 0))
        experiments.append(("v2_vox0.02_planA_lam0.5", "motion_lifespan", r, 0.5, 0.02, 0))

    rows = []
    saved_r30 = {"Unpruned": ref_rgb[2]}

    for name, method, r, lam, vox, seed in experiments:
        gc.collect()
        torch.cuda.empty_cache()
        g_gpu = move_gaussians(g_full_cpu, "cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if method == "random":
            idx, st = select_keep_indices(g_gpu, "random", r, seed=seed)
        else:
            valid = compute_valid_mask(g_gpu)
            scores, _ = compute_scores(g_gpu, method, extrinsics_c2w=ext_cuda, timestamps=ts_cuda, lam=lam, chunk_size=2)
            idx, st = select_local_voxel_topk(scores, valid, g_gpu.means[0], g_gpu.t[0], prune_ratio=r, voxel_size=vox, time_bins=4)
        pruned_gpu = prune_gaussians(g_gpu, idx)
        torch.cuda.synchronize()
        prune_ms = (time.perf_counter() - t0) * 1000.0
        pruned_cpu = move_gaussians(pruned_gpu, "cpu")
        del g_gpu, pruned_gpu, idx
        gc.collect()
        torch.cuda.empty_cache()

        rgb, b = bench_render(pruned_cpu, decoder, ext_cuda, intr_cuda, (H, W), ts_cuda)
        del pruned_cpu

        fps_gain = (b["render_fps_median"] / ref_b["render_fps_median"] - 1.0) * 100.0
        mem_save = (ref_b["peak_alloc_mb"] - b["peak_alloc_mb"]) / ref_b["peak_alloc_mb"] * 100.0
        fid_psnr = compute_psnr(rgb, ref_rgb)
        fid_dyn = compute_psnr(rgb, ref_rgb, mask=motion_mask)
        fid_ssim = compute_ssim(rgb, ref_rgb)
        fid_lpips = lpips_fn(rgb, ref_rgb)
        rec_psnr = compute_psnr(rgb, input_imgs)
        rec_dyn = compute_psnr(rgb, input_imgs, mask=motion_mask)

        row = {
            "name": name,
            "method": method,
            "prune_ratio": r,
            "lam": lam,
            "voxel_size": vox,
            "n_kept": st["n_kept"],
            "n_voxels": st.get("n_voxels", 0),
            "retention_pct": round(st["retention_ratio"] * 100, 2),
            "prune_ms": round(prune_ms, 1),
            "render_fps": round(b["render_fps_median"], 1),
            "fps_gain_pct": round(fps_gain, 1),
            "peak_alloc_mb": round(b["peak_alloc_mb"], 0),
            "mem_save_pct": round(mem_save, 1),
            "fid_psnr": round(fid_psnr, 2),
            "fid_psnr_dyn": round(fid_dyn, 2),
            "fid_ssim": round(fid_ssim, 4),
            "fid_lpips": round(fid_lpips, 4),
            "rec_psnr": round(rec_psnr, 2),
            "rec_psnr_dyn": round(rec_dyn, 2),
        }
        rows.append(row)
        print(
            f"{name:26s} r={r:.1f} | kept={row['retention_pct']:5.2f}% | vox={row['n_voxels']:7d} | "
            f"FPS={row['render_fps']:5.1f} ({row['fps_gain_pct']:+5.1f}%) | Mem={row['mem_save_pct']:+4.1f}% | "
            f"Fid={row['fid_psnr']:5.2f} (dyn {row['fid_psnr_dyn']:5.2f}) | SSIM={row['fid_ssim']:.4f} | LPIPS={row['fid_lpips']:.4f} | "
            f"Rec={row['rec_psnr']:5.2f} (dyn {row['rec_psnr_dyn']:5.2f})"
        )
        if r == 0.3 and name in ("random_s0", "v2_vox0.05_opacity", "v2_vox0.05_effop", "v2_vox0.05_planA_lam0.5", "v2_vox0.02_planA_lam0.5"):
            saved_r30[name.replace("v2_", "")] = rgb[2]

    # Save CSV / MD / comparison strip
    csv_path = OUT_DIR / "v2_voxel_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "| Method | r | Kept (%) | Voxels | Prune ms | FPS (Gain) | Mem Save | Fid PSNR (Dyn) | Fid SSIM | Fid LPIPS | Rec PSNR (Dyn) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in rows:
        md_lines.append(
            f"| {x['name']} | {x['prune_ratio']:.1f} | {x['retention_pct']:.2f}% | {x['n_voxels']} | "
            f"{x['prune_ms']:.1f} | {x['render_fps']:.1f} ({x['fps_gain_pct']:+.1f}%) | {x['mem_save_pct']:+.1f}% | "
            f"{x['fid_psnr']:.2f} ({x['fid_psnr_dyn']:.2f}) | {x['fid_ssim']:.4f} | {x['fid_lpips']:.4f} | "
            f"{x['rec_psnr']:.2f} ({x['rec_psnr_dyn']:.2f}) |"
        )
    (OUT_DIR / "v2_voxel_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    save_comparison_strip(ref_rgb[2], list(saved_r30.items()), COMP_DIR / "compare_v2_r30_cam0_t2.png", err_scale=5.0)
    print(f"Saved v2 results to {csv_path}")


if __name__ == "__main__":
    main()
