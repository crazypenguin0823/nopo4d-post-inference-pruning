"""Phase 6C: Corrected Formal N3DV Evaluation (test_K_cal, 10 seeds, counterfactual leak test,
direct N3DV-measured render FPS & isolated peak VRAM across all 15 clips).

Does NOT modify prior results or tune any algorithm/parameter.
All outputs saved strictly under results/phase6c/.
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

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import stats as sp_stats
from torchvision import transforms

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream" / "NoPo4D"))

from src.model.nopo4d import NoPo4D
from src.model.encoder.heads.gaussian.voxelization import TORCH_SCATTER_AVAILABLE

from nopo4d_prune.io import gaussian_bytes, move_gaussians
from nopo4d_prune.metrics import LPIPSMetric, build_gt_motion_mask, compute_psnr, compute_ssim
from nopo4d_prune.multiview_eval import umeyama_sim3
from nopo4d_prune.pruner import prune_gaussians
from nopo4d_prune.renderer import build_decoder, render_gaussians
from nopo4d_prune.scoring import compute_valid_mask, select_keep_indices
from nopo4d_prune.v3_distribution import (
    apply_opacity_compensation,
    select_random_gpu,
    select_stratified,
)

DATA_ROOT = ROOT / "data" / "N3DV"
SPLITS_PATH = ROOT / "results" / "phase6b" / "frozen_splits.json"
OUT_DIR = ROOT / "results" / "phase6c"
COMP_DIR = OUT_DIR / "comparisons"

IMG_SIZE = 448
PRUNE_RATIO = 0.3
SEEDS = list(range(10))  # Full 10 paired seeds 0..9!
CHUNK_SIZE = 10
TIMING_WARMUP = 5
TIMING_RUNS = 20


def llff_pose_to_opencv_c2w(row: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    pose = row[:15].reshape(3, 5).astype(np.float64)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = pose[:, 1]
    c2w[:3, 1] = pose[:, 0]
    c2w[:3, 2] = -pose[:, 2]
    c2w[:3, 3] = pose[:, 3]
    return c2w, float(pose[0, 4]), float(pose[1, 4]), float(pose[2, 4])


def normalized_intrinsics_for_center_crop(h: float, w: float, f: float, out_size: int = IMG_SIZE) -> np.ndarray:
    """Convert calibrated (H, W, f) after center-crop square & resize to out_size x out_size
    into PIXEL-UNIT intrinsics matching `encoder_output.camera_pose['intrinsic']` & `gsplat`!
    (Note: decoder_4dgs.py docstring erroneously says 'normalized', but actual values are pixel units.)
    """
    sq = min(h, w)
    s = float(out_size) / sq
    return np.array([[f * s, 0.0, out_size * 0.5], [0.0, f * s, out_size * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)


def read_frames_with_pts(mp4_path: Path, frame_indices: list[int], out_size: int = IMG_SIZE) -> tuple[np.ndarray, list[float]]:
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened(), f"Cannot open {mp4_path}"
    frames = []
    pts_ms = []
    for fi in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        assert ok, f"Failed to decode frame {fi} from {mp4_path}"
        pts_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sq = min(h, w)
        sy, sx = (h - sq) // 2, (w - sq) // 2
        resized = cv2.resize(rgb[sy:sy + sq, sx:sx + sq], (out_size, out_size), interpolation=cv2.INTER_AREA)
        frames.append(np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1)))
    cap.release()
    return np.stack(frames, axis=0), pts_ms


def sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def cuda_event_timer(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(float(e0.elapsed_time(e1)))
    return times


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def align_cam00_with_diagnostics(pb_in: list[np.ndarray], pred_in_c2w: np.ndarray, pb_test: np.ndarray) -> tuple[np.ndarray, dict]:
    cal_in = [llff_pose_to_opencv_c2w(r)[0] for r in pb_in]
    src_pts = np.stack([c[:3, 3] for c in cal_in], axis=0)
    dst_pts = np.stack([c[:3, 3] for c in pred_in_c2w], axis=0)
    scale, R, t = umeyama_sim3(src_pts, dst_pts)
    aligned_src = scale * (src_pts @ R.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((aligned_src - dst_pts) ** 2, axis=1))))

    # Relative baseline scale = mean pairwise distance of predicted input camera centers
    dists = []
    for i in range(len(dst_pts)):
        for j in range(i + 1, len(dst_pts)):
            dists.append(float(np.linalg.norm(dst_pts[i] - dst_pts[j])))
    mean_baseline = float(np.mean(dists))
    rel_rmse = rmse / max(mean_baseline, 1e-12)

    # Rotation errors (deg) between R @ R_cal_in and R_pred_in
    rot_errs_deg = []
    for ci, pr in zip(cal_in, pred_in_c2w):
        R_al = R @ ci[:3, :3]
        R_diff = R_al.T @ pr[:3, :3]
        tr = np.clip((np.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0)
        rot_errs_deg.append(float(np.degrees(np.arccos(tr))))

    cal_test, ht, wt, ft = llff_pose_to_opencv_c2w(pb_test)
    test_c2w = np.eye(4, dtype=np.float32)
    test_c2w[:3, :3] = (R @ cal_test[:3, :3]).astype(np.float32)
    test_c2w[:3, 3] = (scale * (R @ cal_test[:3, 3]) + t).astype(np.float32)
    return test_c2w, {
        "sim3_scale": round(scale, 6),
        "sim3_input_rmse": round(rmse, 6),
        "mean_pred_baseline": round(mean_baseline, 6),
        "sim3_rel_rmse": round(rel_rmse, 6),
        "rot_err_mean_deg": round(float(np.mean(rot_errs_deg)), 4),
        "rot_err_max_deg": round(float(np.max(rot_errs_deg)), 4),
        "cam00_hwf": [ht, wt, ft],
    }


def main() -> None:
    assert TORCH_SCATTER_AVAILABLE, "Phase 6C requires official voxelizer via scatter_overlay!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda")
    model = NoPo4D.from_pretrained("bralani01/nopo4d").to(device).eval()
    assert model.encoder.gaussian_head.voxelizer is not None
    decoder = build_decoder(model.decoder.background_color.detach().cpu().tolist(), chunk_size=CHUNK_SIZE, device=device)
    lpips_fn = LPIPSMetric(device=device, net="alex")

    raw_rows: list[dict] = []
    sens_rows: list[dict] = []
    align_rows: list[dict] = []
    pts_rows: list[dict] = []
    timing_rows: list[dict] = []
    timing_raw_rows: list[dict] = []

    rng = random.Random(632026)
    counterfactual_done = False

    for scene, sinfo in splits["scenes"].items():
        sdir = DATA_ROOT / scene
        pb = np.load(sdir / "poses_bounds.npy")
        in_cams = sinfo["input_cameras"]
        test_cam = sinfo["test_camera"]
        pb_in = [pb[c["pb_row"]] for c in in_cams]
        pb_test = pb[test_cam["pb_row"]]

        # ACTUAL calibrated cam00 intrinsics (FIXED BUG from 6B!)
        _, ht, wt, ft = llff_pose_to_opencv_c2w(pb_test)
        test_K_cal_np = normalized_intrinsics_for_center_crop(ht, wt, ft)
        test_K_cal = torch.from_numpy(test_K_cal_np).to(device).unsqueeze(0).unsqueeze(0).expand(1, 4, 3, 3).contiguous()

        for ci, clip in enumerate(sinfo["clips"]):
            fidx = clip["frame_indices"]
            print(f"\n=== {scene} clip {ci} (frames {fidx}) ===", flush=True)

            # Decode input cameras + PTS sync check
            in_imgs_list = []
            pts_by_cam = {}
            for c in in_cams:
                arr, pms = read_frames_with_pts(sdir / f"{c['cam_name']}.mp4", fidx, IMG_SIZE)
                in_imgs_list.append(arr)
                pts_by_cam[c["cam_name"]] = pms
            gt_cam00_np, pts_test = read_frames_with_pts(sdir / "cam00.mp4", fidx, IMG_SIZE)
            pts_by_cam["cam00"] = pts_test
            all_pts = np.array([pts_by_cam[k] for k in sorted(pts_by_cam.keys())], dtype=np.float64)
            pts_spread_ms = float(np.max(np.ptp(all_pts, axis=0)))
            pts_rows.append({"scene": scene, "clip_idx": ci, "frames": str(fidx), "max_cross_cam_pts_spread_ms": round(pts_spread_ms, 4), "pts_cam00": pts_test})

            in_imgs = torch.from_numpy(np.concatenate(in_imgs_list, axis=0)).unsqueeze(0).to(device)
            ts_in = torch.linspace(0, 1, 4, device=device).repeat(4).unsqueeze(0)
            test_ts = torch.linspace(0, 1, 4, device=device).unsqueeze(0)

            # Encode
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            with torch.no_grad():
                enc = model.forward(in_imgs, timestamps=ts_in, num_cameras=4)
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - te0) * 1000.0
            g_gpu = enc.gaussians
            n_total = int(g_gpu.means.shape[1])

            # Align cam00 pose using ONLY 4 input cameras
            pred_in_c2w = enc.camera_pose["extrinsic_c2w"][0, ::4].detach().cpu().numpy()
            test_c2w_np, al = align_cam00_with_diagnostics(pb_in, pred_in_c2w, pb_test)
            pred_K_mean_np = enc.camera_pose["intrinsic"][0, ::4].mean(dim=0).detach().cpu().numpy()
            al.update({
                "scene": scene, "clip_idx": ci, "n_gaussians": n_total, "encode_ms": round(enc_ms, 2),
                "k_cal_fx": round(float(test_K_cal_np[0, 0]), 5), "k_pred_mean_fx": round(float(pred_K_mean_np[0, 0]), 5),
                "k_cal_cx": round(float(test_K_cal_np[0, 2]), 5), "k_cal_cy": round(float(test_K_cal_np[1, 2]), 5),
            })
            align_rows.append(al)

            test_ext = torch.from_numpy(test_c2w_np).to(device).unsqueeze(0).unsqueeze(0).expand(1, 4, 4, 4).contiguous()
            test_K_pred = torch.from_numpy(pred_K_mean_np).to(device).unsqueeze(0).unsqueeze(0).expand(1, 4, 3, 3).contiguous()

            # Counterfactual zero-leakage test (REAL GT vs REPLACED pure-noise GT!)
            if not counterfactual_done:
                def _pipeline_from_inputs(gt_arr_unused):
                    with torch.no_grad():
                        eo = model.forward(in_imgs, timestamps=ts_in, num_cameras=4)
                        pc = eo.camera_pose["extrinsic_c2w"][0, ::4].detach().cpu().numpy()
                        c2w_t, _ = align_cam00_with_diagnostics(pb_in, pc, pb_test)
                        idx_c, _ = select_stratified(eo.gaussians, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
                        pr_c = prune_gaussians(eo.gaussians, idx_c)
                        te_c = torch.from_numpy(c2w_t).to(device).unsqueeze(0).unsqueeze(0).expand(1, 4, 4, 4).contiguous()
                        rgb_c = render_gaussians(decoder, pr_c, te_c, test_K_cal, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu().numpy()
                    return eo.gaussians.means.detach().cpu().numpy(), c2w_t, idx_c.detach().cpu().numpy(), rgb_c

                m1, c1, i1, r1 = _pipeline_from_inputs(gt_cam00_np)
                fake_gt = np.zeros_like(gt_cam00_np)
                m2, c2, i2, r2 = _pipeline_from_inputs(fake_gt)
                gt_real_t = torch.from_numpy(gt_cam00_np)
                gt_fake_t = torch.from_numpy(fake_gt)
                r1_t = torch.from_numpy(r1)
                cf = {
                    "scene": scene, "clip_idx": ci,
                    "gaussians_max_abs_diff": float(np.max(np.abs(m1 - m2))),
                    "sim3_c2w_max_abs_diff": float(np.max(np.abs(c1 - c2))),
                    "prune_indices_exact_equal": bool(np.array_equal(i1, i2)),
                    "rendered_cam00_max_abs_diff": float(np.max(np.abs(r1 - r2))),
                    "score_on_real_gt_psnr": round(compute_psnr(r1_t, gt_real_t), 4),
                    "score_on_zero_gt_psnr": round(compute_psnr(r1_t, gt_fake_t), 4),
                }
                (OUT_DIR / "counterfactual_leakage_test.json").write_text(json.dumps(cf, indent=2), encoding="utf-8")
                print("Counterfactual leak test:", cf, flush=True)
                counterfactual_done = True

            # Move full Gaussians to CPU for isolated timing measurements
            g_full_cpu = move_gaussians(g_gpu, "cpu")
            del enc, g_gpu
            gc.collect()
            torch.cuda.empty_cache()

            # Direct N3DV-measured pure render FPS & isolated peak VRAM (unpruned vs voxel_random_0.02_b0.25 seed 0)
            # Interleaved order, warmup=5, runs=20, CUDA events!
            g_u = move_gaussians(g_full_cpu, "cuda")
            idx0_v, st0_v = select_stratified(g_u, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
            pr0_cpu = move_gaussians(apply_opacity_compensation(prune_gaussians(g_u, idx0_v), st0_v["retention_ratio"], beta=0.25), "cpu")
            del idx0_v, g_u
            gc.collect()
            torch.cuda.empty_cache()

            bench_order = [("unpruned", g_full_cpu), ("voxel_random_0.02_b0.25", pr0_cpu)]
            rng.shuffle(bench_order)
            clip_t = {"scene": scene, "clip_idx": ci, "n_gaussians": n_total}
            for bname, bcpu in bench_order:
                gc.collect()
                torch.cuda.empty_cache()
                bg = move_gaussians(bcpu, "cuda")
                torch.cuda.reset_peak_memory_stats()
                t_r = cuda_event_timer(lambda: render_gaussians(decoder, bg, test_ext, test_K_cal, (IMG_SIZE, IMG_SIZE), test_ts), TIMING_WARMUP, TIMING_RUNS)
                pa = torch.cuda.max_memory_allocated() / (1024 ** 2)
                pr = torch.cuda.max_memory_reserved() / (1024 ** 2)
                del bg
                gc.collect()
                torch.cuda.empty_cache()
                med = float(np.median(t_r))
                p95 = float(np.percentile(t_r, 95))
                fps = 4.0 / (med / 1000.0)
                clip_t[f"{bname}_render_4v_med_ms"] = round(med, 3)
                clip_t[f"{bname}_render_4v_p95_ms"] = round(p95, 3)
                clip_t[f"{bname}_render_fps"] = round(fps, 2)
                clip_t[f"{bname}_peak_alloc_mb"] = round(pa, 2)
                clip_t[f"{bname}_peak_res_mb"] = round(pr, 2)
                for ri, tv in enumerate(t_r):
                    timing_raw_rows.append({"scene": scene, "clip_idx": ci, "method": bname, "run_idx": ri, "render_4v_ms": round(tv, 4), "peak_alloc_mb": round(pa, 2)})

            # Also measure prune & prune+render (no I/O, no alignment)
            g_tmp = move_gaussians(g_full_cpu, "cuda")
            def _p_only():
                ix, sx = select_stratified(g_tmp, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
                return apply_opacity_compensation(prune_gaussians(g_tmp, ix), sx["retention_ratio"], beta=0.25)
            def _p_plus_r():
                p_o = _p_only()
                render_gaussians(decoder, p_o, test_ext, test_K_cal, (IMG_SIZE, IMG_SIZE), test_ts)
            t_p = cuda_event_timer(_p_only, TIMING_WARMUP, TIMING_RUNS)
            t_pr = cuda_event_timer(_p_plus_r, TIMING_WARMUP, TIMING_RUNS)
            del g_tmp, pr0_cpu
            gc.collect()
            torch.cuda.empty_cache()

            p_med = float(np.median(t_p))
            pr_med = float(np.median(t_pr))
            u_ms_fr = clip_t["unpruned_render_4v_med_ms"] / 4.0
            v_ms_fr = clip_t["voxel_random_0.02_b0.25_render_4v_med_ms"] / 4.0
            saved = u_ms_fr - v_ms_fr
            clip_t["prune_med_ms"] = round(p_med, 3)
            clip_t["prune_plus_render_4v_med_ms"] = round(pr_med, 3)
            clip_t["encode_ms_no_io"] = round(enc_ms, 2)
            clip_t["speedup_pct"] = round((clip_t["voxel_random_0.02_b0.25_render_fps"] / clip_t["unpruned_render_fps"] - 1.0) * 100.0, 2)
            clip_t["vram_save_pct"] = round((clip_t["unpruned_peak_alloc_mb"] - clip_t["voxel_random_0.02_b0.25_peak_alloc_mb"]) / clip_t["unpruned_peak_alloc_mb"] * 100.0, 2)
            clip_t["breakeven_frames"] = round(p_med / saved, 2) if saved > 1e-6 else None
            timing_rows.append(clip_t)

            # Quality evaluation using calibrated test_K_cal (MAIN RESULT)
            gt_t = torch.from_numpy(gt_cam00_np)
            dyn_mask, dyn_cov = build_gt_motion_mask(gt_t, num_cameras=1, threshold=0.04)

            g_gpu = move_gaussians(g_full_cpu, "cuda")
            with torch.no_grad():
                u_rgb = render_gaussians(decoder, g_gpu, test_ext, test_K_cal, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
                u_rgb_predK = render_gaussians(decoder, g_gpu, test_ext, test_K_pred, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()

            raw_rows.append({
                "scene": scene, "clip_idx": ci, "method": "unpruned", "seed": 0, "n_kept": n_total,
                "dyn_mask_cov": round(dyn_cov, 5), "k_mode": "cal_cam00",
                "gt_psnr": compute_psnr(u_rgb, gt_t), "gt_psnr_dyn": compute_psnr(u_rgb, gt_t, mask=dyn_mask),
                "gt_ssim": compute_ssim(u_rgb, gt_t), "gt_lpips": lpips_fn(u_rgb, gt_t),
                "fid_psnr": 100.0, "fid_psnr_dyn": 100.0,
            })
            sens_rows.append({
                "scene": scene, "clip_idx": ci, "method": "unpruned", "seed": 0,
                "gt_psnr_calK": compute_psnr(u_rgb, gt_t),
                "gt_psnr_predK": compute_psnr(u_rgb_predK, gt_t),
                "delta_predK_minus_calK": compute_psnr(u_rgb_predK, gt_t) - compute_psnr(u_rgb, gt_t),
            })
            print(f"  UNPRUNED calK GT PSNR={raw_rows[-1]['gt_psnr']:.2f} (predK={sens_rows[-1]['gt_psnr_predK']:.2f}) | FPS u={clip_t['unpruned_render_fps']:.1f} vox={clip_t['voxel_random_0.02_b0.25_render_fps']:.1f} ({clip_t['speedup_pct']:+.1f}%) VRAM {clip_t['vram_save_pct']:+.1f}%", flush=True)

            # Effective opacity (deterministic, once per clip)
            pred_in_ext_full = torch.from_numpy(pred_in_c2w).to(device).repeat_interleave(4, dim=0).unsqueeze(0)
            ie, se = select_keep_indices(g_gpu, "effective_opacity", PRUNE_RATIO, extrinsics_c2w=pred_in_ext_full, timestamps=ts_in, chunk_size=2)
            pr_e = prune_gaussians(g_gpu, ie)
            with torch.no_grad():
                e_rgb = render_gaussians(decoder, pr_e, test_ext, test_K_cal, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
            raw_rows.append({
                "scene": scene, "clip_idx": ci, "method": "effective_opacity", "seed": 0, "n_kept": se["n_kept"],
                "dyn_mask_cov": round(dyn_cov, 5), "k_mode": "cal_cam00",
                "gt_psnr": compute_psnr(e_rgb, gt_t), "gt_psnr_dyn": compute_psnr(e_rgb, gt_t, mask=dyn_mask),
                "gt_ssim": compute_ssim(e_rgb, gt_t), "gt_lpips": lpips_fn(e_rgb, gt_t),
                "fid_psnr": compute_psnr(e_rgb, u_rgb), "fid_psnr_dyn": compute_psnr(e_rgb, u_rgb, mask=dyn_mask),
            })
            del ie, pr_e

            # Full 10 paired seeds 0..9
            for seed in SEEDS:
                ir, sr = select_random_gpu(g_gpu, PRUNE_RATIO, seed=seed)
                iv, sv = select_stratified(g_gpu, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=seed, voxelizer_active=True)
                for mname, idx, st, beta in (
                    ("random_gpu_b0.0", ir, sr, 0.0),
                    ("random_gpu_b0.25", ir, sr, 0.25),
                    ("voxel_random_0.02_b0.0", iv, sv, 0.0),
                    ("voxel_random_0.02_b0.25", iv, sv, 0.25),
                ):
                    pr = prune_gaussians(g_gpu, idx)
                    if beta != 0.0:
                        pr = apply_opacity_compensation(pr, st["retention_ratio"], beta=beta)
                    with torch.no_grad():
                        rgb = render_gaussians(decoder, pr, test_ext, test_K_cal, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
                        if mname == "voxel_random_0.02_b0.25" and seed == 0:
                            rgb_pK = render_gaussians(decoder, pr, test_ext, test_K_pred, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
                            sens_rows.append({
                                "scene": scene, "clip_idx": ci, "method": mname, "seed": 0,
                                "gt_psnr_calK": compute_psnr(rgb, gt_t),
                                "gt_psnr_predK": compute_psnr(rgb_pK, gt_t),
                                "delta_predK_minus_calK": compute_psnr(rgb_pK, gt_t) - compute_psnr(rgb, gt_t),
                            })
                    raw_rows.append({
                        "scene": scene, "clip_idx": ci, "method": mname, "seed": seed, "n_kept": st["n_kept"],
                        "dyn_mask_cov": round(dyn_cov, 5), "k_mode": "cal_cam00",
                        "gt_psnr": compute_psnr(rgb, gt_t), "gt_psnr_dyn": compute_psnr(rgb, gt_t, mask=dyn_mask),
                        "gt_ssim": compute_ssim(rgb, gt_t), "gt_lpips": lpips_fn(rgb, gt_t),
                        "fid_psnr": compute_psnr(rgb, u_rgb), "fid_psnr_dyn": compute_psnr(rgb, u_rgb, mask=dyn_mask),
                    })
                    del pr
                del ir, iv

            del g_gpu, g_full_cpu, in_imgs, u_rgb, u_rgb_predK, gt_t
            gc.collect()
            torch.cuda.empty_cache()

    write_csv(OUT_DIR / "raw_runs.csv", raw_rows)
    write_csv(OUT_DIR / "sensitivity_predK_vs_calK.csv", sens_rows)
    write_csv(OUT_DIR / "alignment_diagnostics.csv", align_rows)
    write_csv(OUT_DIR / "pts_sync_check.csv", pts_rows)
    write_csv(OUT_DIR / "timing_summary_15clips.csv", timing_rows)
    write_csv(OUT_DIR / "timing_raw_runs.csv", timing_raw_rows)
    print("\nPHASE 6C DATA COLLECTION COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
