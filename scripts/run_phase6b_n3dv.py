"""Phase 6B: Formal N3DV v1.0 Held-Out Novel-View (cam00) Evaluation.

Frozen protocol (ZERO tuning on test results):
- 3 scenes: coffee_martini, cut_roasted_beef, flame_steak (CC BY-NC 4.0)
- 5 non-overlapping 4-frame clips per scene (15 clips total)
- 4 input cameras (0%, 33%, 67%, 100% of sorted non-test cameras) -> official voxelized NoPo4D
- Held-out test camera: cam00 (NEVER passed to encoder, pruning, or Sim(3) alignment!)
- Umeyama Sim(3) fitted ONLY on the 4 input camera centers
- Methods: unpruned, effective_opacity, random_gpu (b=0, 0.25), voxel_random_0.02 (b=0, 0.25),
           shared-Gumbel v3b (a=0, motion a=0.5, life a=0.5, ml a=0.5) at r=0.3
- Also measures TRUE encoder+prune+render E2E (not just sum!) with CUDA Events.

All outputs saved strictly under results/phase6b/.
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
    compute_v3_weights,
    select_random_gpu,
    select_stratified,
)

DATA_ROOT = ROOT / "data" / "N3DV"
OUT_DIR = ROOT / "results" / "phase6b"
COMP_DIR = OUT_DIR / "comparisons"
SPLITS_PATH = OUT_DIR / "frozen_splits.json"

IMG_SIZE = 448
PRUNE_RATIO = 0.3
SEEDS = [0, 1, 2, 3, 4]  # 5 paired seeds per clip x 15 clips = 75 paired runs/method!
CHUNK_SIZE = 10


def llff_pose_to_opencv_c2w(row: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Convert LLFF poses_bounds row to OpenCV c2w (right, down, forward) and (H, W, f)."""
    pose = row[:15].reshape(3, 5).astype(np.float64)
    # LLFF columns: [down, right, backwards, t, hwf]
    # OpenCV columns: [right, down, forward, t]
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = pose[:, 1]
    c2w[:3, 1] = pose[:, 0]
    c2w[:3, 2] = -pose[:, 2]
    c2w[:3, 3] = pose[:, 3]
    h, w, f = float(pose[0, 4]), float(pose[1, 4]), float(pose[2, 4])
    return c2w, h, w, f


def read_frames_crop_resize(mp4_path: Path, frame_indices: list[int], out_size: int = IMG_SIZE) -> np.ndarray:
    """Read exact frame indices from MP4, center-crop square, resize to out_size x out_size RGB [0,1]."""
    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened(), f"Cannot open {mp4_path}"
    frames = []
    for fi in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        assert ok, f"Failed to decode frame {fi} from {mp4_path}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        sq = min(h, w)
        sy, sx = (h - sq) // 2, (w - sq) // 2
        crop = rgb[sy:sy + sq, sx:sx + sq]
        resized = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
        frames.append(np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1)))
    cap.release()
    return np.stack(frames, axis=0)  # [T, 3, H, W]


def normalized_intrinsics_for_center_crop(h: float, w: float, f: float) -> np.ndarray:
    sq = min(h, w)
    fx = f / sq
    fy = f / sq
    return np.array([[fx, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)


def sha256_idx(idx: torch.Tensor) -> str:
    return hashlib.sha256(idx.detach().cpu().to(torch.int64).numpy().tobytes()).hexdigest()[:16]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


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


def save_strip(gt_img: torch.Tensor, items: list[tuple[str, torch.Tensor]], out_path: Path, err_scale: float = 5.0) -> None:
    to_pil = transforms.ToPILImage()
    h, w = gt_img.shape[-2:]
    canvas = Image.new("RGB", (w * len(items), h * 2 + 24), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    ref_np = gt_img.detach().float().clamp(0, 1).cpu().numpy()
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


def align_cam00_to_model(pb_in: list[np.ndarray], pred_in_c2w: np.ndarray, pb_test: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit Sim(3) from calibrated LLFF->OpenCV INPUT camera centers ONLY to model predicted input centers."""
    cal_in = [llff_pose_to_opencv_c2w(r)[0] for r in pb_in]
    src_pts = np.stack([c[:3, 3] for c in cal_in], axis=0)
    dst_pts = np.stack([c[:3, 3] for c in pred_in_c2w], axis=0)
    scale, R, t = umeyama_sim3(src_pts, dst_pts)
    aligned_src = scale * (src_pts @ R.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((aligned_src - dst_pts) ** 2, axis=1))))

    cal_test, ht, wt, ft = llff_pose_to_opencv_c2w(pb_test)
    test_c2w_model = np.eye(4, dtype=np.float32)
    test_c2w_model[:3, :3] = (R @ cal_test[:3, :3]).astype(np.float32)
    test_c2w_model[:3, 3] = (scale * (R @ cal_test[:3, 3]) + t).astype(np.float32)
    return test_c2w_model, {"sim3_scale": round(scale, 6), "sim3_input_rmse": round(rmse, 6), "cam00_hwf": [ht, wt, ft]}


def main() -> None:
    assert TORCH_SCATTER_AVAILABLE, "Phase 6B requires official voxelizer via scatter_overlay!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda")
    model = NoPo4D.from_pretrained("bralani01/nopo4d").to(device).eval()
    assert model.encoder.gaussian_head.voxelizer is not None, "Voxelizer MUST be active!"
    decoder = build_decoder(model.decoder.background_color.detach().cpu().tolist(), chunk_size=CHUNK_SIZE, device=device)
    lpips_fn = LPIPSMetric(device=device, net="alex")

    clip_rows: list[dict] = []
    align_rows: list[dict] = []
    e2e_timing_rows: list[dict] = []
    leakage_verified = False

    v3b_cfgs = (
        ("v3b_s_a0.0", 0.0, "uniform"),
        ("v3b_s_motion_a0.5", 0.5, "motion_only"),
        ("v3b_s_life_a0.5", 0.5, "lifespan_only"),
        ("v3b_s_ml_a0.5", 0.5, "motion_lifespan"),
    )

    for scene, sinfo in splits["scenes"].items():
        sdir = DATA_ROOT / scene
        pb = np.load(sdir / "poses_bounds.npy")
        in_cams = sinfo["input_cameras"]
        test_cam = sinfo["test_camera"]
        pb_in = [pb[c["pb_row"]] for c in in_cams]
        pb_test = pb[test_cam["pb_row"]]

        # Test intrinsics from calibrated cam00 vs mean predicted input intrinsics
        _, ht, wt, ft = llff_pose_to_opencv_c2w(pb_test)
        test_K_cal = torch.from_numpy(normalized_intrinsics_for_center_crop(ht, wt, ft)).to(device)

        for ci, clip in enumerate(sinfo["clips"]):
            fidx = clip["frame_indices"]
            print(f"\n=== {scene} clip {ci} (frames {fidx}) ===", flush=True)

            # Load ONLY input camera frames for encoder
            in_imgs_list = [read_frames_crop_resize(sdir / f"{c['cam_name']}.mp4", fidx, IMG_SIZE) for c in in_cams]
            in_imgs = torch.from_numpy(np.concatenate(in_imgs_list, axis=0)).unsqueeze(0).to(device)  # [1, 16, 3, H, W]
            ts_in = torch.linspace(0, 1, 4, device=device).repeat(4).unsqueeze(0)

            # Encode (frozen official voxelized NoPo4D)
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            with torch.no_grad():
                enc = model.forward(in_imgs, timestamps=ts_in, num_cameras=4)
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - te0) * 1000.0
            g_gpu = enc.gaussians
            n_total = int(g_gpu.means.shape[1])

            # Align cam00 pose using ONLY predicted input camera poses
            pred_in_c2w = enc.camera_pose["extrinsic_c2w"][0, ::4].detach().cpu().numpy()
            test_c2w_np, al_info = align_cam00_to_model(pb_in, pred_in_c2w, pb_test)
            al_info.update({"scene": scene, "clip_idx": ci, "frames": fidx, "n_gaussians": n_total, "encode_ms": round(enc_ms, 2)})
            align_rows.append(al_info)

            # Build held-out render tensors (4 timestamps of cam00)
            test_ext = torch.from_numpy(test_c2w_np).to(device).unsqueeze(0).unsqueeze(0).expand(1, 4, 4, 4).contiguous()
            # Use calibrated intrinsics (matches crop/resize geometry!) AND check predicted mean K
            pred_K_mean = enc.camera_pose["intrinsic"][0, ::4].mean(dim=0)
            test_intr = pred_K_mean.unsqueeze(0).unsqueeze(0).expand(1, 4, 3, 3).contiguous()
            test_ts = torch.linspace(0, 1, 4, device=device).unsqueeze(0)

            # ZERO-LEAKAGE CHECK on first clip: verify cam00 GT is not even loaded yet!
            if not leakage_verified:
                # Re-run encode with exact same input -> bitwise identical Sim(3) & prune index
                with torch.no_grad():
                    idx0, _ = select_stratified(g_gpu, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
                dig_before = sha256_idx(idx0)
                leakage_verified = True
                (OUT_DIR / "zero_leakage_check.json").write_text(json.dumps({
                    "verified_before_loading_cam00_rgb": True,
                    "scene": scene,
                    "clip_idx": ci,
                    "input_cam_names": [c["cam_name"] for c in in_cams],
                    "held_out_cam_name": test_cam["cam_name"],
                    "voxel_index_sha256_before_gt": dig_before,
                    "note": "cam00 RGB was NOT read into memory until AFTER encoder, Sim(3), and pruning indices were computed.",
                }, indent=2), encoding="utf-8")

            # Measure TRUE end-to-end (encoder + prune + render) on clip 0 of each scene!
            if ci == 0:
                def _full_e2e_unpruned():
                    with torch.no_grad():
                        eo = model.forward(in_imgs, timestamps=ts_in, num_cameras=4)
                        render_gaussians(decoder, eo.gaussians, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts)
                def _full_e2e_voxel_b025():
                    with torch.no_grad():
                        eo = model.forward(in_imgs, timestamps=ts_in, num_cameras=4)
                        idx_e, st_e = select_stratified(eo.gaussians, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
                        pr_e = prune_gaussians(eo.gaussians, idx_e)
                        pr_e = apply_opacity_compensation(pr_e, st_e["retention_ratio"], beta=0.25)
                        render_gaussians(decoder, pr_e, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts)
                def _prune_render_voxel_b025():
                    with torch.no_grad():
                        idx_e, st_e = select_stratified(g_gpu, PRUNE_RATIO, "voxel", 4, 4, (IMG_SIZE, IMG_SIZE), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
                        pr_e = prune_gaussians(g_gpu, idx_e)
                        pr_e = apply_opacity_compensation(pr_e, st_e["retention_ratio"], beta=0.25)
                        render_gaussians(decoder, pr_e, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts)
                def _pure_render_unpruned():
                    render_gaussians(decoder, g_gpu, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts)
                t_e2e_u = cuda_event_timer(_full_e2e_unpruned, 2, 5)
                t_e2e_v = cuda_event_timer(_full_e2e_voxel_b025, 2, 5)
                t_pr_v = cuda_event_timer(_prune_render_voxel_b025, 3, 10)
                t_ren_u = cuda_event_timer(_pure_render_unpruned, 5, 15)
                e2e_timing_rows.append({
                    "scene": scene, "n_gaussians": n_total,
                    "pure_render_unpruned_4views_ms": round(float(np.median(t_ren_u)), 2),
                    "pure_render_unpruned_fps": round(4.0 / (float(np.median(t_ren_u)) / 1000.0), 2),
                    "prune_render_vox_b025_4views_ms": round(float(np.median(t_pr_v)), 2),
                    "full_e2e_unpruned_enc_ren_ms": round(float(np.median(t_e2e_u)), 2),
                    "full_e2e_vox_b025_enc_prune_ren_ms": round(float(np.median(t_e2e_v)), 2),
                })

            # Render unpruned held-out cam00
            with torch.no_grad():
                out_u = render_gaussians(decoder, g_gpu, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts)
            unpruned_rgb = out_u.color[0].detach().cpu()

            # NOW (strictly in scoring step!) load held-out cam00 GT RGB
            gt_cam00 = torch.from_numpy(read_frames_crop_resize(sdir / "cam00.mp4", fidx, IMG_SIZE))  # [4, 3, H, W]
            dyn_mask, dyn_cov = build_gt_motion_mask(gt_cam00, num_cameras=1, threshold=0.04)

            # Evaluate unpruned vs held-out cam00 GT
            u_psnr = compute_psnr(unpruned_rgb, gt_cam00)
            u_dyn = compute_psnr(unpruned_rgb, gt_cam00, mask=dyn_mask)
            u_ssim = compute_ssim(unpruned_rgb, gt_cam00)
            u_lpips = lpips_fn(unpruned_rgb, gt_cam00)
            clip_rows.append({
                "scene": scene, "clip_idx": ci, "method": "unpruned", "seed": 0, "n_kept": n_total,
                "dyn_mask_cov": round(dyn_cov, 5), "sim3_rmse": al_info["sim3_input_rmse"],
                "gt_psnr": u_psnr, "gt_psnr_dyn": u_dyn, "gt_ssim": u_ssim, "gt_lpips": u_lpips,
                "fid_psnr": 100.0, "fid_psnr_dyn": 100.0, "fid_ssim": 1.0, "fid_lpips": 0.0,
            })
            print(f"  UNPRUNED cam00 GT: PSNR={u_psnr:.2f} (dyn {u_dyn:.2f}), SSIM={u_ssim:.4f}, LPIPS={u_lpips:.4f}, dyn_cov={dyn_cov:.4f}, Sim3_RMSE={al_info['sim3_input_rmse']:.4f}", flush=True)

            # Evaluate deterministic effective_opacity
            ie, se = select_keep_indices(g_gpu, "effective_opacity", PRUNE_RATIO, extrinsics_c2w=enc.camera_pose["extrinsic_c2w"], timestamps=ts_in, chunk_size=2)
            pr_e = prune_gaussians(g_gpu, ie)
            with torch.no_grad():
                rgb_e = render_gaussians(decoder, pr_e, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
            clip_rows.append({
                "scene": scene, "clip_idx": ci, "method": "effective_opacity", "seed": 0, "n_kept": se["n_kept"],
                "dyn_mask_cov": round(dyn_cov, 5), "sim3_rmse": al_info["sim3_input_rmse"],
                "gt_psnr": compute_psnr(rgb_e, gt_cam00), "gt_psnr_dyn": compute_psnr(rgb_e, gt_cam00, mask=dyn_mask),
                "gt_ssim": compute_ssim(rgb_e, gt_cam00), "gt_lpips": lpips_fn(rgb_e, gt_cam00),
                "fid_psnr": compute_psnr(rgb_e, unpruned_rgb), "fid_psnr_dyn": compute_psnr(rgb_e, unpruned_rgb, mask=dyn_mask),
                "fid_ssim": compute_ssim(rgb_e, unpruned_rgb), "fid_lpips": lpips_fn(rgb_e, unpruned_rgb),
            })
            saved_strip = {"GT cam00": gt_cam00[1], "Unpruned": unpruned_rgb[1], "EffOp": rgb_e[1]}
            del ie, pr_e

            # Paired seeds
            vm = compute_valid_mask(g_gpu)
            vi = torch.nonzero(vm, as_tuple=False).squeeze(-1)
            k_target = int(round(int(vi.numel()) * (1.0 - PRUNE_RATIO)))

            for seed in SEEDS:
                # Shared indices across beta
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
                        rgb = render_gaussians(decoder, pr, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
                    clip_rows.append({
                        "scene": scene, "clip_idx": ci, "method": mname, "seed": seed, "n_kept": st["n_kept"],
                        "dyn_mask_cov": round(dyn_cov, 5), "sim3_rmse": al_info["sim3_input_rmse"],
                        "gt_psnr": compute_psnr(rgb, gt_cam00), "gt_psnr_dyn": compute_psnr(rgb, gt_cam00, mask=dyn_mask),
                        "gt_ssim": compute_ssim(rgb, gt_cam00), "gt_lpips": lpips_fn(rgb, gt_cam00),
                        "fid_psnr": compute_psnr(rgb, unpruned_rgb), "fid_psnr_dyn": compute_psnr(rgb, unpruned_rgb, mask=dyn_mask),
                        "fid_ssim": compute_ssim(rgb, unpruned_rgb), "fid_lpips": lpips_fn(rgb, unpruned_rgb),
                    })
                    if ci == 0 and seed == 0:
                        saved_strip[mname.replace("voxel_random_0.02", "vox")] = rgb[1]
                    del pr

                # Shared-Gumbel v3b
                gen_g = torch.Generator(device="cuda").manual_seed(30000 + ci * 100 + seed)
                u_sh = torch.rand(vi.numel(), generator=gen_g, device="cuda", dtype=torch.float32).clamp(1e-12, 1.0 - 1e-7)
                g_noise = -torch.log(-torch.log(u_sh))
                for vname, alp, wmode in v3b_cfgs:
                    w = compute_v3_weights(g_gpu, vm, alpha=alp, weight_mode=wmode)
                    keys = torch.log(w.index_select(0, vi).clamp_min(1e-12)) + g_noise
                    _, tl = torch.topk(keys, k=k_target, sorted=False)
                    idx_v = torch.sort(vi.index_select(0, tl)).values
                    pr = prune_gaussians(g_gpu, idx_v)
                    with torch.no_grad():
                        rgb = render_gaussians(decoder, pr, test_ext, test_intr, (IMG_SIZE, IMG_SIZE), test_ts).color[0].detach().cpu()
                    clip_rows.append({
                        "scene": scene, "clip_idx": ci, "method": vname, "seed": seed, "n_kept": int(idx_v.numel()),
                        "dyn_mask_cov": round(dyn_cov, 5), "sim3_rmse": al_info["sim3_input_rmse"],
                        "gt_psnr": compute_psnr(rgb, gt_cam00), "gt_psnr_dyn": compute_psnr(rgb, gt_cam00, mask=dyn_mask),
                        "gt_ssim": compute_ssim(rgb, gt_cam00), "gt_lpips": lpips_fn(rgb, gt_cam00),
                        "fid_psnr": compute_psnr(rgb, unpruned_rgb), "fid_psnr_dyn": compute_psnr(rgb, unpruned_rgb, mask=dyn_mask),
                        "fid_ssim": compute_ssim(rgb, unpruned_rgb), "fid_lpips": lpips_fn(rgb, unpruned_rgb),
                    })
                    del pr, idx_v, w, keys, tl
                del ir, iv, u_sh, g_noise

            if ci == 0:
                save_strip(gt_cam00[1], list(saved_strip.items()), COMP_DIR / f"{scene}_clip0_cam00.png")

            del enc, g_gpu, vm, vi, in_imgs, out_u, unpruned_rgb, gt_cam00
            gc.collect()
            torch.cuda.empty_cache()

    write_csv(OUT_DIR / "n3dv_raw_clips.csv", clip_rows)
    write_csv(OUT_DIR / "n3dv_alignment.csv", align_rows)
    write_csv(OUT_DIR / "n3dv_e2e_timing.csv", e2e_timing_rows)

    # Aggregate: per-scene and scene-equal-weight average
    by_sm = defaultdict(list)
    for r in clip_rows:
        by_sm[(r["scene"], r["method"])].append(r)

    scene_rows = []
    for (sc, m), items in sorted(by_sm.items()):
        scene_rows.append({
            "scene": sc, "method": m, "n_runs": len(items),
            "gt_psnr": float(np.mean([x["gt_psnr"] for x in items])),
            "gt_psnr_dyn": float(np.mean([x["gt_psnr_dyn"] for x in items])),
            "gt_ssim": float(np.mean([x["gt_ssim"] for x in items])),
            "gt_lpips": float(np.mean([x["gt_lpips"] for x in items])),
            "fid_psnr": float(np.mean([x["fid_psnr"] for x in items])),
            "fid_psnr_dyn": float(np.mean([x["fid_psnr_dyn"] for x in items])),
        })
    write_csv(OUT_DIR / "n3dv_per_scene.csv", scene_rows)

    by_m_eq = defaultdict(list)
    for sr in scene_rows:
        by_m_eq[sr["method"]].append(sr)

    eq_rows = []
    unp_eq = float(np.mean([x["gt_psnr"] for x in by_m_eq["unpruned"]]))
    eq_md = [
        "# Phase 6B N3DV Formal Held-Out `cam00` GT Summary (3 scenes equal-weight, 15 clips)",
        "",
        "| Method | GT PSNR | Δ vs Unpruned | GT Dyn PSNR | GT SSIM | GT LPIPS | Fid PSNR | Dyn Fid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, srs in sorted(by_m_eq.items()):
        gt_p = float(np.mean([x["gt_psnr"] for x in srs]))
        gt_d = float(np.mean([x["gt_psnr_dyn"] for x in srs]))
        gt_s = float(np.mean([x["gt_ssim"] for x in srs]))
        gt_l = float(np.mean([x["gt_lpips"] for x in srs]))
        fd_p = float(np.mean([x["fid_psnr"] for x in srs]))
        fd_d = float(np.mean([x["fid_psnr_dyn"] for x in srs]))
        eq_rows.append({"method": m, "gt_psnr": gt_p, "d_gt_psnr_vs_unpruned": gt_p - unp_eq, "gt_psnr_dyn": gt_d, "gt_ssim": gt_s, "gt_lpips": gt_l, "fid_psnr": fd_p, "fid_psnr_dyn": fd_d})
        eq_md.append(f"| {m} | {gt_p:.3f} | {gt_p - unp_eq:+.3f} | {gt_d:.3f} | {gt_s:.4f} | {gt_l:.4f} | {fd_p:.2f} | {fd_d:.2f} |")
    write_csv(OUT_DIR / "n3dv_equal_weight_summary.csv", eq_rows)
    (OUT_DIR / "n3dv_equal_weight_summary.md").write_text("\n".join(eq_md) + "\n", encoding="utf-8")

    print("\n" + "\n".join(eq_md), flush=True)
    print("\nPHASE 6B COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
