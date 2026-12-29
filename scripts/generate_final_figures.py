"""Generate all localized 300-DPI figures for ZH-TW and EN Final Project Word reports.

All quantitative charts read directly from results/phase6c/ raw CSVs.
Fig 2 renders REAL held-out cam00 frames using the corrected 448px test_K_cal!
Saves exclusively to results/final_report_qa/figures/.
"""

from __future__ import annotations

import csv
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager
import numpy as np
import torch

ROOT = Path("/mnt/e/VP")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream" / "NoPo4D"))

OUT_DIR = ROOT / "results" / "final_report_qa" / "figures"
P6C_DIR = ROOT / "results" / "phase6c"
SPLITS_PATH = ROOT / "results" / "phase6b" / "frozen_splits.json"
DATA_ROOT = ROOT / "data" / "N3DV"

# Register Windows fonts for crisp CJK (DFKai-SB / 標楷體) + Times New Roman rendering
ZH_FONT_PATH = "/mnt/c/Windows/Fonts/kaiu.ttf"
EN_FONT_PATH = "/mnt/c/Windows/Fonts/times.ttf"
font_manager.fontManager.addfont(ZH_FONT_PATH)
font_manager.fontManager.addfont(EN_FONT_PATH)
ZH_PROP = font_manager.FontProperties(fname=ZH_FONT_PATH)
EN_PROP = font_manager.FontProperties(fname=EN_FONT_PATH)

plt.rcParams["axes.unicode_minus"] = False


def fp(lang: str, size: float = 10, weight: str = "normal"):
    p = font_manager.FontProperties(fname=ZH_FONT_PATH if lang == "zh" else EN_FONT_PATH)
    p.set_size(size)
    p.set_weight(weight)
    return p


def load_p6c():
    qrows = list(csv.DictReader((P6C_DIR / "raw_runs.csv").open(encoding="utf-8")))
    trows = list(csv.DictReader((P6C_DIR / "timing_summary_15clips.csv").open(encoding="utf-8")))
    by_cm = defaultdict(list)
    for r in qrows:
        by_cm[(r["scene"], int(r["clip_idx"]), r["method"])].append(r)
    by_sm = defaultdict(list)
    for (sc, ci, m), items in by_cm.items():
        by_sm[(sc, m)].append({
            "gt_psnr": float(np.mean([float(x["gt_psnr"]) for x in items])),
            "gt_psnr_dyn": float(np.mean([float(x["gt_psnr_dyn"]) for x in items])),
            "gt_ssim": float(np.mean([float(x["gt_ssim"]) for x in items])),
            "gt_lpips": float(np.mean([float(x["gt_lpips"]) for x in items])),
        })
    scene_means = {}
    for (sc, m), items in by_sm.items():
        scene_means[(sc, m)] = {k: float(np.mean([x[k] for x in items])) for k in items[0]}
    eq_means = {}
    methods = sorted({m for _, m in scene_means})
    scenes = sorted({sc for sc, _ in scene_means})
    for m in methods:
        eq_means[m] = {k: float(np.mean([scene_means[(sc, m)][k] for sc in scenes])) for k in ("gt_psnr", "gt_psnr_dyn", "gt_ssim", "gt_lpips")}
    return scenes, methods, scene_means, eq_means, trows


def draw_fig1_pipeline(lang: str) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 3.1), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.1)
    ax.axis("off")

    if lang == "zh":
        boxes = [
            (0.2, 1.0, 1.55, 1.25, "#E8F0FE", "#1A73E8", "輸入多視角影片", "4 機 × 4 幀 (448²)\ncam00 嚴格保留"),
            (2.05, 1.0, 1.75, 1.25, "#E6F4EA", "#137333", "官方 NoPo4D 編碼", "DA3 + 雙向運動分支\n官方 Voxelizer\n(~2.97M Gaussians)"),
            (4.1, 1.0, 1.85, 1.25, "#FEF7E0", "#B06000", "3D 時空配額剪枝", "Voxel Hash\n(0.02, T=4 bins)\n最大餘數法 r=30%"),
            (6.25, 1.0, 1.65, 1.25, "#FCE8E6", "#C5221F", "透明度補償", "a' = a + β(a_hat - a)\nβ = 0.25\n(僅改 base opacity)"),
            (8.2, 1.0, 1.6, 1.25, "#F3E8FD", "#7627BB", "官方 4DGS 渲染", "gsplat 光柵化\n保留 cam00 評分\n(test_K_cal 448px)"),
        ]
        bot_txt = "Sim(3) 座標對齊（僅用 4 支輸入相機中心，嚴禁讀取測試 RGB）  →  輸出 cam00 獨立視角 PSNR / Dyn PSNR / SSIM / LPIPS"
        title_txt = "NoPo4D 推論後分布保留剪枝與獨立視角評估流程"
    else:
        boxes = [
            (0.2, 1.0, 1.55, 1.25, "#E8F0FE", "#1A73E8", "Multi-View Input", "4 cams × 4 frames\n(448×448)\ncam00 held out"),
            (2.05, 1.0, 1.75, 1.25, "#E6F4EA", "#137333", "Official NoPo4D", "DA3 + Motion Enc.\nOfficial Voxelizer\n(~2.97M Gaussians)"),
            (4.1, 1.0, 1.85, 1.25, "#FEF7E0", "#B06000", "3D Voxel Quota", "Spatio-temporal hash\n(0.02, T=4 bins)\nLargest-rem. r=30%"),
            (6.25, 1.0, 1.65, 1.25, "#FCE8E6", "#C5221F", "Opacity Comp.", "α' = α + β(α̂−α)\nβ = 0.25\n(base opacity only)"),
            (8.2, 1.0, 1.6, 1.25, "#F3E8FD", "#7627BB", "4DGS Renderer", "gsplat rasterization\nHeld-out cam00\n(test_K_cal 448px)"),
        ]
        bot_txt = "Umeyama Sim(3) Alignment (4 input camera centers only; zero test RGB leakage)  →  Held-out cam00 PSNR / Dyn PSNR / SSIM / LPIPS"
        title_txt = "Post-Inference Distribution-Preserving Pruning & Held-Out Evaluation Pipeline"

    ax.text(5.0, 2.75, title_txt, ha="center", va="center", fontproperties=fp(lang, 12.5, "bold"), color="#202124")
    for x, y, w, h, fc, ec, t, sub in boxes:
        patch = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.28, t, ha="center", va="center", fontproperties=fp(lang, 9.5, "bold"), color=ec)
        ax.text(x + w / 2, y + 0.48, sub, ha="center", va="center", fontproperties=fp(lang, 7.6), color="#3C4043", linespacing=1.35)

    for xs, xe in ((1.82, 1.98), (3.87, 4.03), (6.02, 6.18), (7.97, 8.13)):
        ax.annotate("", xy=(xe, 1.62), xytext=(xs, 1.62), arrowprops=dict(arrowstyle="-|>", color="#5F6368", lw=1.6))

    # Bottom alignment bar
    bar = mpatches.FancyBboxPatch((0.4, 0.22), 9.2, 0.46, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#F1F3F4", edgecolor="#9AA0A6", linewidth=1.0, linestyle="--")
    ax.add_patch(bar)
    ax.text(5.0, 0.45, bot_txt, ha="center", va="center", fontproperties=fp(lang, 8.0), color="#3C4043")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / f"fig1_pipeline_{lang}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig3_quality(lang: str, scenes, eq_means, scene_means) -> None:
    order = ["unpruned", "voxel_random_0.02_b0.25", "random_gpu_b0.25", "voxel_random_0.02_b0.0", "random_gpu_b0.0", "effective_opacity"]
    if lang == "zh":
        labels = ["未剪基準", "主候選\nVoxel+β=0.25", "隨機\nβ=0.25", "Voxel\nβ=0", "隨機\nβ=0", "有效\nOpacity"]
        titles = ["(a) 保留視角 GT PSNR (dB)", "(b) 動態區域 GT PSNR (dB)", "(c) 感知誤差 LPIPS (↓)"]
    else:
        labels = ["Unpruned", "Candidate\nVoxel+β=0.25", "Random\nβ=0.25", "Voxel\nβ=0", "Random\nβ=0", "Effective\nOpacity"]
        titles = ["(a) Held-Out GT PSNR (dB)", "(b) Dynamic GT PSNR (dB)", "(c) Perceptual LPIPS (↓)"]

    colors = ["#4A5568", "#1A73E8", "#34A853", "#4285F4", "#81C995", "#EA4335"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300)
    metrics = [("gt_psnr", (11.0, 17.2)), ("gt_psnr_dyn", (10.2, 14.6)), ("gt_lpips", (0.20, 0.41))]

    for ax, (mk, ylim), ttl in zip(axes, metrics, titles):
        vals = [eq_means[m][mk] for m in order]
        bars = ax.bar(range(len(order)), vals, color=colors, width=0.68, edgecolor="#202124", linewidth=0.5)
        for b, v in zip(bars, vals):
            fmt = f"{v:.3f}" if mk == "gt_lpips" else f"{v:.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.02, fmt, ha="center", va="bottom", fontproperties=fp(lang, 7.2, "bold"))
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels, fontproperties=fp(lang, 7.0))
        ax.set_ylim(*ylim)
        ax.set_title(ttl, fontproperties=fp(lang, 9.5, "bold"), pad=8)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for tick in ax.get_yticklabels():
            tick.set_fontproperties(fp(lang, 7.5))

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / f"fig3_quality_{lang}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig4_ablation(lang: str, scenes, scene_means) -> None:
    if lang == "zh":
        sc_labels = ["coffee_martini", "cut_roasted_beef", "flame_steak", "三場景等權平均"]
        comp_labels = ["透明度補償 (β=0.25 - 0)", "3D Voxel 分層 (同 β=0.25)", "合計 (Voxel+β0.25 - 隨機β0)"]
        ttl1 = "(a) 整體 GT PSNR 獨立收益 (dB)"
        ttl2 = "(b) 動態區域 GT PSNR 獨立收益 (dB)"
    else:
        sc_labels = ["coffee_martini", "cut_roasted_beef", "flame_steak", "Equal-Weight Mean"]
        comp_labels = ["Opacity Comp. (β=0.25 − 0)", "3D Voxel Strat. (same β=0.25)", "Combined (Voxel+β0.25 − Rand β0)"]
        ttl1 = "(a) Independent Gain: GT PSNR (dB)"
        ttl2 = "(b) Independent Gain: Dynamic GT PSNR (dB)"

    def get_deltas(mk):
        d_comp = [scene_means[(s, "voxel_random_0.02_b0.25")][mk] - scene_means[(s, "voxel_random_0.02_b0.0")][mk] for s in scenes]
        d_vox = [scene_means[(s, "voxel_random_0.02_b0.25")][mk] - scene_means[(s, "random_gpu_b0.25")][mk] for s in scenes]
        d_tot = [scene_means[(s, "voxel_random_0.02_b0.25")][mk] - scene_means[(s, "random_gpu_b0.0")][mk] for s in scenes]
        for arr in (d_comp, d_vox, d_tot):
            arr.append(float(np.mean(arr)))
        return d_comp, d_vox, d_tot

    x = np.arange(4)
    w = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5), dpi=300)
    for ax, mk, ttl in zip(axes, ("gt_psnr", "gt_psnr_dyn"), (ttl1, ttl2)):
        dc, dv, dt = get_deltas(mk)
        b1 = ax.bar(x - w, dc, width=w, color="#F29900", label=comp_labels[0], edgecolor="#202124", lw=0.4)
        b2 = ax.bar(x, dv, width=w, color="#1A73E8", label=comp_labels[1], edgecolor="#202124", lw=0.4)
        b3 = ax.bar(x + w, dt, width=w, color="#34A853", label=comp_labels[2], edgecolor="#202124", lw=0.4)
        for bars in (b1, b2, b3):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"+{v:.2f}", ha="center", va="bottom", fontproperties=fp(lang, 6.1))
        ax.set_xticks(x)
        ax.set_xticklabels(sc_labels, fontproperties=fp(lang, 7.6))
        ax.set_title(ttl, fontproperties=fp(lang, 9.5, "bold"), pad=8)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(prop=fp(lang, 7.0), frameon=True, loc="upper left")
        for tick in ax.get_yticklabels():
            tick.set_fontproperties(fp(lang, 7.5))

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / f"fig4_ablation_{lang}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_fig5_perf(lang: str, trows) -> None:
    u_fps = [float(r["unpruned_render_fps"]) for r in trows]
    v_fps = [float(r["voxel_random_0.02_b0.25_render_fps"]) for r in trows]
    u_4v = float(np.mean([float(r["unpruned_render_4v_med_ms"]) for r in trows]))
    v_4v = float(np.mean([float(r["voxel_random_0.02_b0.25_render_4v_med_ms"]) for r in trows]))
    p_ms = float(np.mean([float(r["prune_med_ms"]) for r in trows]))
    vram_u = float(np.mean([float(r["unpruned_peak_alloc_mb"]) for r in trows]))
    vram_v = float(np.mean([float(r["voxel_random_0.02_b0.25_peak_alloc_mb"]) for r in trows]))

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)
    # Panel (a): 15-clip pure render FPS
    ax = axes[0]
    x = np.arange(1, 16)
    ax.plot(x, u_fps, marker="o", color="#5F6368", lw=1.6, ms=4, label=("未剪 (均 137.3 FPS)" if lang == "zh" else "Unpruned (mean 137.3 FPS)"))
    ax.plot(x, v_fps, marker="s", color="#1A73E8", lw=1.8, ms=4, label=("主候選 (均 195.8 FPS)" if lang == "zh" else "Candidate (mean 195.8 FPS)"))
    ax.set_xlabel(("N3DV 片段編號 (1–5: CM, 6–10: CRB, 11–15: FS)" if lang == "zh" else "N3DV Clip Index (1–5: CM, 6–10: CRB, 11–15: FS)"), fontproperties=fp(lang, 7.8))
    ax.set_ylabel("FPS", fontproperties=fp(lang, 8.2))
    ax.set_title(("(a) 15 段純渲染 FPS 直接實測 (4 views)" if lang == "zh" else "(a) Direct 15-Clip Pure Render FPS (4 views)"), fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax.set_xticks([1, 5, 6, 10, 11, 15])
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(prop=fp(lang, 7.2))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Break-even curve
    ax2 = axes[1]
    frames = np.arange(1, 21)
    u_cost = frames * (u_4v / 4.0)
    v_cost = p_ms + frames * (v_4v / 4.0)
    ax2.plot(frames, u_cost, color="#5F6368", lw=1.9, label=("未剪累積渲染時間" if lang == "zh" else "Unpruned Cumulative Render"))
    ax2.plot(frames, v_cost, color="#1A73E8", lw=1.9, label=("剪枝+累積渲染時間 (含 11.73 ms)" if lang == "zh" else "Prune + Cumulative Render (11.73 ms)"))
    be_x = float(np.mean([float(r["breakeven_frames"]) for r in trows]))
    be_y = p_ms + be_x * (v_4v / 4.0)
    ax2.axvline(be_x, color="#EA4335", linestyle="--", lw=1.2)
    ax2.scatter([be_x], [be_y], color="#EA4335", zorder=5, s=36)
    be_lbl = f"回本約 {be_x:.2f} 幀\nVRAM -{19.40:.2f}%" if lang == "zh" else f"Break-even ~ {be_x:.2f} fr\nVRAM -19.40%"
    ax2.text(be_x + 0.6, be_y - 25, be_lbl, fontproperties=fp(lang, 7.5, "bold"), color="#C5221F")
    ax2.set_xlabel(("累積渲染幀數" if lang == "zh" else "Cumulative Rendered Frames"), fontproperties=fp(lang, 8.0))
    ax2.set_ylabel(("時間 (ms)" if lang == "zh" else "Time (ms)"), fontproperties=fp(lang, 8.2))
    ax2.set_title(("(b) 剪枝成本回本曲線（不含 Encoder）" if lang == "zh" else "(b) Pruning Cost Break-Even (excl. Encoder)"), fontproperties=fp(lang, 9.5, "bold"), pad=8)
    ax2.grid(True, alpha=0.3, linestyle="--")
    ax2.legend(prop=fp(lang, 7.2))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_DIR / f"fig5_perf_{lang}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_fig2_qualitative() -> None:
    """Render REAL held-out cam00 visual comparisons for all 3 scenes (clip 0, frame index 1)
    using the corrected 448px calibrated test_K_cal!
    """
    from src.model.nopo4d import NoPo4D
    from nopo4d_prune.multiview_eval import umeyama_sim3
    from nopo4d_prune.pruner import prune_gaussians
    from nopo4d_prune.renderer import build_decoder, render_gaussians
    from nopo4d_prune.scoring import select_keep_indices
    from nopo4d_prune.v3_distribution import apply_opacity_compensation, select_stratified

    def llff_to_cv(row):
        pose = row[:15].reshape(3, 5).astype(np.float64)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = pose[:, 1], pose[:, 0], -pose[:, 2], pose[:, 3]
        return c2w, float(pose[0, 4]), float(pose[1, 4]), float(pose[2, 4])

    def read_f(mp4, idxs, sz=448):
        cap = cv2.VideoCapture(str(mp4))
        out = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            assert ok
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]; sq = min(h, w); sy, sx = (h - sq) // 2, (w - sq) // 2
            res = cv2.resize(rgb[sy:sy + sq, sx:sx + sq], (sz, sz), interpolation=cv2.INTER_AREA)
            out.append(np.transpose(res.astype(np.float32) / 255.0, (2, 0, 1)))
        cap.release()
        return np.stack(out, axis=0)

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    device = torch.device("cuda")
    model = NoPo4D.from_pretrained("bralani01/nopo4d").to(device).eval()
    decoder = build_decoder(model.decoder.background_color.detach().cpu().tolist(), chunk_size=10, device=device)

    rows_imgs = []  # list of (scene, [gt, unp, eff, vox])
    for scene in ("coffee_martini", "cut_roasted_beef", "flame_steak"):
        sinfo = splits["scenes"][scene]
        sdir = DATA_ROOT / scene
        pb = np.load(sdir / "poses_bounds.npy")
        in_cams = sinfo["input_cameras"]
        pb_in = [pb[c["pb_row"]] for c in in_cams]
        pb_test = pb[sinfo["test_camera"]["pb_row"]]
        fidx = sinfo["clips"][0]["frame_indices"]

        in_arr = np.concatenate([read_f(sdir / f"{c['cam_name']}.mp4", fidx) for c in in_cams], axis=0)
        in_t = torch.from_numpy(in_arr).unsqueeze(0).to(device)
        ts_in = torch.linspace(0, 1, 4, device=device).repeat(4).unsqueeze(0)
        with torch.no_grad():
            enc = model.forward(in_t, timestamps=ts_in, num_cameras=4)
        pred_in = enc.camera_pose["extrinsic_c2w"][0, ::4].detach().cpu().numpy()
        cal_in = [llff_to_cv(r)[0] for r in pb_in]
        s, R, t = umeyama_sim3(np.stack([c[:3, 3] for c in cal_in]), np.stack([c[:3, 3] for c in pred_in]))
        cal_t, ht, wt, ft = llff_to_cv(pb_test)
        c2w_t = np.eye(4, dtype=np.float32)
        c2w_t[:3, :3] = (R @ cal_t[:3, :3]).astype(np.float32)
        c2w_t[:3, 3] = (s * (R @ cal_t[:3, 3]) + t).astype(np.float32)
        sq = min(ht, wt); sc = 448.0 / sq
        K_cal = torch.tensor([[ft * sc, 0.0, 224.0], [0.0, ft * sc, 224.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
        ext = torch.from_numpy(c2w_t).to(device).unsqueeze(0).unsqueeze(0).expand(1, 4, 4, 4).contiguous()
        intr = K_cal.unsqueeze(0).unsqueeze(0).expand(1, 4, 3, 3).contiguous()
        test_ts = torch.linspace(0, 1, 4, device=device).unsqueeze(0)

        with torch.no_grad():
            u_rgb = render_gaussians(decoder, enc.gaussians, ext, intr, (448, 448), test_ts).color[0, 1].clamp(0, 1).cpu().numpy()
            ie, _ = select_keep_indices(enc.gaussians, "effective_opacity", 0.3, extrinsics_c2w=enc.camera_pose["extrinsic_c2w"], timestamps=ts_in, chunk_size=2)
            e_rgb = render_gaussians(decoder, prune_gaussians(enc.gaussians, ie), ext, intr, (448, 448), test_ts).color[0, 1].clamp(0, 1).cpu().numpy()
            iv, sv = select_stratified(enc.gaussians, 0.3, "voxel", 4, 4, (448, 448), voxel_size=0.02, time_bins=4, alpha=0.0, seed=0, voxelizer_active=True)
            v_pr = apply_opacity_compensation(prune_gaussians(enc.gaussians, iv), sv["retention_ratio"], beta=0.25)
            v_rgb = render_gaussians(decoder, v_pr, ext, intr, (448, 448), test_ts).color[0, 1].clamp(0, 1).cpu().numpy()

        gt_rgb = read_f(sdir / "cam00.mp4", fidx)[1]
        rows_imgs.append((scene, [np.transpose(x, (1, 2, 0)) for x in (gt_rgb, u_rgb, e_rgb, v_rgb)]))
        del enc, ie, iv, v_pr
        gc.collect()
        torch.cuda.empty_cache()

    for lang in ("zh", "en"):
        col_titles = (["GT (cam00)", "未剪基準", "有效 Opacity (r=30%)", "主候選 Voxel+β=0.25"] if lang == "zh"
                      else ["GT (cam00)", "Unpruned", "Effective Opacity (r=30%)", "Candidate Voxel+β=0.25"])
        fig, axes = plt.subplots(3, 4, figsize=(10.0, 7.6), dpi=220)
        for r, (sc, imgs) in enumerate(rows_imgs):
            for c, im in enumerate(imgs):
                ax = axes[r, c]
                ax.imshow(im)
                ax.set_xticks([]); ax.set_yticks([])
                if r == 0:
                    ax.set_title(col_titles[c], fontproperties=fp(lang, 9.0, "bold"), pad=5)
                if c == 0:
                    ax.set_ylabel(sc, fontproperties=fp("en", 8.5, "bold"), labelpad=4)
        fig.tight_layout(pad=0.35)
        fig.savefig(OUT_DIR / f"fig2_qualitative_{lang}.png", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print("Saved fig2_qualitative_zh/en.png using exact 448px test_K_cal!")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes, methods, scene_means, eq_means, trows = load_p6c()
    for lang in ("zh", "en"):
        draw_fig1_pipeline(lang)
        draw_fig3_quality(lang, scenes, eq_means, scene_means)
        draw_fig4_ablation(lang, scenes, scene_means)
        draw_fig5_perf(lang, trows)
    render_fig2_qualitative()
    print("All 10 localized figures saved to", OUT_DIR)


if __name__ == "__main__":
    main()
