# Phase 6 Report｜官方 Voxelized 模型驗證與獨立視角評估準備

- **專案根目錄**：`E:\VP` (`/mnt/e/VP`)
- **所有新產出**：`results/phase6/`（舊結果全數保留，`upstream/NoPo4D` 未修改，原環境 `~/venvs/nopo4d` 未變動）
- **官方 Voxelized 環境**：隔離 overlay `~/venvs/scatter_overlay`（`torch-scatter 2.1.2+pt211cu128`），RTX 5090 `sm_120` 實跑通過。
- **單元測試**：`pytest` 全套件 **54/54 通過**（`test_pruning.py` 33 + `test_v3_distribution.py` 13 + `test_phase5_review.py` 5 + `test_phase6_pipeline.py` 3）。
- **正式驗收狀態**：**尚未通過正式驗收**（缺獨立多場景保留視角 GT 資料集；**不得以多個種子替代多個場景**）。

---

## 1. Phase 5.4 同 β 配對重算（`results/phase6/recompute_phase54/`）

修正原 `paired_vs_random_gpu` 以 `β=0` 為共同參照的問題，重算真正**同 β 配對（10 seeds，Fallback 快取 `N=3,211,264`）**：

| 配對比較 (A − B) | ΔFid PSNR [95% CI] (勝數) | ΔDyn Fid [95% CI] (勝數) | ΔRec PSNR [95% CI] (勝數) | ΔDyn Rec [95% CI] (勝數) |
|---|---|---|---|---|
| `voxel_random_0.02_b0.0 − random_gpu_b0.0` | +0.389 [+0.349, +0.429] (10/10) | +0.193 [+0.014, +0.372] (7/10) | +0.052 [+0.046, +0.058] (10/10) | +0.022 [-0.015, +0.059] (7/10) |
| **`voxel_random_0.02_b0.25 − random_gpu_b0.25`** | **+0.440 [+0.396, +0.484] (10/10)** | +0.215 [-0.022, +0.452] (6/10) | **+0.048 [+0.042, +0.054] (10/10)** | **+0.017 [-0.021, +0.055] (7/10)** |
| `voxel_random_0.02_b0.5 − random_gpu_b0.5` | +0.481 [+0.434, +0.527] (10/10) | +0.215 [-0.067, +0.498] (6/10) | +0.045 [+0.038, +0.051] (10/10) | +0.013 [-0.026, +0.053] (7/10) |
| `voxel_random_0.02_b1.0 − random_gpu_b1.0` | +0.514 [+0.467, +0.562] (10/10) | +0.155 [-0.123, +0.432] (4/10) | +0.038 [+0.032, +0.045] (10/10) | +0.008 [-0.034, +0.051] (7/10) |
| `v3b_s_life_a0.5 − v3b_s_a0.0` (共用 Gumbel) | +0.051 [+0.039, +0.063] (10/10) | +1.897 [+1.806, +1.988] (10/10) | -0.026 [-0.028, -0.025] (0/10) | -0.072 [-0.081, -0.063] (0/10) |
| `v3b_s_motion_a0.5 − v3b_s_a0.0` (共用 Gumbel) | -0.038 [-0.046, -0.031] (0/10) | +1.708 [+1.601, +1.815] (10/10) | -0.040 [-0.041, -0.039] (0/10) | -0.128 [-0.137, -0.119] (0/10) |
| `v3b_s_life_a0.5 − v3b_s_motion_a0.5` | +0.090 [+0.076, +0.103] (10/10) | +0.189 [+0.114, +0.264] (9/10) | +0.014 [+0.013, +0.015] (10/10) | +0.056 [+0.049, +0.063] (10/10) |

核對結果與第二輪審查完全一致（`ΔFid = +0.440 dB`、`ΔDyn Rec = +0.017 dB`）。

---

## 2. 官方 Voxelized 模型實測（`N = 2,969,174`，`voxelizer_active = True`）

- 獨立快取：`cache/official_example_voxelized_encoded.pt`（`464.4 MB`，無 padding，`80,732` voxels at `voxel_size=0.02, time_bins=4`）。
- 防呆驗證：`v3a_tile16`（2D 像素分層）在 `voxelizer_active=True` 時正確被拒絕；`voxel_random_0.02`（3D voxel 分層）正確允許執行。
- **10-Seed 區塊穿插基準（`r=0.3`，`results/phase6/voxelized_summary.md`）**：

| 方法 | Prune ms | Render ms | 實測 Prune+Render ms | FPS (Δ vs 同區塊) | VRAM Save | BE fr | Fid PSNR (±std) | Dyn Fid | WhiteHole | Rec PSNR | Dyn Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `effective_opacity` | 17.27 | 59.34 | 76.76 | 269.6 (+50.7%) | 29.30% | 9.18 | 14.048±0.000 | 19.165 | 4.311% | 13.937 | 17.425 |
| `random_gpu_b0.0` | 5.87 | 61.33 | 67.27 | 260.9 (+45.8%) | 29.01% | 3.35 | 35.768±0.038 | 30.650 | 0.000% | 27.731 | 21.927 |
| `random_gpu_b0.25` | 6.39 | 61.91 | 68.38 | 258.6 (+44.5%) | 28.99% | 3.73 | 36.611±0.041 | 32.026 | 0.000% | 27.700 | 21.782 |
| `voxel_random_0.02_b0.0` | 8.61 | 61.43 | 70.13 | 260.5 (+45.6%) | 29.01% | 4.92 | 36.114±0.021 | 30.695 | 0.000% | 27.785 | 21.946 |
| **`voxel_random_0.02_b0.25`** | 8.94 | 61.43 | **70.57** | **260.4 (+45.6%)** | **28.99%** | **5.11** | **37.008±0.026** | **32.080** | **0.000%** | **27.750** | **21.799** |
| `v3b_s_a0.0` | 5.81 | 61.31 | 67.42 | 261.0 (+45.9%) | 29.01% | 3.31 | 35.790±0.039 | 30.597 | 0.000% | 27.736 | 21.938 |
| `v3b_s_motion_a0.5` | 6.59 | 61.45 | 68.33 | 260.4 (+45.5%) | 29.02% | 3.77 | 35.780±0.034 | 32.452 | 0.000% | 27.697 | 21.823 |
| `v3b_s_life_a0.5` | 6.56 | 62.36 | 69.09 | 257.2 (+43.7%) | 29.02% | 3.96 | 35.780±0.037 | 32.565 | 0.000% | 27.702 | 21.885 |
| `v3b_s_ml_a0.5` | 7.38 | 61.72 | 69.37 | 259.3 (+44.9%) | 29.02% | 4.28 | 35.807±0.034 | 32.534 | 0.000% | 27.700 | 21.822 |

> 含 encoder 之端到端時間另列（不與純 prune+render 混用）：官方 voxelized `encode_s = 1.9266 s`（`1,926.6 ms`），故 `voxel_random_0.02_b0.25` 含 encoder 估算端到端約 `1,997 ms`（實測 `prune+render` 僅 `70.57 ms`）。

### 官方 Voxelized 下的獨立收益拆解（`voxelized_paired.md`）
- **3D Voxel 分層獨立收益（同 β）**：
  - `β=0.0`：`ΔFid = +0.346 [+0.312, +0.381] (10/10)`、`ΔRec = +0.054 [+0.047, +0.061] (10/10)`
  - `β=0.25`：`ΔFid = +0.397 [+0.358, +0.436] (10/10)`、`ΔRec = +0.050 [+0.042, +0.057] (10/10)`
- **透明度補償獨立收益與代價（同索引）**：
  - `voxel_random_0.02` (`β=0.25 − 0.0`)：`ΔFid = +0.894 (10/10)`、`ΔDyn Fid = +1.385 (10/10)`、`ΔRec = −0.035 (0/10)`、**`ΔDyn Rec = −0.147 (0/10)`**
  - `random_gpu` (`β=0.25 − 0.0`)：`ΔFid = +0.843 (10/10)`、`ΔDyn Fid = +1.376 (10/10)`、`ΔRec = −0.031 (0/10)`、**`ΔDyn Rec = −0.144 (0/10)`**
- **V3-B 共用 Gumbel**：`v3b_s_life_a0.5` 再度在 `ΔDyn Fid (+0.113, 9/10)`、`ΔRec (+0.005, 9/10)`、`ΔDyn Rec (+0.062, 10/10)` 勝過 `v3b_s_motion_a0.5`。
- **對比 `effective_opacity`**：`voxel_random_0.02_b0.25` 全面領先 **`+22.960 dB` Fid / `+12.915 dB` Dyn Fid / `+13.813 dB` Rec**。

---

## 3. 目標區分：開發目標 vs 正式驗收目標

- **開發探索目標（單場景 `assets/examples`）**：官方 voxelized 下 `voxel_random_0.02_b0.25` 已達 `Fid 37.008 ≥ 37`、`Dyn Fid 32.080 ≥ 31.5`、`Rec 27.750 ≥ 27.65`、`FPS 260.4 ≥ 205`、`VRAM −28.99% ≥ 27%`，僅 `Dyn Rec 21.799` 略低於 `21.86`（`−0.061 dB`）。
- **正式驗收目標（`PROJECT.md`）**：剪掉 30%、純渲染 FPS ≥+20%（實測 +45.6%）、峰值顯存 ≥−15%（實測 −28.99%）、**新視角 GT PSNR 損失 ≤ 0.3 dB（至少 3 個未調參場景）→ ⚠️ 未驗證**。

---

## 4. 留一相機管線測試 & 外部資料集取得建議

- **留一相機測試（`results/phase6/loco_pipeline_test.json`）**：以 `cam0, cam1, cam2`（12 views）送入官方 voxelized encoder（`cam3` 嚴格隔離，`assert_no_test_leakage` 通過），成功輸出 `2,299,779` Gaussians。
- **本機空間**：WSL `/` 剩 `926 GB`、`E:\` 剩 `937 GB`，目前專案內**無** N3DV / DyNeRF / Ego-Exo4D 等同步多視角資料。
- **正式驗證建議來源（待使用者同意後下載）**：
  1. **N3DV / Neural 3D Video (DyNeRF)**：官方 repo https://github.com/facebookresearch/Neural_3D_Video （免費研究授權，約 20~40 GB 全量；可僅取 3 場景子集如 `coffee_martini`, `flame_salmon`, `cook_spinach` 的短片段，固定 `4` 輸入相機 + `1~2` 保留測試相機，先透過 Umeyama Sim(3) 以輸入相機中心對齊後再評分）。
  2. **Ego-Exo4D**（NoPo4D 原論文訓練／驗證資料集）：需申請授權（https://ego-exo4d-data.org/ ），僅需少量 exo 多相機同步片段（參考 `upstream/NoPo4D/scripts/dataset/README.md`）。

---

## 5. 可重現命令

```bash
source /mnt/e/VP/scripts/env.sh
python /mnt/e/VP/scripts/recompute_phase54_same_beta.py
pytest -v /mnt/e/VP/tests/test_pruning.py /mnt/e/VP/tests/test_v3_distribution.py /mnt/e/VP/tests/test_phase5_review.py /mnt/e/VP/tests/test_phase6_pipeline.py
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python /mnt/e/VP/scripts/run_official_baseline.py --output_dir /mnt/e/VP/results/phase6/official_voxelized_baseline --cache_path /mnt/e/VP/cache/official_example_voxelized_encoded.pt --save_cache --tag official_voxelized_scatter_overlay
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python -u /mnt/e/VP/scripts/run_phase6_voxelized.py
```
