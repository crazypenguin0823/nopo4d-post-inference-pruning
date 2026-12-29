# Phase 5.4 Review & Verification Report

- **專案根目錄**：`E:\VP` (`/mnt/e/VP`)
- **所有新產出**：`results/phase5_review/`（舊結果全數保留未覆寫；`upstream/NoPo4D` 未修改）
- **測試**：`pytest tests/test_pruning.py tests/test_v3_distribution.py tests/test_phase5_review.py` → **51/51 通過** (`11.56s`)
- **重要聲明**：本報告仍僅使用單場景開發集 `assets/examples`（未 voxelized 快取，`N = 3,211,264`），**無獨立新視角 GT，亦未驗證跨場景泛化**。

---

## 1. 可重現性修正與驗證結果

1. **`threshold_001` Bug 修復**：原 `scoring.py` 在 `prune_ratio == 0.0` 時提前返回全部索引，導致 Stage 4 `summary.md` 誤記 `100.00%`（`REPORT.md` 原序列化解釋已更正）。修復後直接重算驗證：
   - `threshold_001` 保留 **`3,200,252 / 3,211,264`（`99.6571%`）**，`exact_match = True`（`results/phase5_review/threshold_001_retest.json`）。
   - `Fid PSNR = 54.32 dB`、`Dyn Fid = 61.75 dB`、`Rec PSNR = 27.50 dB`、`166.0 FPS`、`7,183.7 MB`。
2. **舊 `full10` 漏測補零更正表**：已另存 `results/phase5_review/corrected_old_full10_timing.csv/.md`，明列原計時僅 `n_timed_seeds = 2`（`s ∈ {0, 1}`），其餘 8 個 seed 改標 `NA`。Phase 5.4 新增回歸測試 `test_na_safe_mean_ignores_untimed_rows` 確保漏測不縮小平均。
3. **區塊穿插基準（控制時脈／溫度飄移）**：10 個 seed block 前後各測一次 unpruned（共 20 次），全數落在 **`164.6 ~ 165.7 FPS`**（塊內起迄差 `< 2.2 FPS`，塊間變異 `< 0.7%`），**不再引用單次 107.2 FPS 宣稱翻倍**。
4. **索引與分組驗證**：
   - `voxel_random_0.02`：`voxel_size=0.02`, `time_bins=4`, `80,753` 個 voxels，每組點數 min=`1`, p50=`16`, p95=`159`, max=`652`（`voxel_grouping_verification.json`）。
   - Part A 每個 `(sampler, seed)` 跨 `β ∈ {0, 0.25, 0.5, 1}` **共用完全相同的索引**，SHA-256 摘要記錄於 `index_digests.csv`。

---

## 2. 完整 10-Seed 配對補測結果（`r=0.3`，`results/phase5_review/summary.md`）

| 方法 | Prune ms | FPS (Δ vs 同區塊) | VRAM Save | Breakeven fr | Fid PSNR (±std) | Dyn Fid | Rec PSNR | Dyn Rec | ALL 6 PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `random_gpu_b0.0` | 6.37 | 239.1 (+44.7%) | 28.98% | 3.41 | 36.193±0.028 | 30.822 | 27.746 | 21.866 | ❌ |
| `random_gpu_b0.25` | 6.92 | 238.3 (+44.2%) | 28.97% | 3.73 | 36.984±0.032 | 32.127 | 27.699 | 21.704 | ❌ |
| `random_gpu_b0.5` | 7.00 | 238.3 (+44.3%) | 28.95% | 3.77 | 37.607±0.036 | 32.987 | 27.634 | 21.526 | ❌ |
| `random_gpu_b1.0` | 6.92 | 238.1 (+44.1%) | 28.90% | 3.74 | 38.359±0.043 | 33.164 | 27.483 | 21.170 | ❌ |
| `v3a_tile16_b0.0` | 8.36 | 238.5 (+44.4%) | 29.02% | 4.49 | 36.272±0.042 | 30.908 | 27.754 | 21.879 | ❌ |
| `v3a_tile16_b0.25` | 9.00 | 237.2 (+43.6%) | 28.99% | 4.92 | 37.071±0.047 | 32.206 | 27.706 | 21.713 | ❌ |
| `v3a_tile16_b0.5` | 8.94 | 238.6 (+44.4%) | 28.90% | 4.80 | 37.700±0.050 | 33.048 | 27.641 | 21.533 | ❌ |
| `v3a_tile16_b1.0` | 8.93 | 237.6 (+43.8%) | 28.89% | 4.84 | 38.453±0.053 | 33.186 | 27.488 | 21.174 | ❌ |
| `voxel_random_0.02_b0.0` | 9.15 | 238.3 (+44.2%) | 28.98% | 4.93 | 36.582±0.043 | 31.015 | 27.798 | 21.888 | ❌ |
| **`voxel_random_0.02_b0.25`** | 9.66 | **238.6 (+44.4%)** | **28.97%** | **5.19** | **37.425±0.045** | **32.342** | **27.747** | 21.721 | ❌ (5/6) |
| `voxel_random_0.02_b0.5` | 9.67 | 238.5 (+44.3%) | 28.93% | 5.20 | 38.088±0.046 | 33.202 | 27.679 | 21.540 | ❌ (5/6) |
| `voxel_random_0.02_b1.0` | 9.69 | 237.7 (+43.9%) | 28.87% | 5.25 | 38.873±0.041 | 33.318 | 27.521 | 21.178 | ❌ |
| `v3b_s_a0.0` | 6.27 | 238.6 (+44.4%) | 28.97% | 3.37 | 36.195±0.026 | 30.878 | 27.743 | 21.865 | ❌ |
| `v3b_s_life_a0.5` | 6.97 | 239.4 (+44.9%) | 28.98% | 3.72 | 36.246±0.027 | 32.775 | 27.717 | 21.793 | ❌ |
| `v3b_s_motion_a0.5` | 7.03 | 239.2 (+44.8%) | 28.98% | 3.75 | 36.156±0.020 | 32.586 | 27.703 | 21.736 | ❌ |
| `v3b_s_ml_a0.5` | 7.79 | 238.8 (+44.5%) | 28.98% | 4.18 | 36.166±0.020 | 32.630 | 27.703 | 21.734 | ❌ |
| `v3b_s_ml_a1.0` | 7.80 | 239.3 (+44.8%) | 28.98% | 4.17 | 36.103±0.022 | 33.600 | 27.678 | 21.644 | ❌ |

> 註：剪枝時間不含 encoder（encoder 約 `1.64~1.71 s`）；`e2e_est_no_enc_ms` 為分項相加估算（`prune_median_ms + render_median_ms`），另存於 `raw_runs.csv`。

---

## 3. 方法貢獻拆解（配對分析 `paired_vs_random_gpu.md`）

1. **同 β 下分層的真實收益（vs `random_gpu`）**：
   - **`v3a_tile16`**（2D 分層）：`β=0` 時 `ΔFid = +0.079 dB (10/10)`、`ΔRec = +0.008 dB (8/10)`；`β=0.5` 時 `ΔFid = +0.093 dB`。收益穩定但極小。
   - **`voxel_random_0.02`**（3D 空間時間分層）：`β=0` 時 **`ΔFid = +0.389 dB [+0.349, +0.429] (10/10)`**、**`ΔRec = +0.052 dB [+0.046, +0.058] (10/10)`**；`β=0.5` 時 **`ΔFid = +0.481 dB`**；`β=1.0` 時 **`ΔFid = +0.514 dB`**。**約為 2D tile 分層收益的 5 倍，且 10/10 全勝。**
2. **V3-B 共用 Gumbel 隨機值：Motion vs Lifespan 邊際增益**：
   - `v3b_s_motion_a0.5` vs `v3b_s_a0.0`：`ΔDyn Fid = +1.708 dB`, `ΔFid = −0.039`, `ΔRec = −0.040`, `ΔDyn Rec = −0.129`
   - **`v3b_s_life_a0.5` vs `v3b_s_a0.0`**：**`ΔDyn Fid = +1.897 dB`**, **`ΔFid = +0.051`**, `ΔRec = −0.026`, `ΔDyn Rec = −0.072`
   - `v3b_s_ml_a0.5` vs `v3b_s_a0.0`：`ΔDyn Fid = +1.752 dB`, `ΔFid = −0.029`, `ΔRec = −0.040`, `ΔDyn Rec = −0.131`
   - **修正先前判斷**：在嚴格共用 Gumbel 噪聲下，**`lifespan_only` (`α=0.5`) 全面微幅勝過 `motion_only` 與乘積項**。
3. **透明度補償（`V3-D`）的動態重建代價**：
   - 所有 `β ≥ 0.25` 皆**大幅拉升 Fidelity（`+0.79 ~ +2.68 dB`）**，但在 `Dyn Rec PSNR`（對輸入原圖）上**全數 0/10 輸給 `random_gpu_b0.0`**：`β=0.25` 降 `−0.145 ~ −0.162 dB`，`β=0.5` 降 `−0.326 ~ −0.339 dB`，`β=1.0` 降 `−0.687 ~ −0.696 dB`。

---

## 4. 官方 Voxelizer 與 Fallback 基準區分

| 基準 | `torch-scatter` | `voxelizer_active` | Gaussian 數 | 重播 PSNR | 適用方法 |
|---|---|---|---:|---:|---|
| Fallback (Phase 1–5.4 主實驗) | False | False | `3,211,264` | `27.6054` (單次) | 全部方法（含 2D pixel strata） |
| 官方 Voxelized (Task 6) | True (`2.1.2+pt211cu128` overlay) | True | `2,969,174` (−7.54%) | `27.6639` | 僅 `voxel_random` / `V3-B` / `V3-D`（**禁用像素分層**） |

---

## 5. 可重現命令

```bash
source /mnt/e/VP/scripts/env.sh
pytest -v /mnt/e/VP/tests/test_pruning.py /mnt/e/VP/tests/test_v3_distribution.py /mnt/e/VP/tests/test_phase5_review.py
python -u /mnt/e/VP/scripts/run_phase5_review.py
```
