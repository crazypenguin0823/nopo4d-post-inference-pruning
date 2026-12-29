# Phase 5 Report｜Distribution-Preserving Adaptive Gaussian Pruning (Plan A v3)

- **專案根目錄**：`E:\VP` (`/mnt/e/VP`)
- **性質標註**：所有結果均來自官方開發集 `assets/examples`（單場景，4 相機 × 4 時間點，448×448），**屬開發集探索結果，不可宣稱已證明跨場景泛化或新視角 GT 畫質**。
- **既有成果保護**：未覆蓋任何 Phase 1~4 檔案，未修改 `upstream/NoPo4D`，所有 Phase 5 數據均位於 `results/phase5_v3/`。
- **單元測試**：`pytest tests/test_pruning.py tests/test_v3_distribution.py` → **46/46 通過** (`11.52s`)。

---

## 1. Task 2：Gaussian 分布分析關鍵發現（`results/phase5_v3/distribution/distribution_report.json`）

- **Flatten 順序驗證**：`one_to_one_valid = True`、`max_timestamp_mismatch = 0.0`、`layout = (cam, frame, y, x) row-major`（僅在 `voxelizer_active = False` 且 `N = 3,211,264` 時成立）。
- **`cov_t` 高度集中（幾乎為常數）**：
  - `[0.036, 0.038]` 佔 **`50.86%`**
  - `[0.032, 0.042]` 佔 **`92.90%`**
  - 極端尾端：max = `30.0716`
- **Top-K 邊界 ties**：`r=0.3` 時 `opacity` 與 `effective_opacity` 邊界 exact ties 均為 `1`（問題不在 ties，而在系統性分布偏差）。
- **與 GT 動態遮罩的相關性（僅事後評估，未參與剪枝；覆蓋率 `2.04%`）**：
  - `velocity_vs_dyn`：**`r = +0.5645`**（動態區平均速度 `0.02118` vs 靜態區 `0.00059`，**36×**）
  - `lifespan_dt_vs_dyn`：`r = -0.0227`（近乎無關）
  - `cov_t_vs_dyn`：`r = -0.0064`（無關）
  - `opacity_vs_dyn`：`r = -0.0485`（動態區平均 `0.280` < 靜態區 `0.404`）
  - `opacity_vs_luma`：`r = +0.1343`（暗區 `luma<0.2` 平均 `0.321` < 亮區 `luma>0.6` `0.481`）
- **16×16 Tile 完全清空比例（`tile16_zero_frac`，`r=0.3`）**：
  - `random_s0`：**`0.00%`**（每相機保留 `[70.0%, 70.0%, 70.0%, 70.0%]`）
  - `opacity`：**`9.85%`**（每相機保留 `[54.1%, 75.7%, 83.7%, 66.4%]`）
  - `effective_opacity`：**`6.16%`**（每相機保留 `[55.6%, 75.3%, 82.4%, 66.7%]`）
  - `v2_vox0.02_effop`：**`0.33%`**（每相機保留 `[59.7%, 66.9%, 85.8%, 67.7%]`）

---

## 2. Task 1 & 4：Phase 5 嚴格基準與實驗結果

**測量協定**：剪枝預熱 5 / 正式 20 次；渲染預熱 10 / 正式 30 次；CUDA Events 計時；方法順序隨機交錯；每次渲染前釋放所有非必要 GPU 張量。

### 2.1 Phase 5.2：10-Seed Paired Full Benchmark（`r=0.3`，`results/phase5_v3/full10_summary.md`）

| 方法 | seeds | Prune ms* | FPS | Mem Save | Breakeven fr* | Fid PSNR (±std) | Dyn Fid | WhiteHole | Rec PSNR | Dyn Rec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_cpu` | 10 | 42.03 | 213.7 | +29.2% | 9.35 | 36.17±0.05 | 30.82 | 0.000% | 27.75 | 21.87 |
| `random_gpu` | 10 | **6.71** | 213.8 | +29.2% | **1.40** | 36.19±0.03 | 30.82 | 0.000% | 27.75 | 21.87 |
| `v3a_tile16` | 10 | 9.35 | 201.9 | +29.2% | 2.10 | 36.27±0.04 | 30.91 | 0.000% | 27.75 | 21.88 |
| `v3a_tile8` | 10 | 11.20 | 197.6 | +29.2% | 3.75 | 36.41±0.04 | 30.97 | 0.000% | **27.78** | **21.89** |
| `v3b_ml_a0.5` | 10 | 8.50 | 210.9 | +29.2% | 1.85 | 36.18±0.05 | **32.74** | 0.000% | 27.70 | 21.73 |
| `v3b_motion_a0.5` | 10 | 8.00 | 211.7 | +29.2% | 1.90 | 36.17±0.05 | **32.70** | 0.000% | 27.70 | 21.73 |
| `v3c_t16_ml_a0.5` | 10 | 10.51 | 218.5 | +29.2% | 2.10 | 36.26±0.04 | 31.29 | 0.000% | 27.74 | 21.83 |
| `v3c_t16_mot_a0.5` | 10 | 9.98 | 216.8 | +29.2% | 2.10 | 36.26±0.04 | 31.29 | 0.000% | 27.74 | 21.83 |
| **`v3d_t16_b0.5`** | 10 | 10.01 | **216.8** | **+29.2%** | **2.20** | **37.70±0.05** | **33.05** | **0.000%** | **27.64** | 21.53 |
| **`v3d_t16_b1.0`** | 10 | 9.71 | 212.5 | +29.1% | 2.00 | **38.45±0.05** | **33.19** | **0.000%** | 27.49 | 21.17 |

\*`Prune ms` 與 `Breakeven fr` 為 `full10_raw.csv` 中實際量測計時之種子 (`s ∈ {0, 1}`, 每方法 40 次 CUDA Events) 平均；`full10_summary.md` 的原始欄位因未過濾 `s>=2` 補零值而呈 `1/5` 縮放，報告已校正。

### 2.2 Phase 5.1 重要消融摘錄（3 seeds，`r=0.3`，`results/phase5_v3/screening_summary.md`）

- **`voxel_random_0.02`**（3D 空間時間分層隨機）：Fid **`36.62±0.04`**、Dyn Fid `31.13`、Rec **`27.79`**（勝過 `v3a_tile8/16/32` 與 `random_cpu/gpu`）。
- **`V3-B` α 掃描**：`α=0.0 → 0.1 → 0.25 → 0.5 → 1.0`，Dyn Fid 單調上升 **`31.01 → 31.57 → 32.17 → 32.88 → 33.94 dB`**（`+2.93 dB`）。
- **`V3-D` β 掃描（`random_gpu` 固定索引）**：`β=0.0 → 0.25 → 0.5 → 0.75 → 1.0`，Fid PSNR **`36.20 → 37.00 → 37.62 → 38.08 → 38.38 dB`**，Dyn Fid **`30.88 → 32.20 → 33.07 → 33.41 → 33.27 dB`**。
  - **關鍵細節**：`Rec PSNR`（對輸入原圖）反而從 `27.75` 微降至 `27.49`（未剪原版為 `27.51`），代表 NoPo4D 未剪輸出相較原圖略為過度不透明，補償會把畫面拉回未剪原版（因此 Fidelity 大幅上升、Input-Replay 則向未剪靠攏）。
- **Rate-Distortion 曲線（`r=0.1~0.7`）**：`results/phase5_v3/plots/` 內 5 張圖已確認 `v3d_t16_b0.5` 在所有保留率（30%~90%）皆全面高於 `random_gpu`、`v3a_tile16`、`v3c_t16_mot_a0.5`、`v2_vox0.02_planA` 與 `opacity`。

---

## 3. Task 5：研究目標檢核（`r=0.3` 探索目標）

| 探索目標 | `v3d_t16_b0.5` (10 seeds) | `v3d_t16_b1.0` (10 seeds) | `v3a_tile8` (10 seeds) | `v3b_ml_a0.5` (10 seeds) |
|---|---|---|---|---|
| Fid PSNR ≥ 37.00 | ✅ **37.70±0.05** | ✅ **38.45±0.05** | ❌ 36.41 | ❌ 36.18 |
| Dynamic Fid PSNR ≥ 31.50 | ✅ **33.05** | ✅ **33.19** | ❌ 30.97 | ✅ **32.74** |
| Rec PSNR ≥ 27.65 | ⚠️ 27.64 (−0.01) | ❌ 27.49 | ✅ **27.78** | ✅ **27.70** |
| Dynamic Rec PSNR ≥ 21.86 | ❌ 21.53 | ❌ 21.17 | ✅ **21.89** | ❌ 21.73 |
| Rendering FPS ≥ 205 | ✅ **216.8** | ✅ **212.5** | ⚠️ 197.6 | ✅ **210.9** |
| VRAM Reduction ≥ 27% | ✅ **+29.2%** | ✅ **+29.1%** | ✅ **+29.2%** | ✅ **+29.2%** |

> 註：在 `screening` 中 `v3d_rand_b0.25`（β=0.25）亦同時達成 Fid `37.00`、Dyn Fid `32.20`、Rec `27.70`、FPS `225.5`、VRAM `−29.2%`。

---

## 4. Task 6：官方 Voxelization 基準（隔離環境 `torch-scatter 2.1.2+pt211cu128`）

- 在不破壞原環境 `~/venvs/nopo4d` 下，於隔離 overlay `~/venvs/scatter_overlay` 安裝官方預編譯 wheel `torch-scatter==2.1.2+pt211cu128` 並通過 RTX 5090 `sm_120` 實跑。
- 結果存於 `results/phase5_v3/official_voxelized/summary.json`：
  - `voxelizer_active = True`，Gaussian 數由 `3,211,264` 降至 **`2,969,174`（−7.54%，`464.39 MB`）**
  - `encode_s = 1.6386 s`（無 voxelizer 為 `1.7057 s`）
  - `render_peak_alloc_mb = 9,012.65 MB`（vs `9,563.61 MB`）
  - `recon_psnr_input_replay = 27.6639 dB`（vs `27.6054 dB`，**`+0.06 dB`**）
- **適用性限制**：啟用官方 voxelizer 後 Gaussian 不再與像素 1-to-1 對應，故 `V3-A`/`V3-C` 的 `camera/time/tile` 分層**禁止直接套用**（程式已加 `assert_pixel_aligned` 防呆），必須改用 `voxel_random` / `V3-B` / `V3-D`。

---

## 5. 可重現命令

```bash
source /mnt/e/VP/scripts/env.sh
pytest -v /mnt/e/VP/tests/test_pruning.py /mnt/e/VP/tests/test_v3_distribution.py
python /mnt/e/VP/nopo4d_prune/distribution_analysis.py
python /mnt/e/VP/scripts/run_phase5_v3.py --stage screen
python /mnt/e/VP/scripts/run_phase5_v3.py --stage full10
python /mnt/e/VP/scripts/run_phase5_v3.py --stage rd
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python /mnt/e/VP/scripts/run_official_baseline.py --output_dir /mnt/e/VP/results/phase5_v3/official_voxelized --tag official_with_torch_scatter
```
