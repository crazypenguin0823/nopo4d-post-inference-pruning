# NoPo4D 運動與生命週期感知剪枝（方案 A）實測報告

- **專案根目錄**：`E:\VP` (`/mnt/e/VP`)
- **硬體／環境**：WSL2 Ubuntu 24.04.4 LTS、RTX 5090 32GB (`sm_120`, driver 610.88)、PyTorch `2.11.0+cu128`、user-space CUDA Toolkit `12.8.93` (`~/cuda128`)、gsplat `1.5.3` (CUDA JIT 編譯通過)、numpy `1.26.4`
- **上游版本固定**：`upstream/NoPo4D` commit `b9fd9bb1b89c1abbbb94a0d03a542b192d125843`；HuggingFace `bralani01/nopo4d` revision `21791fbf73c63b5e96f0ae95d21097bd643a8b11`
- **上游修補**：無修改上游原始碼；剪枝與評估皆位於獨立套件 `nopo4d_prune/`

## 1. 重要環境與資料說明

1. **Voxelizer 實際狀態**：官方 `config/model/encoder/nopo4d.yaml` 設 `use_voxelization: true`，但環境未安裝 `torch-scatter`（`TORCH_SCATTER_AVAILABLE = False`），故 `gaussian_head.voxelizer` 實際停用。本報告所有數據均為此官方無 `torch-scatter` fallback 狀態之實測結果。
2. **評估資料缺口（誠實標註）**：專案目錄內目前僅有官方範例 `assets/examples`（4 相機 × 4 時間點，448×448，共 16 張），**沒有未參與建模的獨立保留視角 GT（held-out novel-view GT）**。因此：
   - 對未剪渲染計算之指標標示為**保真度（Fidelity）**；
   - 對輸入相機影像重播計算之指標標示為**重建（Reconstruction）**；
   - **新視角 GT 畫質標記為「未驗證」**。
3. **動態遮罩來源**：僅用於評估回報（不參與任何剪枝/評分），由固定相機 GT 幀差 `threshold=0.04` 產生，像素覆蓋率為 `2.04%` (`0.020406`)。

## 2. 官方基準實測（階段 1）

- 輸入：`[1, 16, 3, 448, 448]`（相機優先排序 `cam0_t0..cam3_t3`）
- 原始 Gaussian 數：`3,211,264`（無 padding，總張量 `502.25 MB`）
- 固定門檻 `opacity >= 0.01`：`3,200,252`（`99.66%`；註：原 Stage 4 `summary.md` 因 `scoring.py` 中 `if method == "none" or prune_ratio == 0.0:` 提前返回而誤記為 `100.00%`，已在 Phase 5.4 修復並重測）
- 全部 12 個欄位有限值檢查：`True`；輸出 RGB 有限值：`True`
- `encode_s`：`1.7057 s`（peak alloc `6,742.24 MB`, reserved `10,296.0 MB`）
- 純渲染基準（預熱 5 次、正式 20 次中位數，16 views, `chunk_size=10`）：**`162.6 FPS`**，peak alloc **`7,187 MB`**
- 輸入相機重播 PSNR：`27.51 dB`（動態區 `21.39 dB`）
- `cov_t` 分布極度重尾：p0=`0.0153`, p50=`0.0371`, p95=`0.0377`, max=`30.0716`（故方案 A 採用穩健百分位正規化 `p5~p95` 截斷至 `[0,1]`）

## 3. 階段 2 & 3 核心結果（剪掉 30%，同一份 Encoder 快取）

### 3.1 v1：全域排名 Top-K（摘自 `results/stage4_eval/summary.md`）

| 方法 | r | 保留率 | Prune ms | FPS (提升) | 峰值顯存 (節省) | 回本幀數 | 保真 PSNR (動態) | 保真 SSIM | 保真 LPIPS | 重建 PSNR (動態) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 0.0 | 100.00% | 14.6 | 162.6 (+0.0%) | 7187 (+0.0%) | ∞ | 100.00 (100.00) | 1.0000 | 0.0000 | 27.51 (21.39) |
| `random_s0/1/2` (avg) | 0.3 | 70.00% | 44.6 | 209.9 (+29.1%) | 5088 (+29.2%) | 24~67 | 36.17 (30.91) | 0.9718 | 0.0465 | 27.74 (21.86) |
| `opacity` | 0.3 | 70.00% | 13.2 | 240.0 (+47.6%) | 5067 (+29.5%) | 7 | 14.06 (23.87) | 0.8333 | 0.1747 | 13.98 (19.54) |
| `effective_opacity` (λ=0) | 0.3 | 70.00% | 27.6 | 208.7 (+28.4%) | 5068 (+29.5%) | 20 | 14.31 (19.57) | 0.8238 | 0.1934 | 14.19 (17.63) |
| `motion_lifespan_lam0.25` | 0.3 | 70.00% | 37.2 | 227.0 (+39.6%) | 5067 (+29.5%) | 21 | 14.22 (20.38) | 0.8236 | 0.1937 | 14.10 (18.03) |
| `motion_lifespan_lam0.5` | 0.3 | 70.00% | 29.8 | 242.0 (+48.9%) | 5067 (+29.5%) | 15 | 14.18 (20.74) | 0.8234 | 0.1929 | 14.07 (18.18) |
| `motion_lifespan_lam1.0` | 0.3 | 70.00% | 33.9 | 241.5 (+48.6%) | 5067 (+29.5%) | 17 | 14.15 (21.22) | 0.8233 | 0.1918 | 14.03 (18.40) |
| `motion_only_lam0.5` | 0.3 | 70.00% | 28.7 | 241.6 (+48.6%) | 5067 (+29.5%) | 14 | 14.17 (20.72) | 0.8232 | 0.1931 | 14.05 (18.17) |
| `lifespan_only_lam0.5` | 0.3 | 70.00% | 28.7 | 241.1 (+48.3%) | 5067 (+29.5%) | 14 | 14.37 (21.92) | 0.8270 | 0.1892 | 14.25 (18.84) |

**v1 關鍵發現**：
- **與相同基準 `effective_opacity` (λ=0) 比較**：方案 A 的動態區 PSNR 隨 λ **單調提升**（`r=0.3`: `19.57 → 20.38 → 20.74 → 21.22 dB`, λ=1.0 提升 **`+1.65 dB`**；`r=0.5`: `9.48 → 13.02 dB`, **`+3.54 dB`**）。其中 `lifespan_only_lam0.5` 在動態區保真度更高（`21.92 dB`, **`+2.35 dB`**）。
- **負面發現（對照 Random）**：所有全域 opacity 排名法（含 `opacity`、`effective_opacity`、方案 A v1）均**嚴重敗給 `Random 30%`**（`14.18` vs `36.17 dB`）。原因由 `results/stage4_eval/comparisons/compare_r30_cam0_t2.png` 直接確認：NoPo4D 使用白底 `[1,1,1]` 且深色／低紋理區域（窗戶、桌面陰影、圍裙）由大量低不透明度重疊 Gaussian 構成；全域剔除底部 30% 會整片抹除這些表面並露出大面積白洞。

### 3.2 v2：空間－時間 Voxel Hash 局部配額（O(N log N)，無 N×N 矩陣）

| 方法 | r | Voxels | FPS (提升) | 峰值節省 | 保真 PSNR (動態) | 保真 SSIM | 保真 LPIPS | 重建 PSNR (動態) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_s0` | 0.3 | — | 235.8 (+45.5%) | +29.2% | 36.12 (30.61) | 0.9716 | 0.0475 | 27.74 (21.85) |
| `v2_vox0.05_effop` | 0.3 | 13,203 | 222.2 (+37.1%) | +29.0% | 25.78 (28.05) | 0.8870 | 0.1392 | 24.01 (20.94) |
| `v2_vox0.05_planA_lam0.5` | 0.3 | 13,203 | 221.0 (+36.3%) | +28.5% | 25.91 (28.49) | 0.8875 | 0.1359 | 24.09 (21.01) |
| `v2_vox0.02_effop` | 0.3 | 80,753 | 229.5 (+41.6%) | +29.0% | 30.32 (30.83) | 0.9189 | 0.0883 | 26.34 (21.49) |
| `v2_vox0.02_planA_lam0.5` | 0.3 | 80,753 | 227.4 (+40.3%) | +28.5% | **30.33 (30.90)** | 0.9192 | 0.0883 | 26.34 (21.51) |

**v2 關鍵發現**：
- 加入局部空間－時間 Voxel Hash 配額後，保真 PSNR 從 `14.18 dB` 暴增至 **`30.33 dB`（+16.15 dB）**，LPIPS 從 `0.1929` 降至 `0.0883`，動態區保真度達 **`30.90 dB`**（略勝 `random_s0` 的 `30.61 dB`）。
- 相同 K 與 Voxel 配額下，方案 A (`λ=0.5`) 仍穩定微幅勝過 `effective_opacity`（`vox=0.05`: 動態 `+0.44 dB`；`vox=0.02`: 動態 `+0.07 dB`）。
- 然而整體靜態背景與牆緣仍出現細微網格狀白洞，故總體保真度（`30.33 dB`）仍低於 `Random 30%`（`36.12 dB`），如實保留為負結果。

## 4. 研究目標逐項檢核（目標：剪掉 30%）

| 研究目標 | 實測數值（`motion_lifespan_lam0.5` v1 / v2） | 達成與否 |
|---|---|---|
| 剪掉 30% Gaussian | 保留 `70.00%`（實體縮減 12 個欄位，bytes `502.2 → 351.6 MB`） | ✅ 達成 |
| 純渲染 FPS 提升 ≥ 20% | v1: `242.0` vs `162.6` (**`+48.9%`**)；v2 `vox=0.02`: `227.4` vs `162.1` (**`+40.3%`**) | ✅ 達成 |
| 渲染峰值顯存下降 ≥ 15% | v1: `5,067` vs `7,187 MB` (**`−29.5%`**)；v2 `vox=0.02`: **`−28.5%`** | ✅ 達成 |
| GT 新視角 PSNR 損失 ≤ 0.3 dB | 無獨立保留視角 GT 資料集 | ⚠️ 未驗證 |
| 同 K 穩定勝過 `effective_opacity`（動態區） | v1 動態區：`+1.17 dB` (λ=0.5)、`+1.65 dB` (λ=1.0)；v2：`+0.07~+0.44 dB` | ✅ 達成（同族內） |
| 整體保真度勝過 `Random 30%` | v1 `14.18` vs `36.17 dB`；v2 `30.33` vs `36.12 dB` | ❌ 未達成（負結果已記錄） |

## 5. 可重跑命令

```bash
# 在 WSL2 Ubuntu 中執行
source /mnt/e/VP/scripts/env.sh
python /mnt/e/VP/scripts/test_cuda_gsplat.py
python /mnt/e/VP/scripts/run_official_baseline.py --save_cache
pytest -v /mnt/e/VP/tests/test_pruning.py
python /mnt/e/VP/scripts/run_experiments.py
python /mnt/e/VP/scripts/run_v2_ablation.py
```

## 6. 產出檔案

- 基準與快取：`results/stage1_official_baseline/`, `cache/official_example_encoded.pt`
- 環境鎖定：`env/pip_freeze.txt`, `env/environment_info.json`, `env/nopo4d_commit.txt`, `env/nopo4d_submodules.txt`
- 程式碼與測試：`nopo4d_prune/` (`io.py`, `pruner.py`, `scoring.py`, `v2_voxel.py`, `renderer.py`, `metrics.py`, `cli.py`), `tests/test_pruning.py`（33/33 通過）
- 評估表與對照圖：`results/stage4_eval/raw_runs.csv`, `summary.csv`, `summary.md`, `v2_voxel_summary.csv`, `v2_voxel_summary.md`, `distribution_stats.json`, `comparisons/compare_r30_cam0_t2.png`, `comparisons/compare_v2_r30_cam0_t2.png`
