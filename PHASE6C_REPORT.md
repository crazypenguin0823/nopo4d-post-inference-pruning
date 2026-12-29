# Phase 6C Report｜修正正式評估並複驗（N3DV v1.0 三場景，10 Paired Seeds）

- **專案根目錄**：`E:\VP` (`/mnt/e/VP`)
- **所有新產出**：`results/phase6c/`（舊檔全數保留，`upstream/NoPo4D` 未修改，無新增下載，無以測試分數調參）
- **測試套件**：`pytest` 全套件 **55/55 通過**（含新增 `test_phase6c_intrinsics.py` 驗證中心裁切＋縮放至 448×448 之像素內參投影）。
- **結論摘要**：**正式驗收仍未通過 `GT PSNR 損失 ≤ 0.3 dB` 門檻**（主候選損失 **`−0.762 dB`**），如實結案本輪驗證，不在此三場景上調參。

---

## 1. Phase 6B 偏差與修正對照

| 項目 | Phase 6B（舊） | Phase 6C（修正後） |
|---|---|---|
| `cam00` 渲染內參 | 誤用 `pred_K_mean`（`test_K_cal` 未實際傳入） | 主結果改用經中心裁切縮放驗證之 **`test_K_cal`（448px 像素單位）**；`pred_K_mean` 另存敏感度分析 |
| 內參單位發現 | `decoder_4dgs.py` docstring 誤寫 normalized | 實查確認 `encoder_output.camera_pose['intrinsic']` 與 `gsplat` 均為 **448×448 像素單位**（`fx≈318.8~322.7`, `cx=cy=224.0`） |
| Seeds 數 | 5 seeds (`0..4`) | 完整 **10 paired seeds (`0..9`)** × 15 clips |
| 零洩漏驗證 | 僅記錄讀 GT 前之索引 hash | **反事實測試**（真實 GT vs 全零 GT）：`sim3_diff = 0.0`、`prune_indices_exact_equal = True`、`gaussians_max_abs_diff = 1.79e-7`、`rendered_diff = 5.82e-5`；僅分數改變（`14.32` vs `4.85 dB`） |
| 純渲染 FPS 與 VRAM | 引用 Phase 6 開發集 (`+45.6%`, `−28.99%`) | **本輪於 N3DV 全部 15 clips 直接實測**（交錯順序、`5+20` CUDA Events）：**`+43.16%` FPS、`−19.40%` 隔離峰值 VRAM** |
| 對齊診斷 | 僅絕對 `Sim3_RMSE` | 另記相對基線正規化 `sim3_rel_rmse`、旋轉誤差 (`rot_err_mean_deg`/`max_deg`)（見 `alignment_diagnostics.csv`） |
| 獨立重算 | 無 | 新增 `scripts/recompute_phase6c.py` 獨立從 `raw_runs.csv` 分層彙總（`seed → clip → scene → equal-weight`） |

---

## 2. 主表：三場景等權平均正式 GT 結果（`test_K_cal`, 10 seeds, 15 clips）

| 方法 | GT PSNR | Δ vs Unpruned | GT Dyn PSNR | GT SSIM | GT LPIPS | Fid PSNR | Dyn Fid |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unpruned` | 16.047 | +0.000 | 13.801 | 0.5205 | 0.2432 | 100.00 | 100.00 |
| `effective_opacity` | 12.213 | −3.834 | 11.247 | 0.4154 | 0.3731 | 15.54 | 16.46 |
| `random_gpu_b0.0` | 15.095 | −0.952 | 12.663 | 0.4889 | 0.3056 | 27.53 | 24.05 |
| `voxel_random_0.02_b0.0` | 15.113 | −0.934 | 12.669 | 0.4897 | 0.3038 | 27.61 | 24.10 |
| `random_gpu_b0.25` | 15.266 | −0.781 | 13.051 | 0.4921 | 0.3010 | 28.59 | 26.30 |
| **`voxel_random_0.02_b0.25`** | **15.285** | **−0.762** | **13.058** | **0.4930** | **0.2992** | **28.68** | **26.40** |

### 場景級配對差（`n = 3` scenes, `df = 2`, 小樣本探索性 95% CI）

| 配對比較 (A − B) | ΔGT PSNR [95% CI] | ΔGT Dyn [95% CI] |
|---|---|---|
| `voxel_random_0.02_b0.25 − unpruned` | **−0.762 [−1.301, −0.223]** | −0.742 [−1.840, +0.356] |
| `voxel_random_0.02_b0.25 − random_gpu_b0.25` | +0.019 [−0.001, +0.039] | +0.007 [−0.005, +0.019] |
| `voxel_random_0.02_b0.25 − voxel_random_0.02_b0.0` | +0.172 [−0.014, +0.358] | +0.389 [−0.109, +0.887] |
| `random_gpu_b0.25 − random_gpu_b0.0` | +0.171 [−0.013, +0.355] | +0.388 [−0.110, +0.886] |
| `voxel_random_0.02_b0.25 − random_gpu_b0.0` | +0.190 [−0.012, +0.393] | +0.395 [−0.114, +0.904] |
| `voxel_random_0.02_b0.25 − effective_opacity` | **+3.072 [+2.247, +3.898]** | +1.811 [−1.073, +4.695] |

> **內參敏感度分析（`sensitivity_predK_vs_calK.csv`）**：`pred_K_mean` 在大多數片段比 `test_K_cal` 高約 `0.2~0.7 dB`（6B 主表 `16.303 → 15.486`；6C 主表 `16.047 → 15.285`），但本輪嚴格保留 `test_K_cal` 為主結果，不更換為分數較高的 `pred_K_mean`。

---

## 3. 本輪 N3DV 15 Clips 直接實測效能與顯存

| 指標（15 clips 平均，`r=0.3`，4-view `cam00`） | 實測值 |
|---|---:|
| Unpruned 純渲染 FPS | **137.34 FPS** |
| `voxel_random_0.02_b0.25` 純渲染 FPS | **195.80 FPS** (**`+43.16%`**) |
| 隔離峰值 allocated VRAM 節省（4 views） | **`19.40%`**（15 clips 介於 `19.2%~19.6%`） |
| 單次剪枝耗時（中位數，無 I/O） | **`11.73 ms`** |
| 剪枝＋渲染 4 views（中位數，無 I/O、無對齊） | **`31.10 ms`** |
| Encoder 耗時（無 I/O） | **`1,121.1 ms`** |
| 回本幀數（純渲染節省攤提剪枝成本） | **`5.89 幀`**（range `4.4 ~ 15.9`） |

> 註：單次 4 幀渲染仍由 encoder（`~1.12 s`）主導，4 幀不足以回收單次剪枝成本（約需 `~6` 幀以上）；多視角／多時間幀序列才具實質端到端收益。

---

## 4. `PROJECT.md` 正式驗收判定（誠實結案）

| 驗收項目 | 實測結果（N3DV 15 clips 直接實測） | 達成與否 |
|---|---|---|
| 剪掉 30% Gaussian | 保留 `70.00%` | ✅ 達成 |
| 純渲染 FPS 提升 ≥ +20% | **`+43.16%`** (`137.34 → 195.80 FPS`) | ✅ 達成 |
| 渲染峰值顯存下降 ≥ −15% | **`−19.40%`** (4 views 隔離測量) | ✅ 達成 |
| **3 場景新視角 GT PSNR 損失 ≤ 0.3 dB** | 主候選損失 **`−0.762 dB`** (`95% CI [-1.301, -0.223]`) | **❌ 未達成** |

**剩餘限制**：
1. 僅 3 個場景且同屬單一廚房環境（`df = 2`），不可宣稱跨環境泛化。
2. `cam00` 為 4 相機邊緣外推視角，動態遮罩覆蓋率偏低（`0.05%~1.21%`）。
3. 無補償 `random_gpu_b0.0` 本身損失 **`−0.952 dB`**；`β=0.25` 補償貢獻 `+0.171 dB`、3D Voxel 分層貢獻 `+0.019 dB`，合計 `+0.190 dB`，仍未達 `≤ 0.3 dB`。

## 5. 可重現命令

```bash
source /mnt/e/VP/scripts/env.sh
pytest -v /mnt/e/VP/tests/test_phase6c_intrinsics.py
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python -u /mnt/e/VP/scripts/run_phase6c_n3dv.py
python /mnt/e/VP/scripts/recompute_phase6c.py
```
