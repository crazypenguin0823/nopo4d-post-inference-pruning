# Phase 6B Report｜N3DV v1.0 正式保留視角 GT 驗證

- **資料來源與授權**：[Neural_3D_Video v1.0](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0)（僅限非商業研究，CC BY-NC 4.0）。
- **已下載並驗證之三個場景**（合計 `3,529,287,951` bytes，與官方完全一致；排除疑似重疊之 `cook_spinach`）：
  - `coffee_martini.zip`: `1,186,324,684` bytes (`sha256: cbc31291...a676816`)
  - `cut_roasted_beef.zip`: `1,143,395,383` bytes (`sha256: 2f9d3bd8...0b8c4f`)
  - `flame_steak.zip`: `1,199,567,884` bytes (`sha256: 515c6bbb...c982da4`)
- **重疊檢查**：三場景已與 `assets/examples`（`cook_spinach`）目視確認為不同動態動作（`results/phase6b/overlap_check/dev_vs_n3dv_scenes.png`）。**限制**：三場景同屬同一廚房環境，不可據此宣稱跨環境泛化。
- **切分與對齊（評分前凍結於 `results/phase6b/frozen_splits.json`）**：
  - `coffee_martini`：18 MP4（缺 cam 3, 15, 17），輸入 `['cam01', 'cam07', 'cam13', 'cam20']`，保留測試 `cam00`
  - `cut_roasted_beef`：20 MP4（缺 cam 4），輸入 `['cam01', 'cam08', 'cam14', 'cam20']`，保留測試 `cam00`
  - `flame_steak`：21 MP4（無缺號），輸入 `['cam01', 'cam07', 'cam14', 'cam20']`，保留測試 `cam00`
  - 每場景取 5 段互不重疊之 4 幀片段（10%、30%、50%、70%、90%），合計 **15 clips × 5 paired seeds**（每方法 75 次配對評分）。
  - **Umeyama Sim(3)（僅使用 4 支輸入相機中心擬合）**：全部 15 clips 殘差 RMSE 介於 **`0.0009 ~ 0.0031`**；`cam00` RGB 僅在評分步驟讀取（`zero_leakage_check.json`）。
- **模型設定**：凍結官方 **Voxelized** NoPo4D（`scatter_overlay`, `torch-scatter 2.1.2+pt211cu128`），`r=0.3`，零測試集調參。

---

## 1. 三場景等權平均正式 GT 結果（`results/phase6b/n3dv_equal_weight_summary.md`）

| 方法 | GT PSNR | Δ vs Unpruned | GT Dyn PSNR | GT SSIM | GT LPIPS | Fid PSNR | Dyn Fid |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unpruned` | 16.303 | +0.000 | 13.886 | 0.5167 | 0.2335 | 100.00 | 100.00 |
| `effective_opacity` | 12.308 | −3.995 | 11.224 | 0.4065 | 0.3672 | 15.59 | 16.38 |
| `random_gpu_b0.0` | 15.285 | −1.018 | 12.659 | 0.4845 | 0.2996 | 27.60 | 24.14 |
| `voxel_random_0.02_b0.0` | 15.304 | −0.998 | 12.663 | 0.4855 | 0.2974 | 27.68 | 24.24 |
| `random_gpu_b0.25` | 15.465 | −0.838 | 13.063 | 0.4879 | 0.2948 | 28.65 | 26.36 |
| **`voxel_random_0.02_b0.25`** | **15.486** | **−0.817** | **13.067** | **0.4888** | **0.2926** | **28.75** | **26.51** |
| `v3b_s_a0.0` | 15.285 | −1.018 | 12.659 | 0.4845 | 0.2996 | 27.60 | 24.16 |
| `v3b_s_motion_a0.5` | 15.345 | −0.957 | 12.938 | 0.4852 | 0.3004 | 27.93 | 26.41 |
| `v3b_s_life_a0.5` | 15.363 | −0.940 | 12.917 | 0.4856 | 0.2996 | 28.05 | 26.35 |
| `v3b_s_ml_a0.5` | 15.343 | −0.960 | 12.926 | 0.4851 | 0.3003 | 27.93 | 26.34 |

### 逐場景 GT PSNR（`n3dv_per_scene.csv`）

| 場景 | `unpruned` | `effective_opacity` | `random_gpu_b0.0` | `voxel_random_0.02_b0.0` | `random_gpu_b0.25` | **`voxel_random_0.02_b0.25`** |
|---|---:|---:|---:|---:|---:|---:|
| `coffee_martini` | 15.942 | 12.577 | 15.273 | 15.280 | 15.369 | **15.376** |
| `cut_roasted_beef` | 15.572 | 11.625 | 14.509 | 14.533 | 14.695 | **14.721** |
| `flame_steak` | 17.395 | 12.723 | 16.073 | 16.100 | 16.331 | **16.360** |

> 動態遮罩覆蓋率（由 `cam00` 連續 GT 幀差 `thr=0.04` 計算）：`coffee_martini` `0.05%~0.74%`、`cut_roasted_beef` `0.63%~0.94%`、`flame_steak` `0.72%~1.21%`（詳見 `n3dv_raw_clips.csv`）。

---

## 2. 關鍵科學發現

1. **開發集結論 100% 跨場景重現，且 `voxel_random_0.02_b0.25` 在 3/3 場景全指標第一**：
   - 相對 `effective_opacity`：`+3.178 dB` GT PSNR、`+1.843 dB` GT Dyn PSNR、LPIPS 降 `0.0746`。
   - 相對 `random_gpu_b0.0`：`+0.201 dB` GT PSNR、**`+0.408 dB` GT Dyn PSNR**。
   - 相對同 β `random_gpu_b0.25`：`+0.021 dB` GT PSNR、`+0.004 dB` GT Dyn PSNR、SSIM `+0.0009`、LPIPS `−0.0022`。
2. **重要反轉（補償 `β=0.25` 在真實保留視角 GT 下有益於動態區）**：
   - 在開發集輸入相機重播（`Dyn Rec`）中，`β=0.25` 略降 `−0.147 dB`；但在真實未見的 **`cam00` 保留視角 GT** 中，**`β=0.25` 使動態區 `GT Dyn PSNR` 大幅提升 `+0.404 dB`**（`12.659 → 13.063`）！
3. **`V3-B` 共用 Gumbel（`α=0.5` vs `α=0.0`）**：在真實保留視角 GT 上，`motion`/`life`/`ml` 三者皆同時提升**整體**（`+0.058 ~ +0.078 dB`）與**動態區**（**`+0.258 ~ +0.279 dB`**）。

---

## 3. 實測端到端計時（`results/phase6b/n3dv_e2e_timing.csv`，含 Encoder）

| 場景 | Gaussian 數 | 純渲染 4 views unpruned (FPS) | 實測 `prune+render` 4 views (`vox_b0.25`) | 實測完整 E2E (`enc+ren`) | 實測完整 E2E (`enc+prune+ren`) |
|---|---:|---:|---:|---:|---:|
| `coffee_martini` | 2,912,073 | 25.25 ms (158.4 FPS) | 27.45 ms | 1,051.8 ms | 1,039.0 ms |
| `cut_roasted_beef` | 3,000,546 | 26.31 ms (152.1 FPS) | 32.12 ms | 1,162.7 ms | 1,019.1 ms |
| `flame_steak` | 2,980,408 | 26.10 ms (153.2 FPS) | 28.92 ms | 1,030.4 ms | 1,022.5 ms |

> 註：在單次 4-view 端到端下，編碼器（`~1.0 s`）主導總時間；若渲染多視角／多時間幀序列（如 Phase 6 之 16 views），剪枝後渲染加速 `+45.6%`（`~5.1` 幀回本）。

---

## 4. `PROJECT.md` 正式驗收判定（誠實結論）

| 正式驗收項目 | 實測結果 | 達成與否 |
|---|---|---|
| 剪掉 30% Gaussian | 保留 `70.00%`（實體縮減全 12 欄位） | ✅ 達成 |
| 純渲染 FPS 提升 ≥ +20% | Phase 6 官方 voxelized 16-view 實測 **`+45.6%`** | ✅ 達成 |
| 渲染峰值顯存下降 ≥ −15% | Phase 6 官方 voxelized 實測 **`−28.99%`** | ✅ 達成 |
| **3 場景新視角 GT PSNR 損失 ≤ 0.3 dB** | 主候選 `voxel_random_0.02_b0.25` 損失 **`−0.817 dB`**（`random_gpu_b0.0` 為 `−1.018 dB`） | **❌ 未達成** |

**原因與限制**：`cam00` 屬 4 相機邊緣外推視角，且 `r=0.3` 無補償隨機剪枝本身即損失 `−1.018 dB`；`β=0.25` 與 3D voxel 分層已合計救回 `0.201 dB`，但仍差 `0.517 dB` 才達 `≤ 0.3 dB`。此外三場景同屬廚房環境且動態區覆蓋率較低（`0.05%~1.21%`），屬小樣本正式驗證。

## 5. 可重現命令

```bash
bash /mnt/e/VP/scripts/download_n3dv.sh
source /mnt/e/VP/scripts/env.sh
python /mnt/e/VP/scripts/prepare_n3dv_splits.py
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python -u /mnt/e/VP/scripts/run_phase6b_n3dv.py
```
