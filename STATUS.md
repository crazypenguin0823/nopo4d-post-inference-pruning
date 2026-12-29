# STATUS.md

**主管複核｜Phase 6C 確認有渲染效率優化，原四項量化目標達成三項。** N3DV 三個廚房場景、15 段、cam00，已複核 630 筆畫質及 600 筆純渲染紀錄。剪掉 30% 後逐片段 FPS 增幅平均 43.16%，渲染峰值 allocated 下降 19.40%，新視角 PSNR 損失 0.762 dB，未達原訂 ≤0.3 dB。依使用者「有優化即可」的要求，認定為有效能收益且有畫質代價的研究原型。

每段只輸出 4 幀時，剪枝加渲染平均 31.10 ms，未剪渲染 29.25 ms，15 段中僅 1 段較快。6C 未直接量測含編碼的完整端到端時間，未重跑 V3-B 速度與生命週期消融。替換 GT 測試僅覆蓋首段的獨立函式。不可推論跨環境泛化、完整流程等幅加速或速度與生命週期為主候選收益來源。詳見 [Phase 6C 報告](PHASE6C_REPORT.md)。

- 專案根目錄：`E:\VP` (`/mnt/e/VP`)
- 狀態：**Phase 6C 正式評估修正與複驗已完成結案（PHASE6C_REPORT.md）**
- 更新時間：2026-12-29

## 階段進度
- [x] 階段 1｜建立可重現的官方基準
- [x] 階段 2｜公平基準與測試
- [x] 階段 3｜實作方案 A（含 v1 全域與 v2 Voxel Hash 局部配額）
- [x] 階段 4｜正式評估（保真度／重建／效能／對照圖；新視角 GT 缺口已明列）
- [x] Phase 5｜Distribution-Preserving Adaptive Pruning (Plan A v3 + Task 6 官方 Voxelization)
- [x] Phase 5.4｜主管第二輪審查驗收與補測（51/51 pytest、區塊穿插 10-seed、配對 CI、更正表）
- [x] Phase 6｜官方 Voxelized 10-seed 驗證 + 同 β 重算 + 留一相機管線測試（54/54 pytest）
- [x] Phase 6B｜N3DV v1.0 三場景正式保留視角 `cam00` GT 驗證與完整端到端計時
- [x] **Phase 6C｜修正 `test_K_cal` (448px)、10 seeds、反事實零洩漏、直接 N3DV 15 clips 效能/顯存實測、獨立重算（55/55 pytest；如實結案 `−0.762 dB` 未達 `≤ 0.3 dB`）**

## 環境資訊
- WSL2 Ubuntu 24.04.4 LTS (`6.18.33.2-microsoft-standard-WSL2`)
- GPU：NVIDIA GeForce RTX 5090 32GB (`sm_120`, driver 610.88)
- Python 環境：`/home/crazypenguin/venvs/nopo4d` (Python 3.12.3, `uv 0.14.0`)
- CUDA Toolkit (user-space, 無 sudo/無驅動更動)：`/home/crazypenguin/cuda128` (`nvcc 12.8.93`)
- PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, gsplat `1.5.3` (CUDA JIT 通過), numpy `1.26.4`
- Repo commit：`b9fd9bb1b89c1abbbb94a0d03a542b192d125843`
- HF checkpoint：`21791fbf73c63b5e96f0ae95d21097bd643a8b11`
- `TORCH_SCATTER_AVAILABLE`: `False`（官方 voxelizer 實際停用，已記錄）

## 已通過測試
- PyTorch cu128 `sm_120` matmul 測試
- gsplat 1.5.3 CUDA extension JIT 編譯與 rasterization 實跑
- 官方 NoPo4D 原版推論 + 渲染 + 影像輸出 (`results/stage1_official_baseline/`)
- `pytest -v /mnt/e/VP/tests/test_pruning.py`：**33 passed, 0 failed (10.57s)**

## 關鍵結果路徑
- 最終報告：`REPORT.md`, `README.md`
- 階段 1 基準：`results/stage1_official_baseline/summary.json`, `cache/official_example_encoded.pt`
- 階段 4 數據：`results/stage4_eval/raw_runs.csv`, `summary.csv`, `summary.md`, `v2_voxel_summary.csv`, `v2_voxel_summary.md`, `distribution_stats.json`, `all_results.json`
- 對照圖與誤差熱圖：`results/stage4_eval/comparisons/compare_r30_cam0_t2.png`, `compare_v2_r30_cam0_t2.png`
- 環境鎖定：`env/pip_freeze.txt`, `env/environment_info.json`, `env/nopo4d_commit.txt`, `env/nopo4d_submodules.txt`

## 已知問題 / 阻塞
- 未安裝 `torch-scatter`，官方 voxelizer 停用。
- 專案內無外部多視角保留視角 GT 資料集（如 N3DV），故「新視角 GT PSNR ≤ 0.3 dB」標示為未驗證。
- **核心科學發現**：全域 opacity 排名法（含 v1 方案 A）在白底低不透明度深色區會造成大面積白洞（`14.18` vs `Random 36.17 dB`）；v2 Voxel Hash 局部配額將保真度大幅提升 `+16.15 dB`（至 `30.33 dB`，動態區 `30.90 dB` 勝過 Random `30.61 dB`），但整體仍低於 Random `36.12 dB`。

## 下一步
- 若取得 N3DV 等同步多視角資料集，補跑保留視角 Sim(3) 對齊 GT 評估。
- 可進一步測試「色度/密度感知或保護低不透明度重疊區」的 v3 剪枝策略，並驗證安裝 `torch-scatter` 後對原版輸出分布的影響。
