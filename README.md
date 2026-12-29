# NoPo4D 推論後高斯剪枝研究（Post-Inference Gaussian Pruning）

<p align="center">
  <a href="README.en.md">English</a> | <b>繁體中文</b>
</p>

**NoPo4D 推論後高斯剪枝之渲染效率與新視角畫質權衡研究**  
*（Video Process Final Project — 可重現研究專案）*

> **組員名單**：`615415026 陳澤平` · `615415159 王仁楷` · `614410166 范光輝`

本研究針對預訓練動態 4D 高斯潑濺模型 **NoPo4D**（凍結權重、不重新訓練、不修改上游原始碼），實作並嚴格驗證一套推論後 **3D 時空 Voxel 配額隨機剪枝與基礎透明度補償方法（`voxel_random_0.02_b0.25`）**。

---

## 流程總覽

![方法流程圖](results/final_report_qa/figures/fig1_pipeline_zh.png)

## 實拍保留視角對照（`cam00`，正確 448px 標定內參 `test_K_cal`）

![實拍對照圖](results/final_report_qa/figures/fig2_qualitative_zh.png)

---

## 核心結果（Phase 6C — 官方 Voxelized NoPo4D，`r = 30%`）

於 N3DV v1.0 三個場景（`coffee_martini`、`cut_roasted_beef`、`flame_steak`）、每場景 5 段互不重疊 4 幀片段（共 **15 clips**）、固定保留視角 `cam00`、經投影測試驗證之 448×448 像素單位標定內參 `test_K_cal`、僅以 4 支輸入相機中心擬合 Umeyama Sim(3)，搭配 **10 個配對隨機種子（`0–9`）**（共 **630 筆畫質紀錄**、**600 筆原始計時紀錄**）：

| 方法（總樣本數） | GT PSNR ↑ | Δ vs 未剪 | 動態 GT PSNR ↑ | SSIM ↑ | LPIPS ↓ | Fid PSNR |
|---|---:|---:|---:|---:|---:|---:|
| 未剪基準 (`n=15`) | 16.047 | +0.000 | 13.801 | 0.5205 | 0.2432 | — |
| **主候選 `voxel_random_0.02_b0.25` (`n=150`)** | **15.285** | **−0.762** | **13.058** | **0.4930** | **0.2992** | **28.68** |
| 隨機 `random_gpu_b0.25` (`n=150`) | 15.266 | −0.781 | 13.051 | 0.4921 | 0.3010 | 28.59 |
| `voxel_random_0.02_b0.0` (`n=150`) | 15.113 | −0.934 | 12.669 | 0.4897 | 0.3038 | 27.61 |
| 隨機 `random_gpu_b0.0` (`n=150`) | 15.095 | −0.952 | 12.663 | 0.4889 | 0.3056 | 27.53 |
| 有效不透明度 `effective_opacity` (`n=15`) | 12.213 | −3.834 | 11.247 | 0.4154 | 0.3731 | 15.54 |

### N3DV 15 片段直接實測效能與驗收檢核（`r = 30%`，4 views `cam00`）

| 驗收項目 | 實測數值 | 原訂門檻 | 判定 |
|---|---|---|:---:|
| Gaussian 剪枝比例 | `30.00%`（保留 `70.00%`，實體縮減全 12 欄位） | `= 30%` | 通過 |
| 純渲染 FPS 提升（逐段平均） | `137.34 → 195.80 FPS`（`+43.16%`）* | `≥ +20%` | 通過 |
| 隔離峰值 allocated VRAM | `5970 → 4812 MB`（`−19.40%`） | `≥ −15%` | 通過 |
| 3 場景保留視角 GT PSNR 損失 | `−0.762 dB`（`95% CI [−1.301, −0.223]`，`df=2`） | `≤ 0.300 dB` | **未通過** |
| 4 幀剪枝＋渲染 vs 未剪總時 | `31.10 vs 29.25 ms`（僅 `1/15` 段較快） | 成本揭露 | 約 `5.89` 幀回本 |

*\*`+43.16%` 為逐段相對增幅平均（兩平均值相除為 `+42.56%`）。單次剪枝中位耗時為 `11.73 ms`。*

![效能與回本曲線](results/final_report_qa/figures/fig5_perf_zh.png)

### 關鍵研究發現
- **為何放棄全域 `effective_opacity`**：NoPo4D 採白底 `[1,1,1]` 且暗色／低紋理區域由重疊低不透明度 Gaussians 構成；全域剔除底部 30% 會清空整個區域（開發診斷中 16×16 區塊空洞率達 `6.16%–9.85%`），導致保留視角 GT PSNR 崩跌至 `12.213 dB`。
- **獨立收益拆解**（同索引／同 β 消融）：基礎透明度補償（`β=0.25`）貢獻 **`+0.172 dB`** 整體 GT PSNR（動態區 **`+0.389 dB`**）；3D 時空 Voxel 分層貢獻 **`+0.019 dB`** 整體 GT PSNR（動態區 **`+0.007 dB`**）。
- **重要說明**：最終定案之主候選 `voxel_random_0.02_b0.25` **未採用** lifespan 或 velocity 加權（兩者僅於早期單場景開發階段探索，未納入 Phase 6C 正式消融）。
- **限制**：三個 N3DV 場景同屬單一廚房環境（`df=2`）；`cam00` 屬邊緣外推視角；基礎透明度補償位於時間衰減與 `opacity_sh` clamp 之前，僅屬近似。

---

## 專案目錄結構

```text
.
├── nopo4d_prune/                # 獨立剪枝、評分、渲染、指標與 CLI 套件
│   ├── io.py                    # 快取 I/O、batch=1 防呆、張量 bytes 統計
│   ├── pruner.py                # 實體縮減全部 12 個 Gaussian 欄位
│   ├── scoring.py               # 有效點過濾、threshold_001、opacity、effective_opacity
│   ├── v2_voxel.py              # 3D 時空 Voxel Hash 局部配額 (v2)
│   ├── v3_distribution.py       # V3-A 分層隨機、V3-B Gumbel-Top-K、V3-D 透明度補償
│   ├── renderer.py              # 官方 Decoder4DGS 封裝（不修改上游）
│   ├── metrics.py               # PSNR、動態區 PSNR、SSIM、LPIPS-Alex
│   ├── multiview_eval.py        # 切分驗證、零洩漏檢查、Umeyama Sim(3)
│   └── distribution_analysis.py # 參數分布與空區塊診斷工具
├── scripts/                     # 可重現基準、評估、圖表與 DOCX 生成腳本
├── tests/                       # 55 項 pytest 單元與回歸測試
├── env/                         # 套件版本鎖定、CUDA/GPU 資訊、上游 commit SHA
├── results/
│   ├── phase5_v3/               # 早期開發集探索（assets/examples, cook_spinach）
│   ├── phase5_review/           # Phase 5.4 區塊穿插複核與 NA-safe 更正表
│   ├── phase6/                  # 官方 voxelized 開發集驗證與同 β 配對表
│   ├── phase6b/                 # 凍結 N3DV 切分（frozen_splits.json）與初版 5-seed
│   ├── phase6c/                 # 最終修正 10-seed N3DV 評估（630 + 600 筆原始紀錄）
│   └── final_report_qa/figures/ # 繁中與英文高解析度在地化圖表
├── final_report/                # 最終可編輯 Word 論文（繁中與英文，各 12 頁）
├── PHASE6C_REPORT.md            # Phase 6C 詳細技術報告
├── STATUS.md                    # 專案完整進度紀錄
└── LICENSE                      # All Rights Reserved（含第三方授權聲明）
```

---

## 完整復現步驟（WSL2 Ubuntu + NVIDIA GPU）

### 1. 實測環境
- **作業系統**：WSL2 Ubuntu 24.04.4 LTS（`6.18.33.2-microsoft-standard-WSL2`）
- **GPU**：NVIDIA GeForce RTX 5090 32GB（`sm_120`, driver `610.88`）
- **工具鏈**：Python `3.12.3`、PyTorch `2.11.0+cu128`、user-space CUDA Toolkit `12.8.93`（`~/cuda128`，免 sudo／免更動驅動）、`gsplat 1.5.3`（針對 `sm_120` JIT 編譯）、`torch-scatter 2.1.2+pt211cu128`（隔離 overlay）、`numpy 1.26.4`

### 2. 下載上游 NoPo4D（固定 Commit）
```bash
mkdir -p upstream
git clone --recursive https://github.com/bralani/NoPo4D.git upstream/NoPo4D
git -C upstream/NoPo4D checkout b9fd9bb1b89c1abbbb94a0d03a542b192d125843
git -C upstream/NoPo4D submodule update --init --recursive
```
預訓練權重（透過 HuggingFace 自動下載）：`bralani01/nopo4d` @ revision `21791fbf73c63b5e96f0ae95d21097bd643a8b11`。

### 3. 建立 Python 環境與隔離 `torch-scatter` Overlay
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv ~/venvs/nopo4d --python 3.12

uv pip install --python ~/venvs/nopo4d/bin/python --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python ~/venvs/nopo4d/bin/python -r env/pip_freeze.txt

# 隔離安裝 torch-scatter 以啟用官方 NoPo4D voxelizer
mkdir -p ~/venvs/scatter_overlay
uv pip install --no-deps --target ~/venvs/scatter_overlay --python ~/venvs/nopo4d/bin/python \
  torch-scatter -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
```
環境變數設定（`CUDA_HOME`、`CPATH`、`TORCH_CUDA_ARCH_LIST=12.0`、`PYTHONPATH`）詳見 `scripts/env.sh`。

### 4. 驗證 CUDA、`gsplat` 與全部單元測試（55/55）
```bash
source scripts/env.sh
python scripts/test_cuda_gsplat.py
pytest -v tests/
```

### 5. 下載 N3DV v1.0（選配，限非商業研究 CC BY-NC 4.0）
僅下載與開發範例無重疊的三個場景（`coffee_martini`、`cut_roasted_beef`、`flame_steak`，合計約 `3.53 GB`；已排除 `cook_spinach`）。
```bash
bash scripts/download_n3dv.sh   # 下載至 data/N3DV/ 並核對 SHA-256
python scripts/prepare_n3dv_splits.py
```

### 6. 重跑 Phase 6C 正式評估與獨立重算
```bash
source scripts/env.sh
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python -u scripts/run_phase6c_n3dv.py
python scripts/recompute_phase6c.py
```

### 7. 重新生成圖表與最終 Word 論文
```bash
source scripts/env.sh
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python scripts/generate_final_figures.py
python scripts/build_final_docx.py
# 若於 Windows 安裝 Microsoft Word（更新目錄頁碼並匯出 PDF）：
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/update_and_export_word.ps1
```

---

## 最終 Word 論文
位於 [`final_report/`](final_report/)：
- [`Video_Process_Final_Project_ZH-TW.docx`](final_report/Video_Process_Final_Project_ZH-TW.docx)（繁體中文，12 頁，`標楷體` + `Times New Roman`）
- [`Video_Process_Final_Project_EN.docx`](final_report/Video_Process_Final_Project_EN.docx)（英文，12 頁，`Times New Roman` + `標楷體` 中文姓名）

---

## 致謝與主要參考文獻
- **NoPo4D**: Balice et al., *"No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos"*, NeurIPS 2026 ([arXiv:2605.22190](https://arxiv.org/abs/2605.22190))
- **SharpTimeGS**: Liao et al., *"SharpTimeGS: Sharp and Stable Dynamic Gaussian Splatting via Lifespan Modulation"*, 2026 ([arXiv:2602.02989](https://arxiv.org/abs/2602.02989))
- **ClipGStream**: Liang et al., *"ClipGStream: Clip-Stream Gaussian Splatting for Any Length and Any Motion Multi-View Dynamic Scene Reconstruction"*, CVPR 2026 ([arXiv:2604.13746](https://arxiv.org/abs/2604.13746))
- **Neural 3D Video (N3DV)**: Li et al., *"Neural 3D Video Synthesis from Multi-view Video"*, CVPR 2022（CC BY-NC 4.0）
- **gsplat**: Ye et al., *"gsplat: An Open-Source Library for Gaussian Splatting"* ([arXiv:2409.06765](https://arxiv.org/abs/2409.06765))

## 授權
本專案原創程式碼、實驗結果與報告目前為 **All Rights Reserved（保留所有權利）**，未經著作權人書面同意不得複製、修改、散佈或再利用；詳見 [LICENSE](LICENSE)。第三方資料集與上游套件沿用各自原有授權。
