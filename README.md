# NoPo4D Post-Inference Gaussian Pruning

**Rendering Efficiency and Novel-View Quality Trade-Offs of Post-Inference Gaussian Pruning on NoPo4D**  
*(Video Process Final Project — Reproducible Research Repository)*

> **Authors**: `615415026 陳澤平` · `615415159 王仁楷` · `614410166 范光輝`  
> **繁體中文摘要**：本研究針對預訓練動態 4D 高斯潑濺模型 **NoPo4D**（凍結權重、不重訓、不改上游原始碼），實作並驗證一套推論後 **3D 時空 Voxel 配額隨機剪枝與基礎透明度補償方法（`voxel_random_0.02_b0.25`）**。於 N3DV v1.0 三個場景、嚴格保留視角 `cam00` 與正確 448px 標定內參 `test_K_cal` 下，剪掉 30% Gaussians 可將純渲染速度提升 **+43.16%**（`137.34 → 195.80 FPS`）、隔離峰值 VRAM 下降 **19.40%**，並完全消除全域 `effective_opacity` 剪枝造成的白洞崩潰（較其高 **+3.072 dB**）。保留視角 GT PSNR 則由 `16.047` 降至 `15.285 dB`（`−0.762 dB`），尚未達 `≤ 0.3 dB` 原訂驗收門檻；平均約 **5.89 幀**回收單次剪枝成本（`11.73 ms`）。

---

## Pipeline Overview

![Pipeline](results/final_report_qa/figures/fig1_pipeline_en.png)

## Visual Comparison (Held-Out `cam00`, Exact 448px `test_K_cal`)

![Qualitative](results/final_report_qa/figures/fig2_qualitative_en.png)

---

## Headline Results (Phase 6C — Official Voxelized NoPo4D, `r = 30%`)

Evaluated on 3 N3DV v1.0 scenes (`coffee_martini`, `cut_roasted_beef`, `flame_steak`), 5 non-overlapping 4-frame clips per scene (**15 clips**), strictly held-out `cam00` rendered with verified 448×448 pixel-unit calibrated intrinsics (`test_K_cal`), Umeyama Sim(3) fitted **solely** on the 4 input camera centers, **10 paired seeds (`0–9`)** (**630 quality rows**, **600 raw timing rows**):

| Method (Samples) | GT PSNR ↑ | Δ vs Unpruned | Dynamic GT PSNR ↑ | SSIM ↑ | LPIPS ↓ | Fid PSNR |
|---|---:|---:|---:|---:|---:|---:|
| Unpruned (`n=15`) | 16.047 | +0.000 | 13.801 | 0.5205 | 0.2432 | — |
| **`voxel_random_0.02_b0.25` (`n=150`)** | **15.285** | **−0.762** | **13.058** | **0.4930** | **0.2992** | **28.68** |
| `random_gpu_b0.25` (`n=150`) | 15.266 | −0.781 | 13.051 | 0.4921 | 0.3010 | 28.59 |
| `voxel_random_0.02_b0.0` (`n=150`) | 15.113 | −0.934 | 12.669 | 0.4897 | 0.3038 | 27.61 |
| `random_gpu_b0.0` (`n=150`) | 15.095 | −0.952 | 12.663 | 0.4889 | 0.3056 | 27.53 |
| `effective_opacity` (`n=15`) | 12.213 | −3.834 | 11.247 | 0.4154 | 0.3731 | 15.54 |

### Direct N3DV 15-Clip Performance & Acceptance Checklist (`r = 30%`, 4 Views `cam00`)

| Criterion | Measured Value | Target | Status |
|---|---|---|:---:|
| Gaussian pruning ratio | `30.00%` (`70.00%` retained, all 12 fields sliced) | `= 30%` | Pass |
| Pure-render FPS gain (per-clip mean) | `137.34 → 195.80 FPS` (`+43.16%`)* | `≥ +20%` | Pass |
| Isolated peak allocated VRAM | `5970 → 4812 MB` (`−19.40%`) | `≥ −15%` | Pass |
| 3-scene held-out GT PSNR loss | `−0.762 dB` (`95% CI [−1.301, −0.223]`, `df=2`) | `≤ 0.300 dB` | **Fail** |
| 4-frame prune+render vs unpruned | `31.10 vs 29.25 ms` (faster on `1/15` clips) | Cost disclosure | `~5.89` fr break-even |

*\*Mean of per-clip relative speedups (ratio of mean FPS is `+42.56%`). One-time pruning takes `11.73 ms` median.*

![Performance](results/final_report_qa/figures/fig5_perf_en.png)

### Key Scientific Takeaways
- **Why global `effective_opacity` fails**: On white-background (`[1,1,1]`) feed-forward NoPo4D outputs, dark/low-texture surfaces rely on overlapping low-opacity Gaussians; global top-K wipes out entire regions (`6.16%–9.85%` empty 16×16 tiles in dev diagnostics), collapsing held-out GT PSNR to `12.213 dB`.
- **Independent component gains** (same-index / same-β ablations): Opacity compensation (`β=0.25`) contributes **`+0.172 dB`** GT PSNR (**`+0.389 dB`** dynamic); 3D spatio-temporal voxel stratification contributes **`+0.019 dB`** GT PSNR (**`+0.007 dB`** dynamic).
- **Important nuance**: The finalized candidate `voxel_random_0.02_b0.25` does **not** use velocity or lifespan weighting (those were explored only in early single-scene development, not in Phase 6C).
- **Limitations**: All three N3DV scenes share one kitchen environment (`df=2`); `cam00` is an edge extrapolation view; `base opacity` compensation precedes `compute_marginal_t` and `opacity_sh` clamping.

---

## Repository Structure

```text
.
├── nopo4d_prune/                # Standalone pruning, scoring, rendering, metrics & CLI package
│   ├── io.py                    # Cache I/O, batch=1 guard, tensor byte accounting
│   ├── pruner.py                # Physical slicing of all 12 Gaussian fields
│   ├── scoring.py               # Validity filter, threshold_001, opacity, effective_opacity, Plan A
│   ├── v2_voxel.py              # 3D spatio-temporal voxel-hash local quota (v2)
│   ├── v3_distribution.py       # V3-A stratified, V3-B Gumbel-Top-K, V3-D opacity compensation
│   ├── renderer.py              # Official Decoder4DGS wrapper (unchanged upstream)
│   ├── metrics.py               # PSNR, dynamic PSNR, SSIM, LPIPS-Alex
│   ├── multiview_eval.py        # Split validator, zero-leakage guard, Umeyama Sim(3)
│   └── distribution_analysis.py # Parameter quantiles & tile-emptiness diagnostics
├── scripts/                     # Reproducible benchmark, evaluation, figure & DOCX scripts
├── tests/                       # 55 pytest unit & regression tests
├── env/                         # Pinned pip freeze, CUDA/GPU metadata, upstream commit SHAs
├── results/
│   ├── phase5_v3/               # Early dev exploration (assets/examples, cook_spinach)
│   ├── phase5_review/           # Phase 5.4 bracketed audit & NA-safe corrections
│   ├── phase6/                  # Official voxelized dev verification & true same-β tables
│   ├── phase6b/                 # Frozen N3DV splits (frozen_splits.json) & initial 5-seed run
│   ├── phase6c/                 # Final corrected 10-seed N3DV evaluation (630 + 600 rows)
│   └── final_report_qa/figures/ # Publication-grade localized figures (ZH-TW & EN)
├── final_report/                # Final editable Word papers (ZH-TW & EN, 12 pages each)
├── PHASE6C_REPORT.md            # Detailed Phase 6C technical report
├── STATUS.md                    # Complete project progression log
└── LICENSE                      # MIT License (+ third-party notices)
```

---

## Full Reproduction Guide (WSL2 Ubuntu + NVIDIA GPU)

### 1. Tested Environment
- **OS**: WSL2 Ubuntu 24.04.4 LTS (`6.18.33.2-microsoft-standard-WSL2`)
- **GPU**: NVIDIA GeForce RTX 5090 32GB (`sm_120`, driver `610.88`)
- **Toolchain**: Python `3.12.3`, PyTorch `2.11.0+cu128`, user-space CUDA Toolkit `12.8.93` (`~/cuda128`, no sudo/driver changes), `gsplat 1.5.3` (JIT compiled for `sm_120`), `torch-scatter 2.1.2+pt211cu128` (isolated overlay), `numpy 1.26.4`

### 2. Clone Upstream NoPo4D (Pinned Commit)
```bash
mkdir -p upstream
git clone --recursive https://github.com/bralani/NoPo4D.git upstream/NoPo4D
git -C upstream/NoPo4D checkout b9fd9bb1b89c1abbbb94a0d03a542b192d125843
git -C upstream/NoPo4D submodule update --init --recursive
```
Pretrained checkpoint (auto-downloaded via HuggingFace): `bralani01/nopo4d` @ revision `21791fbf73c63b5e96f0ae95d21097bd643a8b11`.

### 3. Setup Python Environment & Isolated `torch-scatter` Overlay
```bash
# Install uv and create isolated venv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv ~/venvs/nopo4d --python 3.12

# Install PyTorch cu128 (native sm_120 support) and dependencies
uv pip install --python ~/venvs/nopo4d/bin/python --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python ~/venvs/nopo4d/bin/python -r env/pip_freeze.txt

# Optional: isolated torch-scatter overlay enabling official NoPo4D voxelizer
mkdir -p ~/venvs/scatter_overlay
uv pip install --no-deps --target ~/venvs/scatter_overlay --python ~/venvs/nopo4d/bin/python \
  torch-scatter -f https://data.pyg.org/whl/torch-2.11.0+cu128.html
```
See `scripts/env.sh` for setting `CUDA_HOME`, `CPATH`, `TORCH_CUDA_ARCH_LIST=12.0`, and `PYTHONPATH`.

### 4. Verify CUDA, `gsplat`, and Unit Tests (55/55)
```bash
source scripts/env.sh
python scripts/test_cuda_gsplat.py
pytest -v tests/
```

### 5. Download N3DV v1.0 (Optional — Non-Commercial Research, CC BY-NC 4.0)
Only the 3 non-overlapping scenes (`coffee_martini`, `cut_roasted_beef`, `flame_steak`, total `~3.53 GB`) are used (`cook_spinach` is excluded due to suspected overlap with `upstream/NoPo4D/assets/examples`).
```bash
bash scripts/download_n3dv.sh   # Downloads to data/N3DV/ and verifies SHA-256 checksums
python scripts/prepare_n3dv_splits.py
```

### 6. Reproduce Phase 6C Formal Evaluation & Independent Recomputation
```bash
source scripts/env.sh
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python -u scripts/run_phase6c_n3dv.py
python scripts/recompute_phase6c.py
```

### 7. Regenerate Final Figures & Editable Word Reports
```bash
source scripts/env.sh
PYTHONPATH=$HOME/venvs/scatter_overlay:$PYTHONPATH python scripts/generate_final_figures.py
python scripts/build_final_docx.py
# On Windows with Microsoft Word installed (updates TOC & exports PDF previews):
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/update_and_export_word.ps1
```

---

## Final Word Reports
Located in [`final_report/`](final_report/):
- [`Video_Process_Final_Project_ZH-TW.docx`](final_report/Video_Process_Final_Project_ZH-TW.docx) (Traditional Chinese, 12 pages, `標楷體` + `Times New Roman`)
- [`Video_Process_Final_Project_EN.docx`](final_report/Video_Process_Final_Project_EN.docx) (Academic English, 12 pages, `Times New Roman` + `標楷體` for author names)

---

## Acknowledgements & Key References
- **NoPo4D**: Balice et al., *"No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos"*, NeurIPS 2026 ([arXiv:2605.22190](https://arxiv.org/abs/2605.22190)).
- **SharpTimeGS**: Liao et al., *"SharpTimeGS: Sharp and Stable Dynamic Gaussian Splatting via Lifespan Modulation"*, 2026 ([arXiv:2602.02989](https://arxiv.org/abs/2602.02989)).
- **ClipGStream**: Liang et al., *"ClipGStream: Clip-Stream Gaussian Splatting for Any Length and Any Motion Multi-View Dynamic Scene Reconstruction"*, CVPR 2026 ([arXiv:2604.13746](https://arxiv.org/abs/2604.13746)).
- **Neural 3D Video (N3DV)**: Li et al., *"Neural 3D Video Synthesis from Multi-view Video"*, CVPR 2022 (CC BY-NC 4.0).
- **gsplat**: Ye et al., *"gsplat: An Open-Source Library for Gaussian Splatting"* ([arXiv:2409.06765](https://arxiv.org/abs/2409.06765)).

## License
Original code in this repository is released under the [MIT License](LICENSE). Third-party datasets and upstream repositories remain under their respective licenses.
