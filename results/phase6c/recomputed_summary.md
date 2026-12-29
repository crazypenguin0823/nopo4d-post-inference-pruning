# Phase 6C Independent Recomputation Summary (`test_K_cal`, 10 seeds, 3 scenes equal-weight)

| Method | GT PSNR | Δ vs Unpruned | GT Dyn PSNR | GT SSIM | GT LPIPS | Fid PSNR | Dyn Fid |
|---|---:|---:|---:|---:|---:|---:|---:|
| effective_opacity | 12.213 | -3.834 | 11.247 | 0.4154 | 0.3731 | 15.54 | 16.46 |
| random_gpu_b0.0 | 15.095 | -0.952 | 12.663 | 0.4889 | 0.3056 | 27.53 | 24.05 |
| random_gpu_b0.25 | 15.266 | -0.781 | 13.051 | 0.4921 | 0.3010 | 28.59 | 26.30 |
| unpruned | 16.047 | +0.000 | 13.801 | 0.5205 | 0.2432 | 100.00 | 100.00 |
| voxel_random_0.02_b0.0 | 15.113 | -0.934 | 12.669 | 0.4897 | 0.3038 | 27.61 | 24.10 |
| voxel_random_0.02_b0.25 | 15.285 | -0.762 | 13.058 | 0.4930 | 0.2992 | 28.68 | 26.40 |

## Scene-Level Paired Deltas (n=3 scenes, df=2; exploratory small sample!)

| Comparison | ΔGT PSNR [95% CI] | ΔGT Dyn [95% CI] |
|---|---|---|
| voxel_random_0.02_b0.25 − unpruned | -0.762 [-1.301, -0.223] | -0.742 [-1.840, +0.356] |
| voxel_random_0.02_b0.25 − random_gpu_b0.25 | +0.019 [-0.001, +0.039] | +0.007 [-0.005, +0.019] |
| voxel_random_0.02_b0.25 − random_gpu_b0.0 | +0.190 [-0.012, +0.393] | +0.395 [-0.114, +0.904] |
| voxel_random_0.02_b0.25 − voxel_random_0.02_b0.0 | +0.172 [-0.014, +0.358] | +0.389 [-0.109, +0.887] |
| random_gpu_b0.25 − random_gpu_b0.0 | +0.171 [-0.013, +0.355] | +0.388 [-0.110, +0.886] |
| voxel_random_0.02_b0.25 − effective_opacity | +3.072 [+2.247, +3.898] | +1.811 [-1.073, +4.695] |

## Direct N3DV 15-Clip Timing & Peak VRAM (Unpruned vs `voxel_random_0.02_b0.25`)

- Unpruned 4-view render FPS (mean 15 clips): **137.34 FPS**
- `voxel_random_0.02_b0.25` 4-view render FPS: **195.80 FPS** (**+43.16%**)
- Isolated peak VRAM allocated saving: **19.40%**
- One-time prune median: **11.73 ms** | prune+render 4v: **31.10 ms** | encode (no I/O): **1121.1 ms**
- Break-even frames: **5.89 frames** (range 4.4–15.9)
