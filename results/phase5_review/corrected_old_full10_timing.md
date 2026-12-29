# Old `full10_raw.csv` Corrected Timing Summary (NA-safe)

> 註：舊 `full10` 僅在 `s ∈ {0, 1}` 實際量測剪枝時間（`n_timed_seeds = 2`），其餘 8 個 seed 未測卻誤補 `0.0`，導致原 `full10_summary.md` 平均被縮小為 `1/5`。以下為只計 `timing_measured == True` 的更正表：

| Method | n_total_seeds | n_timed_seeds | Prune med ms (timed mean) | Breakeven fr (timed mean) | Untimed marked NA |
|---|---:|---:|---:|---:|---:|
| random_cpu | 10 | 2 | 42.03 | 9.35 | 8 |
| random_gpu | 10 | 2 | 6.71 | 1.40 | 8 |
| v3a_tile16 | 10 | 2 | 9.35 | 2.10 | 8 |
| v3a_tile8 | 10 | 2 | 11.20 | 3.75 | 8 |
| v3b_ml_a0.5 | 10 | 2 | 8.50 | 1.85 | 8 |
| v3b_motion_a0.5 | 10 | 2 | 8.00 | 1.90 | 8 |
| v3c_t16_ml_a0.5 | 10 | 2 | 10.51 | 2.10 | 8 |
| v3c_t16_mot_a0.5 | 10 | 2 | 9.98 | 2.10 | 8 |
| v3d_t16_b0.5 | 10 | 2 | 10.01 | 2.20 | 8 |
| v3d_t16_b1.0 | 10 | 2 | 9.71 | 2.00 | 8 |
