"""Phase 6 Task 1: Recompute TRUE same-beta paired tables from Phase 5.4 raw_runs.csv.

Also checks V3-B shared-Gumbel deltas against `v3b_s_a0.0` (not random_gpu_b0.0).
Saves outputs to results/phase6/recompute_phase54/.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

ROOT = Path("/mnt/e/VP")
RAW_54 = ROOT / "results" / "phase5_review" / "raw_runs.csv"
OUT_DIR = ROOT / "results" / "phase6" / "recompute_phase54"


def paired_row(label: str, items_a: list[dict], items_b: list[dict], metrics: tuple[str, ...]) -> tuple[dict, str]:
    by_a = {int(r["seed"]): r for r in items_a}
    by_b = {int(r["seed"]): r for r in items_b}
    seeds = sorted(set(by_a.keys()) & set(by_b.keys()))
    assert len(seeds) == 10, f"Expected 10 paired seeds for {label}, got {len(seeds)}"
    t_crit = float(sp_stats.t.ppf(0.975, df=len(seeds) - 1))

    out = {"comparison": label, "n_seeds": len(seeds)}
    cols = []
    for m in metrics:
        diffs = np.array([float(by_a[s][m]) - float(by_b[s][m]) for s in seeds], dtype=np.float64)
        mu = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1))
        half = t_crit * sd / math.sqrt(len(diffs))
        wins = int(np.sum(diffs > 0.0))
        out[f"d_{m}_mean"] = round(mu, 6)
        out[f"d_{m}_std"] = round(sd, 6)
        out[f"d_{m}_ci_lo"] = round(mu - half, 6)
        out[f"d_{m}_ci_hi"] = round(mu + half, 6)
        out[f"d_{m}_wins"] = wins
        cols.append(f"{mu:+.3f} [{mu-half:+.3f}, {mu+half:+.3f}] ({wins}/10)")
    md_line = f"| {label} | " + " | ".join(cols) + " |"
    return out, md_line


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(RAW_54.open(encoding="utf-8")))
    by_m: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(r)

    metrics = ("fid_psnr", "fid_psnr_dyn", "rec_psnr", "rec_psnr_dyn")

    # 1. TRUE same-beta paired comparisons (voxel/tile16 vs random_gpu AT THE SAME BETA)
    same_beta_rows = []
    same_beta_md = [
        "# Phase 5.4 True Same-β Paired Comparisons (10 paired seeds)",
        "",
        "| Comparison (A − B) | ΔFid PSNR [95% CI] (wins) | ΔDyn Fid [95% CI] (wins) | ΔRec PSNR [95% CI] (wins) | ΔDyn Rec [95% CI] (wins) |",
        "|---|---|---|---|---|",
    ]
    for beta in ("0.0", "0.25", "0.5", "1.0"):
        for smp in ("v3a_tile16", "voxel_random_0.02"):
            a_name = f"{smp}_b{beta}"
            b_name = f"random_gpu_b{beta}"
            d, line = paired_row(f"{a_name} − {b_name}", by_m[a_name], by_m[b_name], metrics)
            same_beta_rows.append(d)
            same_beta_md.append(line)
        # Also voxel vs tile16 at same beta
        d2, line2 = paired_row(f"voxel_random_0.02_b{beta} − v3a_tile16_b{beta}", by_m[f"voxel_random_0.02_b{beta}"], by_m[f"v3a_tile16_b{beta}"], metrics)
        same_beta_rows.append(d2)
        same_beta_md.append(line2)

    write_csv(OUT_DIR / "same_beta_paired.csv", same_beta_rows)
    (OUT_DIR / "same_beta_paired.md").write_text("\n".join(same_beta_md) + "\n", encoding="utf-8")

    # 2. V3-B shared-Gumbel paired comparisons vs v3b_s_a0.0
    v3b_rows = []
    v3b_md = [
        "# Phase 5.4 V3-B Shared-Gumbel Paired Comparisons vs α=0 (10 paired seeds)",
        "",
        "| Comparison (A − B) | ΔFid PSNR [95% CI] (wins) | ΔDyn Fid [95% CI] (wins) | ΔRec PSNR [95% CI] (wins) | ΔDyn Rec [95% CI] (wins) |",
        "|---|---|---|---|---|",
    ]
    for a_name in ("v3b_s_motion_a0.5", "v3b_s_life_a0.5", "v3b_s_ml_a0.5", "v3b_s_ml_a1.0"):
        d, line = paired_row(f"{a_name} − v3b_s_a0.0", by_m[a_name], by_m["v3b_s_a0.0"], metrics)
        v3b_rows.append(d)
        v3b_md.append(line)
    # Direct life vs motion and ml vs life
    for a_name, b_name in (("v3b_s_life_a0.5", "v3b_s_motion_a0.5"), ("v3b_s_ml_a0.5", "v3b_s_life_a0.5"), ("v3b_s_ml_a0.5", "v3b_s_motion_a0.5")):
        d, line = paired_row(f"{a_name} − {b_name}", by_m[a_name], by_m[b_name], metrics)
        v3b_rows.append(d)
        v3b_md.append(line)

    write_csv(OUT_DIR / "v3b_shared_paired.csv", v3b_rows)
    (OUT_DIR / "v3b_shared_paired.md").write_text("\n".join(v3b_md) + "\n", encoding="utf-8")

    print("\n".join(same_beta_md))
    print()
    print("\n".join(v3b_md))


if __name__ == "__main__":
    main()
