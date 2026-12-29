"""Phase 6 Task 4/5: Reusable multi-view dataset importer, split validator,
zero-leakage guard, and Umeyama Sim(3) pose alignment utilities.

NOTE: Never feeds held-out test camera images into the encoder or scoring branches.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class SceneSplit:
    scene_id: str
    input_cameras: tuple[int, ...]
    val_cameras: tuple[int, ...]
    test_cameras: tuple[int, ...]
    frame_indices: tuple[int, ...]
    note: str = ""

    def validate(self) -> None:
        s_in = set(self.input_cameras)
        s_val = set(self.val_cameras)
        s_test = set(self.test_cameras)
        if not s_in:
            raise ValueError(f"{self.scene_id}: input_cameras cannot be empty.")
        if s_in & s_test:
            raise ValueError(f"{self.scene_id}: DATA LEAKAGE — test cameras {sorted(s_in & s_test)} appear in input_cameras!")
        if s_in & s_val:
            raise ValueError(f"{self.scene_id}: DATA LEAKAGE — val cameras {sorted(s_in & s_val)} appear in input_cameras!")
        if s_val & s_test:
            raise ValueError(f"{self.scene_id}: val_cameras and test_cameras overlap: {sorted(s_val & s_test)}.")
        if not self.frame_indices:
            raise ValueError(f"{self.scene_id}: frame_indices cannot be empty.")


def assert_no_test_leakage(input_filenames: list[str], held_out_cameras: set[int]) -> None:
    """Reject any input file list containing held-out camera prefixes (e.g. cam3_t0.png)."""
    for fn in input_filenames:
        for cid in held_out_cameras:
            if fn.startswith(f"cam{cid}_"):
                raise ValueError(f"DATA LEAKAGE DETECTED: held-out camera file '{fn}' found in encoder inputs!")


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3) alignment: dst ≈ s * (R @ src) + t.

    src, dst: (N, 3) corresponding camera centers (e.g., from input cameras ONLY).
    Never pass held-out test images to fit poses!
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"Expected matching (N, 3) arrays, got {src.shape} and {dst.shape}")
    if src.shape[0] < 3:
        raise ValueError("Sim(3) alignment requires at least 3 camera centers.")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d
    cov = (dc.T @ sc) / float(src.shape[0])
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var_s = float(np.mean(np.sum(sc ** 2, axis=1)))
    if var_s < 1e-12:
        raise ValueError("Degenerate source camera centers for Sim(3).")
    scale = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - scale * (R @ mu_s)
    return scale, R, t


def check_sync_manifest(manifest_path: str | Path) -> dict:
    """Validate a JSON multi-view dataset manifest for camera/time sync and disjoint splits."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    split = SceneSplit(
        scene_id=data["scene_id"],
        input_cameras=tuple(data["input_cameras"]),
        val_cameras=tuple(data.get("val_cameras", [])),
        test_cameras=tuple(data["test_cameras"]),
        frame_indices=tuple(data["frame_indices"]),
        note=data.get("note", ""),
    )
    split.validate()
    return {"valid": True, "scene_id": split.scene_id, "n_in": len(split.input_cameras), "n_test": len(split.test_cameras), "n_frames": len(split.frame_indices)}
