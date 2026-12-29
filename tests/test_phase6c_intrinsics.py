"""Phase 6C unit test: Verify exact center-crop + resize normalized intrinsics projection."""

from __future__ import annotations

import numpy as np
import pytest


def project_point_full(X: np.ndarray, h: float, w: float, f: float) -> tuple[float, float]:
    # Standard pinhole at original image center (w/2, h/2)
    u = f * (X[0] / X[2]) + w * 0.5
    v = f * (X[1] / X[2]) + h * 0.5
    return u, v


def project_point_pixel_cropped_resized(X: np.ndarray, h: float, w: float, f: float, out_size: int = 448) -> tuple[float, float]:
    sq = min(h, w)
    s = float(out_size) / sq
    K = np.array([[f * s, 0.0, out_size * 0.5], [0.0, f * s, out_size * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    p = K @ (X / X[2])
    return float(p[0]), float(p[1])


def test_center_crop_normalized_intrinsics_exact():
    h, w, f, out_size = 2028.0, 2704.0, 1650.0, 448
    sq = min(h, w)
    sy, sx = (h - sq) * 0.5, (w - sq) * 0.5

    for X in (
        np.array([0.0, 0.0, 2.0]),
        np.array([0.4, -0.3, 2.0]),
        np.array([-0.5, 0.6, 3.5]),
    ):
        u_full, v_full = project_point_full(X, h, w, f)
        u_crop_px = ((u_full - sx) / sq) * out_size
        v_crop_px = ((v_full - sy) / sq) * out_size
        u_k, v_k = project_point_pixel_cropped_resized(X, h, w, f, out_size)
        assert np.isclose(u_k, u_crop_px, atol=1e-9)
        assert np.isclose(v_k, v_crop_px, atol=1e-9)
