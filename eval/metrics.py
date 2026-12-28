"""Shared validation metrics for AeroTwin PINN vs reference comparisons."""

from __future__ import annotations

import numpy as np


def compute_regression_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MaxAE, and Relative L2 (%) between pred and ref arrays."""
    pred_arr = np.asarray(pred, dtype=np.float64).ravel()
    ref_arr = np.asarray(ref, dtype=np.float64).ravel()
    if pred_arr.shape != ref_arr.shape:
        raise ValueError(f"Shape mismatch: pred {pred_arr.shape} vs ref {ref_arr.shape}")

    diff = pred_arr - ref_arr
    abs_diff = np.abs(diff)
    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean(diff**2)))
    max_ae = float(np.max(abs_diff))

    ref_norm = float(np.linalg.norm(ref_arr))
    rel_l2_pct = float(np.linalg.norm(diff) / ref_norm * 100.0) if ref_norm > 1e-15 else 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "max_ae": max_ae,
        "rel_l2_pct": rel_l2_pct,
    }
