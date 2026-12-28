"""Quantitative evaluation metrics and automated validation against FD references."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import torch

from pinn.config import PhysicsConfig
from pinn.physics import pde_residual
from reference.fd1d import FDSolution

FieldFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ErrorMetrics:
    """Summary accuracy metrics comparing prediction against reference."""

    rel_l2_pct: float
    mae: float
    rmse: float
    max_abs_error: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class ResidualStats:
    """Distribution statistics of absolute PDE residuals."""

    mean_abs: float
    rms: float
    max_abs: float
    p95_abs: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_error_metrics(pred: np.ndarray, ref: np.ndarray) -> ErrorMetrics:
    """Compute relative L2 (%), MAE, RMSE, and max absolute error between arrays."""
    pred_arr = np.asarray(pred, dtype=np.float64)
    ref_arr = np.asarray(ref, dtype=np.float64)
    if pred_arr.shape != ref_arr.shape:
        raise ValueError(
            f"Shape mismatch between prediction {pred_arr.shape} and reference {ref_arr.shape}"
        )
    if pred_arr.size == 0:
        raise ValueError("Cannot compute error metrics on empty arrays")
    if not (np.all(np.isfinite(pred_arr)) and np.all(np.isfinite(ref_arr))):
        raise ValueError("Prediction and reference arrays must contain only finite values")

    diff = pred_arr - ref_arr
    abs_diff = np.abs(diff)
    ref_norm = float(np.linalg.norm(ref_arr))
    if ref_norm == 0.0:
        rel_l2_pct = 0.0 if float(np.linalg.norm(diff)) == 0.0 else float("inf")
    else:
        rel_l2_pct = float(np.linalg.norm(diff) / ref_norm * 100.0)

    return ErrorMetrics(
        rel_l2_pct=rel_l2_pct,
        mae=float(np.mean(abs_diff)),
        rmse=float(np.sqrt(np.mean(diff**2))),
        max_abs_error=float(np.max(abs_diff)),
    )


def compute_residual_stats(residuals: np.ndarray | torch.Tensor) -> ResidualStats:
    """Compute summary statistics of absolute PDE/BC residual values."""
    if isinstance(residuals, torch.Tensor):
        res_arr = residuals.detach().cpu().numpy().astype(np.float64)
    else:
        res_arr = np.asarray(residuals, dtype=np.float64)
    if res_arr.size == 0:
        raise ValueError("Cannot compute residual stats on an empty array")
    if not np.all(np.isfinite(res_arr)):
        raise ValueError("Residuals must contain only finite values")

    abs_res = np.abs(res_arr)
    return ResidualStats(
        mean_abs=float(np.mean(abs_res)),
        rms=float(np.sqrt(np.mean(res_arr**2))),
        max_abs=float(np.max(abs_res)),
        p95_abs=float(np.percentile(abs_res, 95)),
    )


def interpolate_fd_at_time(ref: FDSolution, t_val: float) -> np.ndarray:
    """Linearly interpolate a reference FD temperature profile at any time t_val."""
    if t_val < float(ref.t[0]) or t_val > float(ref.t[-1]):
        raise ValueError(
            f"Requested time t={t_val} outside reference range [{ref.t[0]}, {ref.t[-1]}]"
        )
    idx = int(np.searchsorted(ref.t, t_val, side="left"))
    if idx == 0:
        return ref.theta[0].copy()
    if idx >= len(ref.t):
        return ref.theta[-1].copy()
    t0 = float(ref.t[idx - 1])
    t1 = float(ref.t[idx])
    if abs(t1 - t0) < 1e-15:
        return ref.theta[idx].copy()
    alpha = (t_val - t0) / (t1 - t0)
    return (1.0 - alpha) * ref.theta[idx - 1] + alpha * ref.theta[idx]


def evaluate_model_on_grid(
    model: FieldFn,
    x: np.ndarray,
    t: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    """Evaluate a PINN model on a 2D (t, x) grid and return shape (len(t), len(x))."""
    if device is None:
        if isinstance(model, torch.nn.Module):
            device = next(model.parameters()).device
        else:
            device = torch.device("cpu")

    was_training = model.training if isinstance(model, torch.nn.Module) else False
    if isinstance(model, torch.nn.Module):
        model.eval()

    grid_t, grid_x = np.meshgrid(t, x, indexing="ij")
    x_tensor = torch.tensor(grid_x.reshape(-1, 1), dtype=torch.float32, device=device)
    t_tensor = torch.tensor(grid_t.reshape(-1, 1), dtype=torch.float32, device=device)

    with torch.no_grad():
        pred = model(x_tensor, t_tensor).cpu().numpy().reshape(len(t), len(x))

    if isinstance(model, torch.nn.Module) and was_training:
        model.train()
    return pred


def evaluate_against_reference(
    model: FieldFn,
    ref: FDSolution,
    physics: PhysicsConfig,
    eval_times: list[float] | None = None,
    residual_nx: int = 50,
    residual_nt: int = 50,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run full quantitative validation of a PINN against an FD reference solution."""
    if device is None:
        if isinstance(model, torch.nn.Module):
            device = next(model.parameters()).device
        else:
            device = torch.device("cpu")

    times = eval_times if eval_times is not None else [0.1, 0.3, 0.6, float(ref.t[-1])]
    time_arr = np.array(times, dtype=np.float64)

    pred_slices = evaluate_model_on_grid(model, ref.x, time_arr, device=device)
    ref_slices = np.stack([interpolate_fd_at_time(ref, float(tv)) for tv in times], axis=0)

    per_time: dict[str, dict[str, float]] = {}
    for i, tv in enumerate(times):
        metrics = compute_error_metrics(pred_slices[i], ref_slices[i])
        per_time[f"{tv:.4g}"] = metrics.to_dict()

    # Aggregate across all requested evaluation times
    aggregate = compute_error_metrics(pred_slices, ref_slices)

    # Space-time PDE residual statistics on a uniform interior grid
    was_training = model.training if isinstance(model, torch.nn.Module) else False
    if isinstance(model, torch.nn.Module):
        model.eval()
    xs = torch.linspace(physics.x_min, physics.x_max, residual_nx, device=device)
    ts = torch.linspace(0.0, physics.t_max, residual_nt, device=device)
    gx, gt = torch.meshgrid(xs, ts, indexing="ij")
    res = pde_residual(model, gx.reshape(-1, 1), gt.reshape(-1, 1), physics)
    res_stats = compute_residual_stats(res)
    if isinstance(model, torch.nn.Module) and was_training:
        model.train()

    final_key = f"{times[-1]:.4g}"
    return {
        "final_time": float(times[-1]),
        "final_rel_l2_pct": per_time[final_key]["rel_l2_pct"],
        "aggregate": aggregate.to_dict(),
        "per_time": per_time,
        "pde_residual": res_stats.to_dict(),
        "reference_method": ref.method,
    }
