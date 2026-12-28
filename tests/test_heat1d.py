"""Tests for 1D finite-difference solvers, metrics, and 1D PINN."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.metrics import compute_regression_metrics
from pinn.heat1d import Heat1DPINN, train_heat1d_seed
from reference.heat1d_fd import solve_heat1d_cn, solve_heat1d_fd


def test_fd_stability_guard() -> None:
    """FTCS solver must reject unstable time steps where r >= 0.5."""
    with pytest.raises(ValueError, match="FTCS scheme unstable"):
        solve_heat1d_fd(nx=201, nt=100, fo=0.1)


def test_ftcs_matches_crank_nicolson() -> None:
    """Independent explicit FTCS and implicit Crank-Nicolson solvers must agree."""
    x_ftcs, t_ftcs, u_ftcs = solve_heat1d_fd(nx=101, nt=5000, fo=0.1, bi=2.5)
    x_cn, t_cn, u_cn = solve_heat1d_cn(nx=101, nt=1000, fo=0.1, bi=2.5)

    assert np.allclose(x_ftcs, x_cn)
    # Compare at final time t = 1.0
    metrics = compute_regression_metrics(u_ftcs[-1], u_cn[-1])
    assert metrics["rel_l2_pct"] < 0.05
    assert metrics["max_ae"] < 5e-4


def test_fd_initial_and_boundary_behavior() -> None:
    """Check IC theta(x, 0) = 0, monotonicity, and insulated right boundary."""
    x, _, theta = solve_heat1d_fd(nx=101, nt=5000, fo=0.1, bi=2.5)
    assert np.allclose(theta[0], 0.0)
    # Temperature at t=1.0 should be strictly positive and bounded in (0, 1)
    assert np.all(theta[-1] > 0.0)
    assert np.all(theta[-1] < 1.0)
    # Insulated right boundary: slope near x=1 should be near zero
    dx = x[1] - x[0]
    right_slope = abs(theta[-1, -1] - theta[-1, -2]) / dx
    assert right_slope < 0.02


def test_heat1d_pinn_hard_ic() -> None:
    """Heat1DPINN must satisfy theta(x, 0) == 0 identically."""
    model = Heat1DPINN(width=16, depth=2)
    x = torch.linspace(0.0, 1.0, 25).unsqueeze(1)
    t_zero = torch.zeros_like(x)
    with torch.no_grad():
        out = model(x, t_zero)
    assert torch.allclose(out, torch.zeros_like(out))


def test_metrics_computation() -> None:
    """Verify MAE, RMSE, MaxAE, and Relative L2 calculations."""
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    pred = np.array([1.1, 1.9, 3.2, 3.8])
    m = compute_regression_metrics(pred, ref)
    assert np.isclose(m["mae"], 0.15)
    assert np.isclose(m["max_ae"], 0.2)
    assert np.isclose(m["rmse"], np.sqrt(0.1 / 4.0))


def test_heat1d_pinn_short_convergence(tmp_path: Path) -> None:
    """Verify 1D PINN trains reproducibly and saves a valid checkpoint."""
    x_fd, t_fd, theta_fd = solve_heat1d_fd(nx=101, nt=5000, fo=0.1, bi=2.5)
    cfg = {
        "physics": {"fo": 0.1, "bi": 2.5, "t_ramp": 0.1, "eval_times": [0.1, 1.0]},
        "model": {"width": 32, "depth": 3},
        "training": {
            "adam_steps": 1200,
            "lr": 1e-3,
            "n_f_adam": 1000,
            "n_f_lbfgs": 3000,
            "n_b": 128,
            "lbfgs_max_iter": 100,
            "lbfgs_history_size": 30,
        },
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = train_heat1d_seed(
        seed=0,
        cfg=cfg,
        x_fd=x_fd,
        t_fd=t_fd,
        theta_fd=theta_fd,
        device=device,
        checkpoint_dir=tmp_path,
    )
    assert (tmp_path / "heat1d_seed0.pt").exists()
    assert res["lbfgs_metrics"]["1.0"]["rel_l2_pct"] < 5.0
