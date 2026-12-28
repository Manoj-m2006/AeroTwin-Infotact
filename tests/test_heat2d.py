"""Tests for 2D NACA 0012 FEM reference solver and 2D thermal PINN."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pinn.heat2d import Heat2DPINN, train_heat2d
from reference.heat2d_fem import solve_heat2d_fem


def test_heat2d_fem_physical_bounds() -> None:
    """2D FEM temperatures must start at T0 and stay bounded between T0 and T_gas_max."""
    ref = solve_heat2d_fem(chord=0.08, mesh_size=0.003, nt=20, t_max_s=5.0)
    assert np.allclose(ref["temp_c"][0], 300.0)
    assert ref["temp_c"][-1].min() >= 300.0
    assert ref["temp_c"][-1].max() <= 900.0
    assert ref["temp_c"][-1].max() > 350.0


def test_heat2d_pinn_hard_ic() -> None:
    """Heat2DPINN must output 0 at tau = 0."""
    model = Heat2DPINN(width=16, depth=2)
    x = torch.rand(10, 1)
    y = torch.rand(10, 1) - 0.5
    tau = torch.zeros(10, 1)
    with torch.no_grad():
        assert torch.allclose(model(x, y, tau), torch.zeros(10, 1))


def test_heat2d_pinn_smoke_train() -> None:
    """Short 2D PINN training run must execute cleanly and reduce temperature error."""
    cfg = {
        "geometry": {"airfoil": "naca0012", "chord_m": 0.08, "thickness_ratio": 0.12},
        "material": {"name": "Inconel_718_representative", "k_w_mk": 11.4, "rho_kg_m3": 8190.0, "cp_j_kgk": 435.0},
        "physics": {"h_w_m2k": 450.0, "t0_c": 300.0, "t_gas_max_c": 900.0, "t_ramp_s": 2.0, "t_max_s": 20.0, "eval_times_s": [20.0]},
        "fem_reference": {"mesh_size_m": 0.003, "nt": 20},
        "model": {"width": 32, "depth": 3},
        "training": {"seed": 42, "adam_steps": 600, "lr": 1e-3, "n_f": 500, "n_b": 128, "lbfgs_max_iter": 0},
    }
    out = train_heat2d(cfg, save_artifacts=False)
    assert out["loss_history"][-1] < out["loss_history"][0]
    assert out["metrics"]["20.0s"]["rel_l2_pct"] < 20.0
