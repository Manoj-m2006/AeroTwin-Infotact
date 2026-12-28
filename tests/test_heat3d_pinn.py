"""Tests for 3D blade thermal PINN."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pinn.heat3d import Heat3DPINN, grad as grad3d, train_heat3d


def test_heat3d_autograd_matches_finite_difference() -> None:
    """Verify Heat3DPINN y_norm and z_norm scaling preserves exact autograd derivatives."""
    torch.manual_seed(0)
    model = Heat3DPINN(width=16, depth=2).double()
    x = torch.tensor([[0.4]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[0.02]], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([[0.6]], dtype=torch.float64, requires_grad=True)
    tau = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)

    theta = model(x, y, z, tau)
    dz = grad3d(theta, z)
    dzz = grad3d(dz, z).item()

    eps = 1e-5
    with torch.no_grad():
        tp = model(x, y, z + eps, tau).item()
        t0 = model(x, y, z, tau).item()
        tm = model(x, y, z - eps, tau).item()
    fd_dz = (tp - tm) / (2.0 * eps)
    fd_dzz = (tp - 2.0 * t0 + tm) / (eps**2)

    assert np.isclose(dz.item(), fd_dz, rtol=1e-4, atol=1e-6)
    assert np.isclose(dzz, fd_dzz, rtol=1e-3, atol=1e-4)


def test_heat3d_pinn_hard_ic() -> None:
    """Heat3DPINN must satisfy theta(x, y, z, 0) == 0."""
    model = Heat3DPINN(width=16, depth=2)
    x = torch.rand(12, 1)
    y = torch.rand(12, 1) - 0.5
    z = torch.rand(12, 1)
    tau = torch.zeros(12, 1)
    with torch.no_grad():
        assert torch.allclose(model(x, y, z, tau), torch.zeros(12, 1))


def test_heat3d_pinn_smoke_train() -> None:
    """Short 3D PINN run must decrease physics loss and produce finite metrics."""
    with (ROOT_DIR / "configs" / "heat3d.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["training"]["adam_steps"] = 300
    cfg["training"]["n_f"] = 400
    cfg["training"]["n_b_gas"] = 128
    cfg["training"]["n_b_root"] = 64
    cfg["training"]["lbfgs_max_iter"] = 0
    cfg["physics"]["eval_times_s"] = [20.0]

    out = train_heat3d(cfg, save_artifacts=False)
    assert out["loss_history"][-1] < out["loss_history"][0]
    assert out["metrics"]["20.0s"]["rel_l2_pct"] < 25.0
