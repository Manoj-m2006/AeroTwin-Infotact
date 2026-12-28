"""Tests for 3D blade thermal PINN."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pinn.heat3d import Heat3DPINN, train_heat3d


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
