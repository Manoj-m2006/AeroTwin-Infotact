"""Tests for inverse thermal diffusivity estimation PINN."""

from __future__ import annotations

from pathlib import Path
import sys

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pinn.inverse_heat import run_inverse_heat3d


def test_inverse_heat_moves_toward_truth() -> None:
    """Inverse PINN initialized at 1.6e-6 m2/s must move toward 3.2e-6 m2/s using train sensors."""
    with (ROOT_DIR / "configs" / "heat3d.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = run_inverse_heat3d(cfg, alpha_init=1.6e-6, warmup_steps=300, steps=400, lbfgs_max_iter=0, save_artifacts=False)
    assert res["alpha_estimated_m2_s"] > 1.6e-6
    assert res["test_sensor_metrics"]["rmse"] > 0.0
