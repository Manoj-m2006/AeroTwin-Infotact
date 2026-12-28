"""Tests for 3D blade FEM reference solver and simulated sensors CSV."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from reference.heat3d_fem import generate_synthetic_sensors, solve_heat3d_fem


def test_heat3d_fem_and_sensors() -> None:
    """Verify 3D FEM solution bounds, 3D spanwise gradient, and sensors.csv schema."""
    with (ROOT_DIR / "configs" / "heat3d.yaml").open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["fem_reference"]["nt"] = 20

    fem_data = solve_heat3d_fem(cfg)
    assert np.allclose(fem_data["temp_c"][0], 300.0)
    assert fem_data["temp_c"][-1].min() >= 300.0
    assert fem_data["temp_c"][-1].max() <= 900.0

    # Verify genuine 3D spanwise gradient: tip (z > 0.10) should be hotter than cooled root (z < 0.01)
    z = fem_data["nodes_xyz"][:, 2]
    root_mean = fem_data["temp_c"][-1, z < 0.01].mean()
    tip_mean = fem_data["temp_c"][-1, z > 0.10].mean()
    assert tip_mean > root_mean + 50.0

    df = generate_synthetic_sensors(fem_data, n_sensors=12, noise_std_c=1.5, seed=42)
    expected_cols = ["sensor_id", "x_m", "y_m", "z_m", "time_s", "temp_C", "split"]
    assert list(df.columns) == expected_cols
    assert set(df["split"].unique()) == {"train", "val", "test"}
    assert len(df) == 12 * 11
