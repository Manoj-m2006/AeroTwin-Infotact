"""Tests for constant and temperature-dependent Inconel 718 material properties."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from reference.materials import Inconel718Material


def test_constant_material_properties() -> None:
    mat = Inconel718Material(mode="constant")
    temps = np.array([25.0, 300.0, 900.0])
    assert np.allclose(mat.k_numpy(temps), 11.4)
    assert np.allclose(mat.cp_numpy(temps), 435.0)
    assert np.allclose(mat.alpha_numpy(temps), 11.4 / (8190.0 * 435.0))


def test_temperature_dependent_inconel718() -> None:
    mat = Inconel718Material(mode="temperature_dependent")
    # At 25 C matches baseline
    assert np.isclose(mat.k_numpy(25.0), 11.4)
    assert np.isclose(mat.cp_numpy(25.0), 435.0)
    # Increases monotonically with temperature in [25, 1050] C
    assert mat.k_numpy(900.0) > mat.k_numpy(300.0)
    assert mat.cp_numpy(900.0) > mat.cp_numpy(300.0)

    t_tensor = torch.tensor([300.0, 900.0])
    assert torch.allclose(mat.k_torch(t_tensor), torch.tensor([15.6625, 24.9625]), atol=1e-4)


def test_invalid_material_mode_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported material mode"):
        Inconel718Material(mode="unknown")
