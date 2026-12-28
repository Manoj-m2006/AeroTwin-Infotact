"""Unit tests for geometry abstractions and thermal nondimensionalization utilities."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from geometry import (
    Slab1D,
    ThermalMaterial,
    compute_biot_number,
    compute_fourier_number,
    dimensionalize_temperature,
    nondimensionalize_temperature,
)


def test_slab1d_sampling_normals_and_normalization() -> None:
    slab = Slab1D(x_min=-1.0, x_max=3.0)
    assert slab.spatial_dim == 1
    assert slab.length == pytest.approx(4.0)
    assert slab.bounds == ((-1.0, 3.0),)
    assert slab.boundary_names == ("left", "right")

    interior = slab.sample_interior(50)
    assert interior.shape == (50, 1)
    assert torch.all(slab.contains(interior))

    left = slab.sample_boundary("left", 10)
    right = slab.sample_boundary("right", 10)
    assert torch.allclose(left, torch.full((10, 1), -1.0))
    assert torch.allclose(right, torch.full((10, 1), 3.0))
    assert float(slab.outward_normal("left").item()) == -1.0
    assert float(slab.outward_normal("right").item()) == 1.0

    outside = torch.tensor([[-1.5], [0.0], [3.5]])
    assert slab.contains(outside).tolist() == [False, True, False]

    norm = slab.normalize(interior)
    assert torch.all((norm >= 0.0) & (norm <= 1.0))
    assert torch.allclose(slab.denormalize(norm), interior, atol=1e-6)

    with pytest.raises(ValueError, match="Unknown boundary"):
        slab.sample_boundary("top", 5)
    with pytest.raises(ValueError):
        Slab1D(x_min=2.0, x_max=1.0)


def test_thermal_material_and_dimensionless_groups() -> None:
    # Simple numbers: k=20, rho=8000, cp=500 -> alpha = 5e-6 m^2/s
    mat = ThermalMaterial(k=20.0, rho=8000.0, cp=500.0)
    assert mat.alpha == pytest.approx(5e-6)

    fo = compute_fourier_number(mat, length=0.01, t_ref=2.0)
    # 5e-6 * 2.0 / 1e-4 = 0.1
    assert fo == pytest.approx(0.1)

    bi = compute_biot_number(mat, h_conv=5000.0, length=0.01)
    # 5000 * 0.01 / 20 = 2.5
    assert bi == pytest.approx(2.5)

    temps = np.array([300.0, 750.0, 1200.0])
    theta = nondimensionalize_temperature(temps, t_init=300.0, t_gas=1200.0)
    np.testing.assert_allclose(theta, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(
        dimensionalize_temperature(theta, t_init=300.0, t_gas=1200.0), temps
    )

    with pytest.raises(ValueError):
        ThermalMaterial(k=-1.0, rho=1000.0, cp=500.0)
    with pytest.raises(ValueError):
        compute_biot_number(mat, h_conv=-10.0, length=0.01)
    with pytest.raises(ValueError):
        nondimensionalize_temperature(500.0, t_init=300.0, t_gas=300.0)
