"""Verification and convergence tests for reference 1D heat solvers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pinn.config import PhysicsConfig
from reference import (
    check_grid_convergence,
    gas_temperature_numpy,
    gas_temperature_scalar,
    gas_temperature_torch,
    solve_crank_nicolson,
    solve_ftcs,
    solve_reference,
)


def test_gas_profiles_match_across_backends() -> None:
    ts = [0.0, 0.05, 0.1, 0.25, 0.75, 1.0]
    t_np = np.array(ts, dtype=np.float64)
    t_pt = torch.tensor(ts, dtype=torch.float64)

    for profile in ("ramp", "step", "sinusoidal"):
        scalar = np.array([gas_temperature_scalar(t, profile=profile) for t in ts])
        arr = gas_temperature_numpy(t_np, profile=profile)
        ten = gas_temperature_torch(t_pt, profile=profile).numpy()
        np.testing.assert_allclose(scalar, arr, atol=1e-12)
        np.testing.assert_allclose(scalar, ten, atol=1e-12)

    with pytest.raises(ValueError):
        gas_temperature_scalar(0.5, profile="invalid")


def test_ftcs_matches_legacy_day1_solver() -> None:
    pytest.importorskip("matplotlib")
    from pinn.day1_heat1d import solve_fd as legacy_solve_fd

    x_leg, t_leg, theta_leg = legacy_solve_fd(nx=101, nt=2500)
    sol = solve_ftcs(fo=0.1, bi=2.5, nx=101, nt=2500)
    np.testing.assert_allclose(sol.x, x_leg, atol=1e-14)
    np.testing.assert_allclose(sol.t, t_leg, atol=1e-14)
    np.testing.assert_allclose(sol.theta, theta_leg, atol=1e-14)


def test_ftcs_rejects_unstable_step_while_cn_succeeds() -> None:
    with pytest.raises(ValueError, match="FTCS unstable"):
        solve_ftcs(fo=0.5, bi=2.5, nx=101, nt=100)

    cn_sol = solve_crank_nicolson(fo=0.5, bi=2.5, nx=101, nt=100)
    assert cn_sol.r > 0.5
    assert np.all(np.isfinite(cn_sol.theta))
    assert np.all(cn_sol.theta >= -1e-12)
    assert np.all(cn_sol.theta <= 1.0 + 1e-6)


def test_ftcs_and_crank_nicolson_agree() -> None:
    for right_bc, right_val, right_bi in (
        ("neumann", 0.0, 0.0),
        ("dirichlet", 0.0, 0.0),
        ("robin", 0.2, 1.0),
    ):
        ftcs = solve_ftcs(
            fo=0.1,
            bi=2.5,
            nx=101,
            nt=2500,
            right_bc=right_bc,
            right_bc_value=right_val,
            right_bi=right_bi,
        )
        cn = solve_crank_nicolson(
            fo=0.1,
            bi=2.5,
            nx=101,
            nt=500,
            right_bc=right_bc,
            right_bc_value=right_val,
            right_bi=right_bi,
        )
        rel_l2 = np.linalg.norm(cn.theta[-1] - ftcs.theta[-1]) / np.linalg.norm(ftcs.theta[-1])
        assert rel_l2 < 1e-3, f"Mismatch for right_bc={right_bc}: rel_l2={rel_l2:.4e}"


def test_zero_biot_stays_zero() -> None:
    sol = solve_crank_nicolson(fo=0.1, bi=0.0, nx=51, nt=100, right_bc="neumann", right_bc_value=0.0)
    np.testing.assert_allclose(sol.theta, 0.0, atol=1e-14)


def test_grid_convergence_decreases_with_refinement() -> None:
    coarse = solve_crank_nicolson(fo=0.1, bi=2.5, nx=26, nt=100)
    medium = solve_crank_nicolson(fo=0.1, bi=2.5, nx=51, nt=200)
    fine = solve_crank_nicolson(fo=0.1, bi=2.5, nx=201, nt=800)

    err_coarse = check_grid_convergence(coarse, fine)["rel_l2_pct"]
    err_medium = check_grid_convergence(medium, fine)["rel_l2_pct"]
    assert err_medium < err_coarse


def test_solve_reference_with_physics_config() -> None:
    cfg = PhysicsConfig(fo=0.15, bi=1.8, x_max=2.0, t_max=0.5, gas_profile="sinusoidal")
    sol = solve_reference(cfg, method="crank_nicolson", nx=51, nt=200)
    assert sol.x[0] == pytest.approx(0.0)
    assert sol.x[-1] == pytest.approx(2.0)
    assert sol.t[-1] == pytest.approx(0.5)
    assert sol.theta.shape == (201, 51)
    assert np.all(np.isfinite(sol.theta))

    with pytest.raises(ValueError):
        solve_reference(cfg, method="euler_bad")
