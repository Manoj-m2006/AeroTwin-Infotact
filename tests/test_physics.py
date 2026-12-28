"""Unit tests for the shared PDE and boundary residual loss engine."""

from __future__ import annotations

import pytest
import torch

from pinn.config import LossWeights, PhysicsConfig
from pinn.model import ConfigurableHeatPINN
from pinn.physics import (
    compute_loss_components,
    initial_condition_residual,
    left_robin_residual,
    pde_residual,
    right_bc_residual,
    weighted_total_loss,
)


def test_analytical_polynomial_has_zero_pde_residual() -> None:
    physics = PhysicsConfig(fo=0.25, bi=1.0)

    # theta(x, t) = x^2 + 2 * Fo * t satisfies theta_t = Fo * theta_xx identically
    def exact_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x**2 + 2.0 * physics.fo * t

    x = torch.linspace(0.0, 1.0, 20).unsqueeze(1).requires_grad_(True)
    t = torch.linspace(0.0, 1.0, 20).unsqueeze(1).requires_grad_(True)
    res = pde_residual(exact_fn, x, t, physics)
    assert torch.allclose(res, torch.zeros_like(res), atol=1e-6)


def test_boundary_residuals_match_known_linear_field() -> None:
    # theta(x, t) = 2 * x + 0.5  =>  dtheta/dx = 2.0 everywhere
    def linear_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return 2.0 * x + 0.5 + 0.0 * t

    t = torch.tensor([[0.5], [1.0]])

    # Left Robin at x=0: -theta_x + Bi * (theta - g(t)) = -2.0 + 2.0 * (0.5 - 1.0) = -3.0
    cfg_n = PhysicsConfig(bi=2.0, ramp_time=0.1, right_bc="neumann", right_bc_value=2.0)
    res_left = left_robin_residual(linear_fn, t, cfg_n)
    assert torch.allclose(res_left, torch.full_like(res_left, -3.0), atol=1e-6)
    res_right_n = right_bc_residual(linear_fn, t, cfg_n)
    assert torch.allclose(res_right_n, torch.zeros_like(res_right_n), atol=1e-6)

    # Right Dirichlet at x=1: theta(1) - 2.5 = 0
    cfg_d = PhysicsConfig(right_bc="dirichlet", right_bc_value=2.5)
    assert torch.allclose(right_bc_residual(linear_fn, t, cfg_d), torch.zeros_like(t), atol=1e-6)

    # Right Robin at x=1: 2.0 + 1.5 * (2.5 - 1.5) = 3.5
    cfg_r = PhysicsConfig(right_bc="robin", right_bi=1.5, right_bc_value=1.5)
    assert torch.allclose(right_bc_residual(linear_fn, t, cfg_r), torch.full_like(t, 3.5), atol=1e-6)


def test_loss_components_and_backprop() -> None:
    torch.manual_seed(0)
    physics = PhysicsConfig()
    model = ConfigurableHeatPINN(physics_config=physics)

    x_f = torch.rand(16, 1, requires_grad=True)
    t_f = torch.rand(16, 1, requires_grad=True)
    t_0 = torch.rand(8, 1)
    t_1 = torch.rand(8, 1)
    x_ic = torch.rand(8, 1)

    comps = compute_loss_components(model, x_f, t_f, t_0, t_1, physics, x_ic=x_ic, use_ic_loss=True)
    total = weighted_total_loss(comps, LossWeights(pde=2.0, bc0=1.0, bc1=0.5, ic=1.0))
    total.backward()

    assert torch.isfinite(total)
    assert any(p.grad is not None and torch.norm(p.grad) > 0 for p in model.parameters())

    # IC residual on hard-IC model must be zero
    assert torch.allclose(initial_condition_residual(model, x_ic), torch.zeros_like(x_ic), atol=0.0)


def test_soft_ic_requires_x_ic() -> None:
    physics = PhysicsConfig()
    model = ConfigurableHeatPINN(physics_config=physics)
    with pytest.raises(ValueError, match="x_ic must be provided"):
        compute_loss_components(
            model,
            torch.rand(4, 1, requires_grad=True),
            torch.rand(4, 1, requires_grad=True),
            torch.rand(4, 1),
            torch.rand(4, 1),
            physics,
            use_ic_loss=True,
        )
