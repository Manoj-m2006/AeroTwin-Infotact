"""Shared PDE, boundary, and initial-condition residual engine for 1D heat PINNs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from pinn.config import LossWeights, PhysicsConfig
from reference.profiles import gas_temperature_torch

FieldFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LossComponents:
    """Individual unweighted physics loss terms."""

    pde: torch.Tensor
    bc0: torch.Tensor
    bc1: torch.Tensor
    ic: torch.Tensor

    def as_float_dict(self) -> dict[str, float]:
        """Return detached Python float values for logging and reporting."""
        return {
            "pde": float(self.pde.detach().item()),
            "bc0": float(self.bc0.detach().item()),
            "bc1": float(self.bc1.detach().item()),
            "ic": float(self.ic.detach().item()),
        }


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute derivative d(outputs)/d(inputs) retaining graph for higher derivatives."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def pde_residual(
    model: FieldFn,
    x: torch.Tensor,
    t: torch.Tensor,
    physics: PhysicsConfig,
) -> torch.Tensor:
    """Compute interior PDE residual: dtheta/dt - Fo * d^2theta/dx^2."""
    x_req = x if x.requires_grad else x.detach().requires_grad_(True)
    t_req = t if t.requires_grad else t.detach().requires_grad_(True)
    theta = model(x_req, t_req)
    theta_t = grad(theta, t_req)
    theta_x = grad(theta, x_req)
    theta_xx = grad(theta_x, x_req)
    return theta_t - physics.fo * theta_xx


def left_robin_residual(
    model: FieldFn,
    t: torch.Tensor,
    physics: PhysicsConfig,
) -> torch.Tensor:
    """Compute left convective Robin BC residual at x = x_min.

    Residual: -dtheta/dx + Bi * (theta - g(t)) = 0
    """
    x_0 = torch.full_like(t, float(physics.x_min), requires_grad=True)
    theta_0 = model(x_0, t)
    theta_0_x = grad(theta_0, x_0)
    g_t = gas_temperature_torch(
        t,
        profile=physics.gas_profile,
        ramp_time=physics.ramp_time,
        sin_frequency=physics.sin_frequency,
    )
    return -theta_0_x + physics.bi * (theta_0 - g_t)


def right_bc_residual(
    model: FieldFn,
    t: torch.Tensor,
    physics: PhysicsConfig,
) -> torch.Tensor:
    """Compute right boundary residual at x = x_max (Neumann, Dirichlet, or Robin)."""
    if physics.right_bc == "dirichlet":
        x_1 = torch.full_like(t, float(physics.x_max))
        theta_1 = model(x_1, t)
        return theta_1 - physics.right_bc_value

    x_1 = torch.full_like(t, float(physics.x_max), requires_grad=True)
    theta_1 = model(x_1, t)
    theta_1_x = grad(theta_1, x_1)
    if physics.right_bc == "neumann":
        return theta_1_x - physics.right_bc_value
    # Robin: dtheta/dx + right_bi * (theta - right_bc_value) = 0
    return theta_1_x + physics.right_bi * (theta_1 - physics.right_bc_value)


def initial_condition_residual(
    model: FieldFn,
    x: torch.Tensor,
) -> torch.Tensor:
    """Compute initial condition residual theta(x, 0) = 0."""
    t_0 = torch.zeros_like(x)
    return model(x, t_0)


def compute_loss_components(
    model: FieldFn,
    x_f: torch.Tensor,
    t_f: torch.Tensor,
    t_0: torch.Tensor,
    t_1: torch.Tensor,
    physics: PhysicsConfig,
    x_ic: torch.Tensor | None = None,
    use_ic_loss: bool = False,
) -> LossComponents:
    """Compute MSE loss components for PDE, left BC, right BC, and optional IC."""
    res_pde = pde_residual(model, x_f, t_f, physics)
    res_bc0 = left_robin_residual(model, t_0, physics)
    res_bc1 = right_bc_residual(model, t_1, physics)

    loss_pde = torch.mean(res_pde**2)
    loss_bc0 = torch.mean(res_bc0**2)
    loss_bc1 = torch.mean(res_bc1**2)

    if use_ic_loss:
        if x_ic is None:
            raise ValueError("x_ic must be provided when use_ic_loss=True")
        res_ic = initial_condition_residual(model, x_ic)
        loss_ic = torch.mean(res_ic**2)
    else:
        loss_ic = torch.zeros((), dtype=loss_pde.dtype, device=loss_pde.device)

    return LossComponents(pde=loss_pde, bc0=loss_bc0, bc1=loss_bc1, ic=loss_ic)


def weighted_total_loss(
    components: LossComponents,
    weights: LossWeights | None = None,
) -> torch.Tensor:
    """Combine physics loss components using configured scalar weights."""
    w = weights or LossWeights()
    return (
        w.pde * components.pde
        + w.bc0 * components.bc0
        + w.bc1 * components.bc1
        + w.ic * components.ic
    )
