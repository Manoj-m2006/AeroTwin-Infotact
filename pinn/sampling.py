"""Collocation point sampling strategies including residual-based adaptive refinement."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch

from pinn.config import PhysicsConfig, SamplingConfig
from pinn.physics import pde_residual

FieldFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class CollocationBatch:
    """Collocation points for interior PDE, boundaries, and initial condition."""

    x_f: torch.Tensor
    t_f: torch.Tensor
    t_0: torch.Tensor
    t_1: torch.Tensor
    x_ic: torch.Tensor


def _scale_to_domain(u: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return low + (high - low) * u


def sample_uniform(
    physics: PhysicsConfig,
    n_f: int,
    n_b: int,
    n_ic: int,
    device: torch.device,
) -> CollocationBatch:
    """Draw independent uniform random collocation points across the space-time domain."""
    x_f = _scale_to_domain(torch.rand(n_f, 1, device=device), physics.x_min, physics.x_max)
    t_f = _scale_to_domain(torch.rand(n_f, 1, device=device), 0.0, physics.t_max)
    t_0 = _scale_to_domain(torch.rand(n_b, 1, device=device), 0.0, physics.t_max)
    t_1 = _scale_to_domain(torch.rand(n_b, 1, device=device), 0.0, physics.t_max)
    x_ic = _scale_to_domain(torch.rand(n_ic, 1, device=device), physics.x_min, physics.x_max)
    return CollocationBatch(x_f=x_f, t_f=t_f, t_0=t_0, t_1=t_1, x_ic=x_ic)


def _stratified_2d(
    n_points: int,
    x_min: float,
    x_max: float,
    t_max: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate jittered stratified 2D points covering the whole domain evenly."""
    nx = max(1, int(math.ceil(math.sqrt(n_points))))
    nt = max(1, int(math.ceil(n_points / nx)))

    ix = torch.arange(nx, device=device, dtype=torch.float32)
    it = torch.arange(nt, device=device, dtype=torch.float32)
    gx, gt = torch.meshgrid(ix, it, indexing="ij")
    gx = gx.reshape(-1)[:n_points]
    gt = gt.reshape(-1)[:n_points]

    u_x = (gx + torch.rand(n_points, device=device)) / nx
    u_t = (gt + torch.rand(n_points, device=device)) / nt

    x = _scale_to_domain(u_x, x_min, x_max).unsqueeze(1)
    t = _scale_to_domain(u_t, 0.0, t_max).unsqueeze(1)
    return x, t


def sample_stratified(
    physics: PhysicsConfig,
    n_f: int,
    n_b: int,
    n_ic: int,
    device: torch.device,
) -> CollocationBatch:
    """Draw jittered stratified interior and 1D boundary/initial collocation points."""
    x_f, t_f = _stratified_2d(n_f, physics.x_min, physics.x_max, physics.t_max, device)

    b_idx = torch.arange(n_b, device=device, dtype=torch.float32)
    t_0 = _scale_to_domain((b_idx + torch.rand(n_b, device=device)) / n_b, 0.0, physics.t_max).unsqueeze(1)
    t_1 = _scale_to_domain((b_idx + torch.rand(n_b, device=device)) / n_b, 0.0, physics.t_max).unsqueeze(1)

    ic_idx = torch.arange(n_ic, device=device, dtype=torch.float32)
    x_ic = _scale_to_domain(
        (ic_idx + torch.rand(n_ic, device=device)) / n_ic, physics.x_min, physics.x_max
    ).unsqueeze(1)
    return CollocationBatch(x_f=x_f, t_f=t_f, t_0=t_0, t_1=t_1, x_ic=x_ic)


def sample_residual_adaptive(
    model: FieldFn,
    physics: PhysicsConfig,
    n_f: int,
    n_b: int,
    n_ic: int,
    n_pool: int,
    adaptive_fraction: float,
    device: torch.device,
) -> CollocationBatch:
    """Sample interior points focusing on high PDE residual regions (RAR).

    Draws ``adaptive_fraction * n_f`` points from a candidate pool weighted by
    absolute PDE residual ``|r_PDE(x, t)|`` and combines them with uniform points
    so low-residual regions remain represented.
    """
    if not (0.0 <= adaptive_fraction <= 1.0):
        raise ValueError(f"adaptive_fraction must be in [0, 1], got {adaptive_fraction!r}")
    if n_pool < n_f:
        n_pool = n_f

    n_adapt = int(round(n_f * adaptive_fraction))
    n_unif = n_f - n_adapt

    # Evaluate residual magnitudes on a candidate pool (detached after scoring)
    x_pool = _scale_to_domain(torch.rand(n_pool, 1, device=device), physics.x_min, physics.x_max)
    t_pool = _scale_to_domain(torch.rand(n_pool, 1, device=device), 0.0, physics.t_max)

    if n_adapt > 0:
        x_pool_req = x_pool.detach().requires_grad_(True)
        t_pool_req = t_pool.detach().requires_grad_(True)
        res = pde_residual(model, x_pool_req, t_pool_req, physics).detach().abs().squeeze(1)
        res_sum = float(res.sum().item())
        if not math.isfinite(res_sum) or res_sum <= 1e-12:
            probs = torch.full((n_pool,), 1.0 / n_pool, device=device)
        else:
            # Small uniform floor avoids collapsing all samples onto a single outlier
            probs = (res + 1e-6 * res.mean()) / (res.sum() + n_pool * 1e-6 * res.mean())
        chosen = torch.multinomial(probs, num_samples=n_adapt, replacement=False)
        x_adapt = x_pool[chosen].detach()
        t_adapt = t_pool[chosen].detach()
    else:
        x_adapt = torch.empty((0, 1), device=device)
        t_adapt = torch.empty((0, 1), device=device)

    x_unif = _scale_to_domain(torch.rand(n_unif, 1, device=device), physics.x_min, physics.x_max)
    t_unif = _scale_to_domain(torch.rand(n_unif, 1, device=device), 0.0, physics.t_max)

    x_f = torch.cat([x_adapt, x_unif], dim=0)
    t_f = torch.cat([t_adapt, t_unif], dim=0)

    t_0 = _scale_to_domain(torch.rand(n_b, 1, device=device), 0.0, physics.t_max)
    t_1 = _scale_to_domain(torch.rand(n_b, 1, device=device), 0.0, physics.t_max)
    x_ic = _scale_to_domain(torch.rand(n_ic, 1, device=device), physics.x_min, physics.x_max)
    return CollocationBatch(x_f=x_f, t_f=t_f, t_0=t_0, t_1=t_1, x_ic=x_ic)


def build_validation_batch(
    physics: PhysicsConfig,
    sampling: SamplingConfig,
    device: torch.device,
) -> CollocationBatch:
    """Create a deterministic fixed validation grid covering the domain."""
    xs = torch.linspace(physics.x_min, physics.x_max, sampling.val_nx, device=device)
    ts = torch.linspace(0.0, physics.t_max, sampling.val_nt, device=device)
    grid_x, grid_t = torch.meshgrid(xs, ts, indexing="ij")
    x_f = grid_x.reshape(-1, 1)
    t_f = grid_t.reshape(-1, 1)
    t_0 = torch.linspace(0.0, physics.t_max, sampling.val_nb, device=device).unsqueeze(1)
    t_1 = torch.linspace(0.0, physics.t_max, sampling.val_nb, device=device).unsqueeze(1)
    x_ic = torch.linspace(physics.x_min, physics.x_max, sampling.val_nb, device=device).unsqueeze(1)
    return CollocationBatch(x_f=x_f, t_f=t_f, t_0=t_0, t_1=t_1, x_ic=x_ic)
