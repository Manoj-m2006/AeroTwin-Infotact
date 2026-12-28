"""Unit tests for uniform, stratified, and adaptive residual sampling."""

from __future__ import annotations

import torch

from pinn.config import PhysicsConfig, SamplingConfig
from pinn.sampling import (
    build_validation_batch,
    sample_residual_adaptive,
    sample_stratified,
    sample_uniform,
)


def test_uniform_and_stratified_shapes_and_bounds() -> None:
    physics = PhysicsConfig(x_min=-0.5, x_max=1.5, t_max=2.0)
    device = torch.device("cpu")

    for fn in (sample_uniform, sample_stratified):
        batch = fn(physics, n_f=100, n_b=20, n_ic=15, device=device)
        assert batch.x_f.shape == (100, 1)
        assert batch.t_f.shape == (100, 1)
        assert batch.t_0.shape == (20, 1)
        assert batch.t_1.shape == (20, 1)
        assert batch.x_ic.shape == (15, 1)
        assert torch.all((batch.x_f >= -0.5) & (batch.x_f <= 1.5))
        assert torch.all((batch.t_f >= 0.0) & (batch.t_f <= 2.0))


def test_adaptive_rar_concentrates_points_on_high_residual_region() -> None:
    torch.manual_seed(42)
    physics = PhysicsConfig(fo=0.1, x_min=0.0, x_max=1.0, t_max=1.0)

    # Synthetic function whose PDE residual is strongly peaked near x = 0:
    # dtheta/dt = exp(-15 * x), d2theta/dx2 = 0  =>  |r_PDE| = exp(-15 * x)
    def peaked_residual_fn(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return t * torch.exp(-15.0 * x)

    batch = sample_residual_adaptive(
        model=peaked_residual_fn,
        physics=physics,
        n_f=400,
        n_b=32,
        n_ic=32,
        n_pool=4000,
        adaptive_fraction=0.8,
        device=torch.device("cpu"),
    )
    assert batch.x_f.shape == (400, 1)
    assert torch.all((batch.x_f >= 0.0) & (batch.x_f <= 1.0))
    # With 80% adaptive weighting toward exp(-15*x), mean x should be well below 0.5
    assert float(batch.x_f.mean().item()) < 0.25


def test_validation_batch_is_deterministic() -> None:
    physics = PhysicsConfig(x_min=0.0, x_max=1.0, t_max=1.0)
    sampling = SamplingConfig(val_nx=10, val_nt=12, val_nb=25)
    b1 = build_validation_batch(physics, sampling, torch.device("cpu"))
    b2 = build_validation_batch(physics, sampling, torch.device("cpu"))
    assert b1.x_f.shape == (120, 1)
    assert torch.equal(b1.x_f, b2.x_f)
    assert torch.equal(b1.t_f, b2.t_f)
    assert torch.equal(b1.t_0, b2.t_0)
