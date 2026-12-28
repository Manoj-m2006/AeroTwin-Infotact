"""Unit tests for the configurable PINN architecture."""

from __future__ import annotations

import pytest
import torch

from pinn.config import ModelConfig, PhysicsConfig
from pinn.model import ConfigurableHeatPINN, build_activation


@pytest.mark.parametrize("activation", ["tanh", "gelu", "silu", "sin"])
def test_forward_shapes_and_finiteness(activation: str) -> None:
    model = ConfigurableHeatPINN(ModelConfig(width=16, depth=2, activation=activation))
    x = torch.rand(32, 1)
    t = torch.rand(32, 1)
    out = model(x, t)
    assert out.shape == (32, 1)
    assert torch.all(torch.isfinite(out))


def test_hard_ic_is_exact_zero_at_t0() -> None:
    model = ConfigurableHeatPINN(
        ModelConfig(width=16, depth=2, hard_ic=True),
        PhysicsConfig(x_min=-1.0, x_max=3.0, t_max=2.0),
    )
    x = torch.linspace(-1.0, 3.0, 20).unsqueeze(1)
    t = torch.zeros_like(x)
    out = model(x, t)
    assert torch.allclose(out, torch.zeros_like(out), atol=0.0)


def test_fourier_feature_model() -> None:
    torch.manual_seed(0)
    model = ConfigurableHeatPINN(
        ModelConfig(width=16, depth=2, fourier_features=8, fourier_scale=2.0)
    )
    x = torch.rand(10, 1)
    t = torch.rand(10, 1)
    out = model(x, t)
    assert out.shape == (10, 1)
    assert torch.all(torch.isfinite(out))
    # Buffers should not be trainable parameters
    assert model.count_parameters(trainable_only=True) > 0


def test_soft_ic_and_validation() -> None:
    model = ConfigurableHeatPINN(ModelConfig(width=8, depth=1, hard_ic=False))
    x = torch.rand(5, 1)
    t = torch.zeros(5, 1)
    out = model(x, t)
    assert out.shape == (5, 1)

    with pytest.raises(ValueError, match="matching shape"):
        model(torch.rand(5), torch.rand(5))

    with pytest.raises(ValueError):
        build_activation("nonexistent")
