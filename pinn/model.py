"""Configurable Physics-Informed Neural Network architecture for 1D heat transfer."""

from __future__ import annotations

import torch
import torch.nn as nn

from pinn.config import ModelConfig, PhysicsConfig


class Sine(nn.Module):
    """Smooth sinusoidal activation (useful for high-frequency/SIREN-style PINNs)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def build_activation(name: str) -> nn.Module:
    """Create a PyTorch activation module from a configuration string."""
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "sin":
        return Sine()
    raise ValueError(f"Unsupported activation: {name!r}")


class FourierFeatureEmbedding(nn.Module):
    """Fixed random Fourier feature mapping for (x, t) coordinates."""

    def __init__(self, in_dim: int, num_features: int, scale: float = 1.0) -> None:
        super().__init__()
        if num_features <= 0:
            raise ValueError(f"num_features must be > 0, got {num_features!r}")
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale!r}")
        b_matrix = torch.randn(in_dim, num_features) * scale
        self.register_buffer("b_matrix", b_matrix)

    @property
    def out_dim(self) -> int:
        return int(self.b_matrix.shape[1] * 2)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        proj = 2.0 * torch.pi * (coords @ self.b_matrix)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class ConfigurableHeatPINN(nn.Module):
    """Configurable MLP PINN with domain normalization and optional hard IC.

    With default ``ModelConfig`` and ``PhysicsConfig`` settings, this model matches
    the Day 1 baseline architecture: ``theta(x, t) = t * MLP([x, t])``.
    """

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        physics_config: PhysicsConfig | None = None,
    ) -> None:
        super().__init__()
        self.model_config = model_config or ModelConfig()
        self.physics_config = physics_config or PhysicsConfig()

        cfg = self.model_config
        self.encoding: FourierFeatureEmbedding | None
        if cfg.fourier_features > 0:
            self.encoding = FourierFeatureEmbedding(
                in_dim=2,
                num_features=cfg.fourier_features,
                scale=cfg.fourier_scale,
            )
            in_dim = self.encoding.out_dim
        else:
            self.encoding = None
            in_dim = 2

        layers: list[nn.Module] = [nn.Linear(in_dim, cfg.width), build_activation(cfg.activation)]
        for _ in range(cfg.depth - 1):
            layers.extend([nn.Linear(cfg.width, cfg.width), build_activation(cfg.activation)])
        layers.append(nn.Linear(cfg.width, 1))
        self.net = nn.Sequential(*layers)

        # Register domain normalization constants as buffers so they move with .to(device)
        self.register_buffer("x_min", torch.tensor(float(self.physics_config.x_min)))
        self.register_buffer("x_span", torch.tensor(float(self.physics_config.x_max - self.physics_config.x_min)))
        self.register_buffer("t_max", torch.tensor(float(self.physics_config.t_max)))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict dimensionless temperature theta(x, t)."""
        if x.ndim != 2 or t.ndim != 2 or x.shape != t.shape or x.shape[1] != 1:
            raise ValueError(
                f"Expected x and t with matching shape (N, 1), got {tuple(x.shape)} and {tuple(t.shape)}"
            )

        x_norm = (x - self.x_min.to(dtype=x.dtype)) / self.x_span.to(dtype=x.dtype)
        t_norm = t / self.t_max.to(dtype=t.dtype)

        coords = torch.cat([x_norm, t_norm], dim=1)
        features = self.encoding(coords) if self.encoding is not None else coords
        out = self.net(features)

        if self.model_config.hard_ic:
            return t_norm * out
        return out

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return the number of model parameters."""
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)
