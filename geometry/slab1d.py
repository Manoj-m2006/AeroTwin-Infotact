"""1D slab geometry implementation matching AeroTwin's transient heat domain."""

from __future__ import annotations

import math

import torch

from geometry.base import DomainGeometry


class Slab1D(DomainGeometry):
    """One-dimensional solid slab spanning ``[x_min, x_max]``."""

    def __init__(self, x_min: float = 0.0, x_max: float = 1.0) -> None:
        if not (math.isfinite(x_min) and math.isfinite(x_max)):
            raise ValueError("x_min and x_max must be finite numbers")
        if x_max <= x_min:
            raise ValueError(f"x_max ({x_max}) must be greater than x_min ({x_min})")
        self.x_min = float(x_min)
        self.x_max = float(x_max)

    @property
    def length(self) -> float:
        """Characteristic thickness L = x_max - x_min."""
        return self.x_max - self.x_min

    @property
    def spatial_dim(self) -> int:
        return 1

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:
        return ((self.x_min, self.x_max),)

    @property
    def boundary_names(self) -> tuple[str, ...]:
        return ("left", "right")

    def sample_interior(self, n: int, device: torch.device | None = None) -> torch.Tensor:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n!r}")
        dev = device or torch.device("cpu")
        return self.x_min + self.length * torch.rand(n, 1, device=dev)

    def sample_boundary(
        self, name: str, n: int, device: torch.device | None = None
    ) -> torch.Tensor:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n!r}")
        dev = device or torch.device("cpu")
        if name == "left":
            return torch.full((n, 1), self.x_min, device=dev)
        if name == "right":
            return torch.full((n, 1), self.x_max, device=dev)
        raise ValueError(f"Unknown boundary {name!r}; expected one of {self.boundary_names}")

    def contains(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim != 2 or coords.shape[1] != 1:
            raise ValueError(f"Expected coords shape (N, 1), got {tuple(coords.shape)}")
        return ((coords >= self.x_min) & (coords <= self.x_max)).squeeze(1)

    def outward_normal(self, name: str) -> torch.Tensor:
        if name == "left":
            return torch.tensor([-1.0])
        if name == "right":
            return torch.tensor([1.0])
        raise ValueError(f"Unknown boundary {name!r}; expected one of {self.boundary_names}")

    def normalize(self, coords: torch.Tensor) -> torch.Tensor:
        if coords.ndim != 2 or coords.shape[1] != 1:
            raise ValueError(f"Expected coords shape (N, 1), got {tuple(coords.shape)}")
        return (coords - self.x_min) / self.length

    def denormalize(self, coords_norm: torch.Tensor) -> torch.Tensor:
        """Map normalized ``[0, 1]`` coordinates back to ``[x_min, x_max]``."""
        if coords_norm.ndim != 2 or coords_norm.shape[1] != 1:
            raise ValueError(f"Expected coords shape (N, 1), got {tuple(coords_norm.shape)}")
        return self.x_min + coords_norm * self.length
