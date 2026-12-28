"""Abstract geometry interface for future 1D/2D/3D AeroTwin domains."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class DomainGeometry(ABC):
    """Minimal extensible interface describing a spatial simulation domain."""

    @property
    @abstractmethod
    def spatial_dim(self) -> int:
        """Number of spatial dimensions (1, 2, or 3)."""

    @property
    @abstractmethod
    def bounds(self) -> tuple[tuple[float, float], ...]:
        """Axis-aligned bounding box as ``((min_0, max_0), ...)``."""

    @property
    @abstractmethod
    def boundary_names(self) -> tuple[str, ...]:
        """Identifiers of named boundary patches."""

    @abstractmethod
    def sample_interior(self, n: int, device: torch.device | None = None) -> torch.Tensor:
        """Sample ``n`` interior points of shape ``(n, spatial_dim)``."""

    @abstractmethod
    def sample_boundary(
        self, name: str, n: int, device: torch.device | None = None
    ) -> torch.Tensor:
        """Sample ``n`` points on the named boundary patch."""

    @abstractmethod
    def contains(self, coords: torch.Tensor) -> torch.Tensor:
        """Return boolean mask indicating whether each point lies inside or on the domain."""

    @abstractmethod
    def outward_normal(self, name: str) -> torch.Tensor:
        """Return the unit outward normal vector for the named boundary patch."""

    @abstractmethod
    def normalize(self, coords: torch.Tensor) -> torch.Tensor:
        """Map physical spatial coordinates into normalized ``[0, 1]^d`` coordinates."""
