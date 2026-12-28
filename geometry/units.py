"""Physical material properties and nondimensionalization helpers for heat transfer."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def _require_pos(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


@dataclass(frozen=True)
class ThermalMaterial:
    """Isotropic solid thermal properties in SI units.

    Attributes:
        k: Thermal conductivity [W / (m * K)]
        rho: Density [kg / m^3]
        cp: Specific heat capacity [J / (kg * K)]
    """

    k: float
    rho: float
    cp: float

    def __post_init__(self) -> None:
        _require_pos(self.k, "k")
        _require_pos(self.rho, "rho")
        _require_pos(self.cp, "cp")

    @property
    def alpha(self) -> float:
        """Thermal diffusivity alpha = k / (rho * cp) [m^2 / s]."""
        return self.k / (self.rho * self.cp)


def compute_fourier_number(
    material: ThermalMaterial,
    length: float,
    t_ref: float,
) -> float:
    """Compute dimensionless Fourier number Fo = alpha * t_ref / L^2."""
    _require_pos(length, "length")
    _require_pos(t_ref, "t_ref")
    return material.alpha * t_ref / (length**2)


def compute_biot_number(
    material: ThermalMaterial,
    h_conv: float,
    length: float,
) -> float:
    """Compute dimensionless Biot number Bi = h * L / k."""
    if not math.isfinite(h_conv) or h_conv < 0.0:
        raise ValueError(f"h_conv must be finite and >= 0, got {h_conv!r}")
    _require_pos(length, "length")
    return h_conv * length / material.k


def nondimensionalize_temperature(
    temp: np.ndarray | float,
    t_init: float,
    t_gas: float,
) -> np.ndarray | float:
    """Convert dimensional temperature T to theta = (T - T_init) / (T_gas - T_init)."""
    if not (math.isfinite(t_init) and math.isfinite(t_gas)) or t_gas == t_init:
        raise ValueError("t_gas and t_init must be finite and distinct")
    return (temp - t_init) / (t_gas - t_init)


def dimensionalize_temperature(
    theta: np.ndarray | float,
    t_init: float,
    t_gas: float,
) -> np.ndarray | float:
    """Convert dimensionless temperature theta back to dimensional temperature T."""
    if not (math.isfinite(t_init) and math.isfinite(t_gas)) or t_gas == t_init:
        raise ValueError("t_gas and t_init must be finite and distinct")
    return t_init + theta * (t_gas - t_init)
