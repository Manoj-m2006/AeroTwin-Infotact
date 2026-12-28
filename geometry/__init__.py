"""Reusable geometry abstractions and thermal nondimensionalization utilities."""

from geometry.base import DomainGeometry
from geometry.slab1d import Slab1D
from geometry.units import (
    ThermalMaterial,
    compute_biot_number,
    compute_fourier_number,
    dimensionalize_temperature,
    nondimensionalize_temperature,
)

__all__ = [
    "DomainGeometry",
    "Slab1D",
    "ThermalMaterial",
    "compute_biot_number",
    "compute_fourier_number",
    "dimensionalize_temperature",
    "nondimensionalize_temperature",
]
