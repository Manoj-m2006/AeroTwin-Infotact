"""Shared gas temperature boundary profiles for NumPy FD solvers and PyTorch PINNs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

VALID_PROFILES = ("ramp", "step", "sinusoidal")


def _validate_profile_args(profile: str, ramp_time: float, sin_frequency: float) -> None:
    if profile not in VALID_PROFILES:
        raise ValueError(f"profile must be one of {VALID_PROFILES}, got {profile!r}")
    if not math.isfinite(ramp_time) or ramp_time <= 0.0:
        raise ValueError(f"ramp_time must be finite and > 0, got {ramp_time!r}")
    if not math.isfinite(sin_frequency) or sin_frequency <= 0.0:
        raise ValueError(f"sin_frequency must be finite and > 0, got {sin_frequency!r}")


def gas_temperature_scalar(
    t: float,
    profile: str = "ramp",
    ramp_time: float = 0.1,
    sin_frequency: float = 1.0,
) -> float:
    """Evaluate dimensionless gas temperature g(t) at a single time value."""
    _validate_profile_args(profile, ramp_time, sin_frequency)
    if profile == "ramp":
        return float(min(max(t / ramp_time, 0.0), 1.0))
    if profile == "step":
        return 1.0 if t > 0.0 else 0.0
    # sinusoidal profile starting smoothly at 0: 0.5 * (1 - cos(2 * pi * f * t))
    return float(0.5 * (1.0 - math.cos(2.0 * math.pi * sin_frequency * t)))


def gas_temperature_numpy(
    t: np.ndarray,
    profile: str = "ramp",
    ramp_time: float = 0.1,
    sin_frequency: float = 1.0,
) -> np.ndarray:
    """Evaluate dimensionless gas temperature g(t) on a NumPy array."""
    _validate_profile_args(profile, ramp_time, sin_frequency)
    t_arr = np.asarray(t, dtype=np.float64)
    if profile == "ramp":
        return np.clip(t_arr / ramp_time, 0.0, 1.0)
    if profile == "step":
        return np.where(t_arr > 0.0, 1.0, 0.0)
    return 0.5 * (1.0 - np.cos(2.0 * math.pi * sin_frequency * t_arr))


def gas_temperature_torch(
    t: "torch.Tensor",
    profile: str = "ramp",
    ramp_time: float = 0.1,
    sin_frequency: float = 1.0,
) -> "torch.Tensor":
    """Evaluate dimensionless gas temperature g(t) on a PyTorch tensor."""
    import torch

    _validate_profile_args(profile, ramp_time, sin_frequency)
    if profile == "ramp":
        return torch.clamp(t / ramp_time, min=0.0, max=1.0)
    if profile == "step":
        return (t > 0.0).to(dtype=t.dtype)
    return 0.5 * (1.0 - torch.cos(2.0 * math.pi * sin_frequency * t))
