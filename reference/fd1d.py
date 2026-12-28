"""Parameterized 1D transient heat equation finite-difference reference solvers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from reference.profiles import gas_temperature_scalar

VALID_RIGHT_BCS = ("neumann", "dirichlet", "robin")
VALID_METHODS = ("ftcs", "crank_nicolson")


@dataclass(frozen=True)
class FDSolution:
    """Container for a 1D transient heat finite-difference solution."""

    x: np.ndarray
    t: np.ndarray
    theta: np.ndarray
    method: str
    fo: float
    bi: float
    r: float


def _validate_fd_inputs(
    fo: float,
    bi: float,
    nx: int,
    nt: int,
    x_min: float,
    x_max: float,
    t_max: float,
    right_bc: str,
    right_bi: float,
) -> None:
    if not math.isfinite(fo) or fo <= 0.0:
        raise ValueError(f"fo must be finite and > 0, got {fo!r}")
    if not math.isfinite(bi) or bi < 0.0:
        raise ValueError(f"bi must be finite and >= 0, got {bi!r}")
    if nx < 3:
        raise ValueError(f"nx must be >= 3, got {nx!r}")
    if nt < 1:
        raise ValueError(f"nt must be >= 1, got {nt!r}")
    if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
        raise ValueError(f"Invalid spatial domain [{x_min}, {x_max}]")
    if not math.isfinite(t_max) or t_max <= 0.0:
        raise ValueError(f"t_max must be finite and > 0, got {t_max!r}")
    if right_bc not in VALID_RIGHT_BCS:
        raise ValueError(f"right_bc must be one of {VALID_RIGHT_BCS}, got {right_bc!r}")
    if not math.isfinite(right_bi) or right_bi < 0.0:
        raise ValueError(f"right_bi must be finite and >= 0, got {right_bi!r}")


def _thomas_solve(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve a tridiagonal linear system Ax = rhs using the Thomas algorithm."""
    n = len(diag)
    c_prime = np.empty(n - 1, dtype=np.float64)
    d_prime = np.empty(n, dtype=np.float64)

    c_prime[0] = upper[0] / diag[0]
    d_prime[0] = rhs[0] / diag[0]

    for i in range(1, n):
        denom = diag[i] - lower[i - 1] * c_prime[i - 1]
        if i < n - 1:
            c_prime[i] = upper[i] / denom
        d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

    x = np.empty(n, dtype=np.float64)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def solve_ftcs(
    fo: float = 0.1,
    bi: float = 2.5,
    nx: int = 201,
    nt: int = 10000,
    x_min: float = 0.0,
    x_max: float = 1.0,
    t_max: float = 1.0,
    gas_profile: str = "ramp",
    ramp_time: float = 0.1,
    sin_frequency: float = 1.0,
    right_bc: str = "neumann",
    right_bc_value: float = 0.0,
    right_bi: float = 0.0,
) -> FDSolution:
    """Solve the 1D transient heat equation using explicit FTCS finite differences."""
    _validate_fd_inputs(fo, bi, nx, nt, x_min, x_max, t_max, right_bc, right_bi)

    x = np.linspace(x_min, x_max, nx, dtype=np.float64)
    dx = x[1] - x[0]
    t = np.linspace(0.0, t_max, nt + 1, dtype=np.float64)
    dt = t[1] - t[0]
    r = fo * dt / (dx**2)
    if r >= 0.5:
        raise ValueError(
            f"FTCS unstable: r = {r:.4f} >= 0.5. Increase nt, decrease nx, or use 'crank_nicolson'."
        )

    theta = np.zeros((nt + 1, nx), dtype=np.float64)
    u = np.zeros(nx, dtype=np.float64)

    for n in range(nt):
        g_n = gas_temperature_scalar(
            float(t[n]), profile=gas_profile, ramp_time=ramp_time, sin_frequency=sin_frequency
        )
        u_next = u.copy()

        # Interior points
        u_next[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])

        # Left boundary (x = x_min): -dtheta/dx + Bi * (theta - g(t)) = 0
        u_ghost_left = u[1] - 2.0 * dx * bi * (u[0] - g_n)
        u_next[0] = u[0] + r * (u[1] - 2.0 * u[0] + u_ghost_left)

        # Right boundary (x = x_max)
        if right_bc == "neumann":
            u_ghost_right = u[-2] + 2.0 * dx * right_bc_value
            u_next[-1] = u[-1] + r * (u[-2] - 2.0 * u[-1] + u_ghost_right)
        elif right_bc == "dirichlet":
            u_next[-1] = right_bc_value
        else:
            u_ghost_right = u[-2] - 2.0 * dx * right_bi * (u[-1] - right_bc_value)
            u_next[-1] = u[-1] + r * (u[-2] - 2.0 * u[-1] + u_ghost_right)

        u = u_next
        theta[n + 1] = u

    return FDSolution(x=x, t=t, theta=theta, method="ftcs", fo=fo, bi=bi, r=r)


def solve_crank_nicolson(
    fo: float = 0.1,
    bi: float = 2.5,
    nx: int = 201,
    nt: int = 1000,
    x_min: float = 0.0,
    x_max: float = 1.0,
    t_max: float = 1.0,
    gas_profile: str = "ramp",
    ramp_time: float = 0.1,
    sin_frequency: float = 1.0,
    right_bc: str = "neumann",
    right_bc_value: float = 0.0,
    right_bi: float = 0.0,
) -> FDSolution:
    """Solve the 1D transient heat equation using implicit Crank-Nicolson (unconditionally stable)."""
    _validate_fd_inputs(fo, bi, nx, nt, x_min, x_max, t_max, right_bc, right_bi)

    x = np.linspace(x_min, x_max, nx, dtype=np.float64)
    dx = x[1] - x[0]
    t = np.linspace(0.0, t_max, nt + 1, dtype=np.float64)
    dt = t[1] - t[0]
    r = fo * dt / (dx**2)
    lam = 0.5 * r

    # Precompute constant tridiagonal LHS coefficients (A * u^{n+1} = rhs)
    lower = np.full(nx - 1, -lam, dtype=np.float64)
    diag = np.full(nx, 1.0 + 2.0 * lam, dtype=np.float64)
    upper = np.full(nx - 1, -lam, dtype=np.float64)

    # Left Robin BC row: (1 + 2*lam*(1 + dx*Bi)) u_0 - 2*lam u_1
    diag[0] = 1.0 + 2.0 * lam * (1.0 + dx * bi)
    upper[0] = -2.0 * lam

    # Right BC row
    if right_bc == "neumann":
        lower[-1] = -2.0 * lam
        diag[-1] = 1.0 + 2.0 * lam
    elif right_bc == "dirichlet":
        lower[-1] = 0.0
        diag[-1] = 1.0
    else:
        lower[-1] = -2.0 * lam
        diag[-1] = 1.0 + 2.0 * lam * (1.0 + dx * right_bi)

    theta = np.zeros((nt + 1, nx), dtype=np.float64)
    u = np.zeros(nx, dtype=np.float64)
    rhs = np.empty(nx, dtype=np.float64)

    for n in range(nt):
        g_n = gas_temperature_scalar(
            float(t[n]), profile=gas_profile, ramp_time=ramp_time, sin_frequency=sin_frequency
        )
        g_np1 = gas_temperature_scalar(
            float(t[n + 1]), profile=gas_profile, ramp_time=ramp_time, sin_frequency=sin_frequency
        )

        # Interior RHS
        rhs[1:-1] = lam * u[:-2] + (1.0 - 2.0 * lam) * u[1:-1] + lam * u[2:]

        # Left Robin BC RHS
        rhs[0] = (
            (1.0 - 2.0 * lam * (1.0 + dx * bi)) * u[0]
            + 2.0 * lam * u[1]
            + 2.0 * lam * dx * bi * (g_n + g_np1)
        )

        # Right BC RHS
        if right_bc == "neumann":
            rhs[-1] = (
                2.0 * lam * u[-2]
                + (1.0 - 2.0 * lam) * u[-1]
                + 4.0 * lam * dx * right_bc_value
            )
        elif right_bc == "dirichlet":
            rhs[-1] = right_bc_value
        else:
            rhs[-1] = (
                2.0 * lam * u[-2]
                + (1.0 - 2.0 * lam * (1.0 + dx * right_bi)) * u[-1]
                + 4.0 * lam * dx * right_bi * right_bc_value
            )

        u = _thomas_solve(lower, diag, upper, rhs)
        theta[n + 1] = u

    return FDSolution(x=x, t=t, theta=theta, method="crank_nicolson", fo=fo, bi=bi, r=r)


def solve_reference(
    physics: Any | None = None,
    method: str = "crank_nicolson",
    nx: int = 201,
    nt: int | None = None,
) -> FDSolution:
    """Solve a reference solution from an optional PhysicsConfig-compatible object."""
    if method not in VALID_METHODS:
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")

    if nt is None:
        nt = 10000 if method == "ftcs" else 1000

    kwargs: dict[str, Any] = {"nx": nx, "nt": nt}
    if physics is not None:
        kwargs.update(
            {
                "fo": physics.fo,
                "bi": physics.bi,
                "x_min": physics.x_min,
                "x_max": physics.x_max,
                "t_max": physics.t_max,
                "gas_profile": physics.gas_profile,
                "ramp_time": physics.ramp_time,
                "sin_frequency": physics.sin_frequency,
                "right_bc": physics.right_bc,
                "right_bc_value": physics.right_bc_value,
                "right_bi": physics.right_bi,
            }
        )

    if method == "ftcs":
        return solve_ftcs(**kwargs)
    return solve_crank_nicolson(**kwargs)


def check_grid_convergence(
    coarse: FDSolution,
    fine: FDSolution,
) -> dict[str, float]:
    """Measure final-time discrepancy between a coarse and fine reference solution."""
    coarse_on_fine = np.interp(fine.x, coarse.x, coarse.theta[-1])
    diff = coarse_on_fine - fine.theta[-1]
    ref_norm = float(np.linalg.norm(fine.theta[-1]))
    rel_l2_pct = float(np.linalg.norm(diff) / ref_norm * 100.0) if ref_norm > 0 else 0.0
    return {
        "rel_l2_pct": rel_l2_pct,
        "max_abs_error": float(np.max(np.abs(diff))),
        "mae": float(np.mean(np.abs(diff))),
    }
