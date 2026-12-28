"""Independent 1D transient heat-transfer finite-difference solvers."""

from __future__ import annotations

import numpy as np


def gas_temperature_1d(t: float, t_ramp: float = 0.1) -> float:
    """Dimensionless ramped gas temperature g(t) = min(t / t_ramp, 1.0)."""
    return float(min(t / t_ramp, 1.0))


def solve_heat1d_fd(
    nx: int = 201,
    nt: int = 10000,
    fo: float = 0.1,
    bi: float = 2.5,
    t_ramp: float = 0.1,
    t_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D dimensionless heat equation with explicit FTCS scheme.

    PDE: d(theta)/dt = fo * d2(theta)/dx2 on x in [0, 1], t in [0, t_max].
    IC:  theta(x, 0) = 0
    BCs: -d(theta)/dx + bi * (theta - g(t)) = 0 at x = 0 (Robin)
          d(theta)/dx = 0 at x = 1 (insulated Neumann)
    """
    x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    dx = float(x[1] - x[0])
    t = np.linspace(0.0, t_max, nt + 1, dtype=np.float64)
    dt = float(t[1] - t[0])

    r = fo * dt / (dx**2)
    if r >= 0.5:
        raise ValueError(f"FTCS scheme unstable: r = {r:.6f} >= 0.5 (dx={dx:.4e}, dt={dt:.4e})")

    theta = np.zeros((nt + 1, nx), dtype=np.float64)
    u = np.zeros(nx, dtype=np.float64)

    for n in range(nt):
        g_n = gas_temperature_1d(float(t[n]), t_ramp=t_ramp)
        u_next = u.copy()

        # Interior nodes
        u_next[1:-1] = u[1:-1] + r * (u[2:] - 2.0 * u[1:-1] + u[:-2])

        # Left Robin BC at x = 0 using ghost node
        u_ghost_left = u[1] - 2.0 * dx * bi * (u[0] - g_n)
        u_next[0] = u[0] + r * (u[1] - 2.0 * u[0] + u_ghost_left)

        # Right insulated Neumann BC at x = 1 using ghost node
        u_next[-1] = u[-1] + r * (2.0 * u[-2] - 2.0 * u[-1])

        u = u_next
        theta[n + 1] = u

    return x, t, theta


def solve_heat1d_cn(
    nx: int = 201,
    nt: int = 2000,
    fo: float = 0.1,
    bi: float = 2.5,
    t_ramp: float = 0.1,
    t_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D dimensionless heat equation with implicit Crank-Nicolson scheme.

    Provides an unconditionally stable second-order reference to cross-check FTCS.
    """
    x = np.linspace(0.0, 1.0, nx, dtype=np.float64)
    dx = float(x[1] - x[0])
    t = np.linspace(0.0, t_max, nt + 1, dtype=np.float64)
    dt = float(t[1] - t[0])
    r = fo * dt / (dx**2)

    # Assemble tridiagonal matrices A * u^{n+1} = B * u^n + rhs
    A = np.zeros((nx, nx), dtype=np.float64)
    B = np.zeros((nx, nx), dtype=np.float64)

    # Interior rows
    for i in range(1, nx - 1):
        A[i, i - 1] = -0.5 * r
        A[i, i] = 1.0 + r
        A[i, i + 1] = -0.5 * r

        B[i, i - 1] = 0.5 * r
        B[i, i] = 1.0 - r
        B[i, i + 1] = 0.5 * r

    # Left Robin BC row (i = 0) with ghost node
    A[0, 0] = 1.0 + r * (1.0 + dx * bi)
    A[0, 1] = -r
    B[0, 0] = 1.0 - r * (1.0 + dx * bi)
    B[0, 1] = r

    # Right Neumann BC row (i = nx - 1) with ghost node
    A[-1, -2] = -r
    A[-1, -1] = 1.0 + r
    B[-1, -2] = r
    B[-1, -1] = 1.0 - r

    theta = np.zeros((nt + 1, nx), dtype=np.float64)
    u = np.zeros(nx, dtype=np.float64)

    for n in range(nt):
        g_n = gas_temperature_1d(float(t[n]), t_ramp=t_ramp)
        g_np1 = gas_temperature_1d(float(t[n + 1]), t_ramp=t_ramp)
        rhs = B @ u
        rhs[0] += r * dx * bi * (g_n + g_np1)
        u = np.linalg.solve(A, rhs)
        theta[n + 1] = u

    return x, t, theta
