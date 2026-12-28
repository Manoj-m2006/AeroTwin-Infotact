"""Reference numerical solvers and boundary profiles for AeroTwin."""

from reference.fd1d import (
    FDSolution,
    check_grid_convergence,
    solve_crank_nicolson,
    solve_ftcs,
    solve_reference,
)
from reference.profiles import (
    gas_temperature_numpy,
    gas_temperature_scalar,
    gas_temperature_torch,
)

__all__ = [
    "FDSolution",
    "check_grid_convergence",
    "gas_temperature_numpy",
    "gas_temperature_scalar",
    "gas_temperature_torch",
    "solve_crank_nicolson",
    "solve_ftcs",
    "solve_reference",
]
