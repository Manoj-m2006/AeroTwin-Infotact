"""Material property models (constant and temperature-dependent Inconel 718)."""

from __future__ import annotations

import numpy as np
import torch


class Inconel718Material:
    """Representative Inconel 718 thermal properties in SI units.

    Reference baseline at 25 degC:
      k_0 = 11.4 W/(m*K), rho = 8190 kg/m^3, cp_0 = 435 J/(kg*K).

    Temperature-dependent linear correlations (25 degC to 1050 degC, consistent
    with Special Metals / ASM Inconel 718 datasheet trends):
      k(T)  = 11.4 + 0.0155 * (T_C - 25.0)  [W/(m*K)]
      cp(T) = 435.0 + 0.220 * (T_C - 25.0)  [J/(kg*K)]
    """

    def __init__(
        self,
        k_ref: float = 11.4,
        rho: float = 8190.0,
        cp_ref: float = 435.0,
        dk_dt: float = 0.0155,
        dcp_dt: float = 0.220,
        t_ref_c: float = 25.0,
        mode: str = "constant",
    ) -> None:
        if mode not in ("constant", "temperature_dependent"):
            raise ValueError(f"Unsupported material mode: {mode}")
        self.k_ref = float(k_ref)
        self.rho = float(rho)
        self.cp_ref = float(cp_ref)
        self.dk_dt = float(dk_dt) if mode == "temperature_dependent" else 0.0
        self.dcp_dt = float(dcp_dt) if mode == "temperature_dependent" else 0.0
        self.t_ref_c = float(t_ref_c)
        self.mode = mode

    def k_numpy(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        return self.k_ref + self.dk_dt * (np.asarray(temp_c, dtype=np.float64) - self.t_ref_c)

    def cp_numpy(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        return self.cp_ref + self.dcp_dt * (np.asarray(temp_c, dtype=np.float64) - self.t_ref_c)

    def alpha_numpy(self, temp_c: np.ndarray | float) -> np.ndarray | float:
        return self.k_numpy(temp_c) / (self.rho * self.cp_numpy(temp_c))

    def k_torch(self, temp_c: torch.Tensor) -> torch.Tensor:
        return self.k_ref + self.dk_dt * (temp_c - self.t_ref_c)

    def cp_torch(self, temp_c: torch.Tensor) -> torch.Tensor:
        return self.cp_ref + self.dcp_dt * (temp_c - self.t_ref_c)
