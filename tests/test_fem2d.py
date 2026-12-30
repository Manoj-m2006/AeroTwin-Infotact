"""Phase 2 test: FEM solution must stay near zero when g(t) = 0."""

import unittest

import numpy as np

from geometry.airfoil import build_airfoil_mesh
from reference.fem2d import solve_fem2d


class TestFem2D(unittest.TestCase):
    def test_zero_gas_temperature_stays_zero(self) -> None:
        """With zero initial condition and g(t)=0, theta must remain ~0 everywhere."""
        points, triangles = build_airfoil_mesh(lc=0.04, msh_path=None)
        _, theta_hist = solve_fem2d(points, triangles, nt=20, g_func=lambda _t: 0.0)
        max_abs = float(np.max(np.abs(theta_hist)))
        self.assertLess(max_abs, 1e-12)


if __name__ == "__main__":
    unittest.main()
