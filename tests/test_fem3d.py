"""Day 3 Phase 2 tests: 3D FEM mesh loading, SPD system, BCs, and heating behavior."""

import unittest

import numpy as np

from geometry_3d.blade_simple import compute_boundary_faces_and_normals, compute_tet_volumes
from reference.fem3d import (
    MSH_PATH,
    assemble_fem3d_system,
    load_tet_mesh_from_msh,
    solve_fem3d,
)


class TestFem3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.points, cls.tets = load_tet_mesh_from_msh(MSH_PATH)

    def test_mesh_loading_and_boundary_facets(self) -> None:
        """Loaded mesh must have positive tet volumes and matching boundary facets."""
        vols = compute_tet_volumes(self.points, self.tets)
        self.assertTrue(np.all(vols > 0.0))

        bnd_faces, _, _ = compute_boundary_faces_and_normals(self.points, self.tets)
        sys_mats = assemble_fem3d_system(self.points, self.tets)
        self.assertEqual(len(sys_mats["mesh"].boundary_facets()), len(bnd_faces))

    def test_system_symmetry_and_positive_definiteness(self) -> None:
        """Assembled backward Euler matrix must be symmetric positive definite."""
        sys_mats = assemble_fem3d_system(self.points, self.tets)
        dt = 0.01
        lhs = (
            sys_mats["mass"]
            + dt * sys_mats["fo"] * sys_mats["stiff"]
            + dt * sys_mats["fo"] * sys_mats["bi"] * sys_mats["bnd_mass"]
        )
        sym_err = np.abs(lhs - lhs.T).max()
        self.assertLess(float(sym_err), 1e-12)

        rng = np.random.default_rng(0)
        for _ in range(5):
            v = rng.standard_normal(len(self.points))
            self.assertGreater(float(v @ (lhs @ v)), 0.0)

    def test_zero_forcing_stays_zero(self) -> None:
        """With zero IC and g(t)=0, temperature must stay ~0 everywhere."""
        res = solve_fem3d(self.points, self.tets, nt=20, g_func=lambda _t: 0.0)
        self.assertLess(float(np.max(np.abs(res["theta_hist"]))), 1e-12)

    def test_heating_bounds_and_energy_conservation(self) -> None:
        """With g(t)=min(t/0.1, 1) and lumped mass, theta is bounded in [0,1] and conserves energy."""
        res = solve_fem3d(self.points, self.tets, nt=50, lump_mass=True)
        th = res["theta_hist"]
        self.assertTrue(np.all(np.isfinite(th)))
        np.testing.assert_allclose(th[0], 0.0, atol=1e-14)
        self.assertGreaterEqual(float(th.min()), -1e-12)
        self.assertLessEqual(float(th.max()), 1.0 + 1e-12)
        self.assertGreater(float(th[-1].mean()), float(th[1].mean()))
        self.assertLess(res["energy_rel_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
