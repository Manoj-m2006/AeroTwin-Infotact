"""Phase 1 tests: outward normals and sampled points inside the airfoil."""

import unittest

import numpy as np

from geometry.airfoil import build_airfoil_mesh, compute_boundary_edges_and_normals
from geometry.sampling import points_inside_airfoil, sample_airfoil_points


class TestAirfoilGeometryAndSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.points, cls.triangles = build_airfoil_mesh(lc=0.03, msh_path=None)

    def test_outward_normals(self) -> None:
        """Boundary normals must have unit length and point outside the airfoil."""
        _, midpoints, normals = compute_boundary_edges_and_normals(
            self.points, self.triangles
        )
        norms = np.linalg.norm(normals, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)

        inward = midpoints - 1e-4 * normals
        outward = midpoints + 1e-2 * normals

        self.assertTrue(
            np.all(points_inside_airfoil(inward)),
            "Stepping inward along -normal should stay inside the airfoil.",
        )
        self.assertTrue(
            np.all(~points_inside_airfoil(outward)),
            "Stepping outward along +normal should land outside the airfoil.",
        )

    def test_sampled_interior_points_inside(self) -> None:
        """All sampled uniform and near-surface interior points must be inside."""
        samples = sample_airfoil_points(
            self.points,
            self.triangles,
            n_interior_uniform=1000,
            n_interior_surface=500,
            n_boundary=200,
            seed=42,
        )
        self.assertTrue(np.all(points_inside_airfoil(samples["interior_uniform"])))
        self.assertTrue(np.all(points_inside_airfoil(samples["interior_surface"])))
        self.assertEqual(len(samples["boundary"]), 200)
        np.testing.assert_allclose(
            np.linalg.norm(samples["normals"], axis=1), 1.0, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
