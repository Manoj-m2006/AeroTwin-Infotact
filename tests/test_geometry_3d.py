"""Day 3 Phase 1 tests: 3D blade geometry, tet volumes, outward normals, and sampling."""

import unittest

import numpy as np

from geometry_3d.blade_simple import (
    CHORD_MM,
    SPAN_MM,
    SPAN_SCALED,
    build_simple_blade_mesh,
    compute_boundary_faces_and_normals,
    compute_tet_volumes,
    verify_outward_normals_against_tets,
)
from geometry_3d.sampling_3d import points_inside_blade_3d, sample_blade_3d_points


class TestBlade3DGeometryAndSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.points, cls.tets = build_simple_blade_mesh(lc=0.05, msh_path=None)

    def test_dimensions_and_positive_tet_volumes(self) -> None:
        """Verify 50 mm chord, 100 mm span, and strictly positive tetrahedral volumes."""
        vols = compute_tet_volumes(self.points, self.tets)
        self.assertTrue(np.all(vols > 0.0), "All tetrahedra must have positive volume.")

        z_min, z_max = float(self.points[:, 2].min()), float(self.points[:, 2].max())
        self.assertAlmostEqual(z_min, 0.0, places=6)
        self.assertAlmostEqual(z_max, SPAN_SCALED, places=6)
        self.assertAlmostEqual((z_max - z_min) * CHORD_MM, SPAN_MM, places=4)

        # At z=0 (0 deg twist), x should span [0.0, 1.0] (50 mm chord)
        z0_pts = self.points[np.isclose(self.points[:, 2], 0.0, atol=1e-6)]
        self.assertAlmostEqual(float(z0_pts[:, 0].min()), 0.0, places=5)
        self.assertAlmostEqual(float(z0_pts[:, 0].max()), 1.0, places=5)

    def test_outward_normals_3d(self) -> None:
        """All 3D boundary normals must have unit length and point outward."""
        _, centroids, normals = compute_boundary_faces_and_normals(self.points, self.tets)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-12)

        region_counts = verify_outward_normals_against_tets(self.points, self.tets)
        for region, (total, ok) in region_counts.items():
            print(f"Normal orientation check [{region}]: {ok}/{total} outward")
            self.assertGreater(total, 0, f"Expected boundary faces in region {region}")
            self.assertEqual(ok, total, f"Inward normals found in region {region}")

        inward = centroids - 1e-4 * normals
        outward = centroids + 1e-2 * normals
        self.assertTrue(np.all(points_inside_blade_3d(inward)))
        self.assertTrue(np.all(~points_inside_blade_3d(outward)))

    def test_sampled_3d_interior_points_inside(self) -> None:
        """All sampled volume-uniform and near-surface 3D points must be inside."""
        samples = sample_blade_3d_points(
            self.points,
            self.tets,
            n_interior_uniform=1000,
            n_interior_surface=500,
            n_boundary=300,
            seed=42,
        )
        self.assertTrue(np.all(points_inside_blade_3d(samples["interior_uniform"])))
        self.assertTrue(np.all(points_inside_blade_3d(samples["interior_surface"])))
        np.testing.assert_allclose(
            np.linalg.norm(samples["normals"], axis=1), 1.0, atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
