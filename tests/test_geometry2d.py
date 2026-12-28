"""Tests for 2D NACA 0012 airfoil geometry and sampling."""

from __future__ import annotations

from pathlib import Path
import sys

from matplotlib.path import Path as MplPath
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from geometry.airfoil2d import (
    build_and_save_2d_airfoil,
    generate_naca0012_boundary,
    sample_airfoil_interior,
)


def test_naca0012_dimensions_and_normals() -> None:
    """Verify chord length, 12% max thickness, and unit outward normals."""
    chord = 0.08
    boundary, normals = generate_naca0012_boundary(chord=chord, n_per_surface=200)

    assert np.isclose(boundary[:, 0].min(), 0.0, atol=1e-6)
    assert np.isclose(boundary[:, 0].max(), chord, atol=1e-6)
    max_thickness = boundary[:, 1].max() - boundary[:, 1].min()
    assert np.isclose(max_thickness / chord, 0.12, atol=2e-3)

    # Unit normal magnitudes
    lengths = np.linalg.norm(normals, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-10)

    # Outward direction check: centroid + small inward step vs outward step
    centroid = boundary.mean(axis=0)
    dots = np.sum((boundary - centroid) * normals, axis=1)
    # Almost all normals should point away from centroid
    assert np.mean(dots > 0.0) > 0.9


def test_interior_sampling_containment() -> None:
    """All sampled interior points must lie strictly inside the airfoil polygon."""
    boundary, _ = generate_naca0012_boundary(chord=0.08, n_per_surface=150)
    interior = sample_airfoil_interior(boundary, n_points=500, seed=123)
    assert interior.shape == (500, 2)
    assert MplPath(boundary).contains_points(interior).all()


def test_build_and_save_2d_airfoil(tmp_path: Path, monkeypatch) -> None:
    """Verify geometry artifact generation."""
    out = build_and_save_2d_airfoil(chord=0.08, n_per_surface=100, n_interior=500, seed=7)
    assert out.exists()
    data = np.load(out)
    assert "boundary" in data and "normals" in data and "interior" in data
