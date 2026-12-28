"""Tests for 3D twisted NACA 0012 blade mesh generation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from geometry.blade3d import build_blade_3d_mesh


def test_blade3d_mesh_validity(tmp_path: Path) -> None:
    """3D blade mesh must export blade.msh with valid non-degenerate tetrahedra."""
    msh_file = tmp_path / "blade.msh"
    info = build_blade_3d_mesh(mesh_size=0.008, msh_path=msh_file)
    assert msh_file.exists()
    assert len(info["nodes_xyz"]) > 100
    assert len(info["tets"]) > 200
    assert info["min_tet_vol"][0] > 0.0
    # Check span z in [0, 0.12]
    assert np.isclose(info["nodes_xyz"][:, 2].min(), 0.0, atol=1e-5)
    assert np.isclose(info["nodes_xyz"][:, 2].max(), 0.12, atol=1e-4)
