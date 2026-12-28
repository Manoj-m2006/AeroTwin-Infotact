"""3D simplified turbine blade geometry (twisted & tapered NACA 0012) via Gmsh."""

from __future__ import annotations

from pathlib import Path
import sys

import gmsh
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from geometry.airfoil2d import generate_naca0012_boundary


def transform_section(
    xy: np.ndarray,
    scale: float,
    twist_deg: float,
    pivot_xy: tuple[float, float],
) -> np.ndarray:
    """Scale and twist a 2D airfoil section around pivot_xy."""
    px, py = pivot_xy
    shifted = xy * scale - np.array([px * scale, py * scale])
    theta = np.deg2rad(twist_deg)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    rotated = shifted @ rot.T
    return rotated + np.array([px, py])


def build_blade_3d_mesh(
    chord_root: float = 0.08,
    taper_ratio: float = 0.70,
    span_m: float = 0.12,
    tip_twist_deg: float = 20.0,
    mesh_size: float = 0.0045,
    n_sections: int = 7,
    msh_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Generate a 3D tetrahedral mesh of a twisted, tapered NACA 0012 blade.

    Note: This is a simplified synthetic blade geometry for PINN research,
    not a proprietary industrial turbine blade.
    """
    if msh_path is None:
        msh_path = ROOT_DIR / "data" / "geometry" / "blade.msh"
    msh_path.parent.mkdir(parents=True, exist_ok=True)

    base_xy, _ = generate_naca0012_boundary(chord=chord_root, n_per_surface=45)
    pivot = (0.25 * chord_root, 0.0)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size * 0.6)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    try:
        gmsh.model.add("aerotwin_blade_3d")
        wire_tags = []
        z_vals = np.linspace(0.0, span_m, n_sections)

        for z in z_vals:
            frac = float(z / span_m)
            scale = 1.0 - (1.0 - taper_ratio) * frac
            twist = tip_twist_deg * frac
            sec_xy = transform_section(base_xy, scale=scale, twist_deg=twist, pivot_xy=pivot)

            pt_tags = [
                gmsh.model.occ.addPoint(float(x), float(y), float(z))
                for x, y in sec_xy
            ]
            # Closed BSpline through airfoil section points
            curve_tag = gmsh.model.occ.addBSpline(pt_tags + [pt_tags[0]])
            wire_tag = gmsh.model.occ.addCurveLoop([curve_tag])
            wire_tags.append(wire_tag)

        gmsh.model.occ.addThruSections(wire_tags, makeSolid=True, makeRuled=True)
        gmsh.model.occ.synchronize()

        # Tag root (z ~ 0) vs hot-gas surfaces
        root_surfs = []
        gas_surfs = []
        for dim, tag in gmsh.model.getEntities(dim=2):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
            if abs(zmin) < 1e-6 and abs(zmax) < 1e-6:
                root_surfs.append(tag)
            else:
                gas_surfs.append(tag)

        if root_surfs:
            gmsh.model.addPhysicalGroup(2, root_surfs, name="blade_root")
        if gas_surfs:
            gmsh.model.addPhysicalGroup(2, gas_surfs, name="blade_gas_surface")

        vols = [tag for _, tag in gmsh.model.getEntities(dim=3)]
        gmsh.model.addPhysicalGroup(3, vols, name="blade_volume")

        gmsh.model.mesh.generate(3)
        gmsh.write(str(msh_path))

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        nodes_xyz = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        tag_to_idx = {int(t): idx for idx, t in enumerate(node_tags)}

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
        tet_idx = list(elem_types).index(4)  # 4 = 4-node tetrahedron
        tet_nodes = np.asarray(elem_node_tags[tet_idx], dtype=np.int64).reshape(-1, 4)
        tets = np.vectorize(tag_to_idx.__getitem__)(tet_nodes)

        # Validate positive tetrahedral volumes
        p0 = nodes_xyz[tets[:, 0]]
        p1 = nodes_xyz[tets[:, 1]]
        p2 = nodes_xyz[tets[:, 2]]
        p3 = nodes_xyz[tets[:, 3]]
        signed_vols = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0
        n_invalid = int(np.sum(np.abs(signed_vols) <= 1e-15))
        if n_invalid > 0:
            raise ValueError(f"Mesh contains {n_invalid} degenerate tetrahedra.")

        # Save 3D visualization
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        sample = nodes_xyz[:: max(len(nodes_xyz) // 1500, 1)]
        sc = ax.scatter(
            sample[:, 0] * 1000.0,
            sample[:, 1] * 1000.0,
            sample[:, 2] * 1000.0,
            c=sample[:, 2] * 1000.0,
            cmap="viridis",
            s=6,
            alpha=0.75,
        )
        plt.colorbar(sc, ax=ax, label="Span z [mm]", shrink=0.7)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_zlabel("z [mm]")
        ax.set_title(f"3D Twisted NACA 0012 Blade Mesh ({len(nodes_xyz)} nodes, {len(tets)} tets)")
        plt.tight_layout()
        plt.savefig(msh_path.parent / "blade3d.png", dpi=150)
        plt.close()

        return {
            "nodes_xyz": nodes_xyz,
            "tets": tets,
            "min_tet_vol": np.array([float(np.min(np.abs(signed_vols)))]),
        }
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    info = build_blade_3d_mesh()
    print(
        f"3D blade mesh generated: {len(info['nodes_xyz'])} nodes, "
        f"{len(info['tets'])} tetrahedra, min |vol|={info['min_tet_vol'][0]:.3e} m^3"
    )
