"""Day 3 Phase 1: Simplified 3D twisted NACA 2412 blade geometry and Gmsh tetrahedral mesh."""

import argparse
from pathlib import Path
import sys

import gmsh
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.airfoil import naca2412_surfaces

CHORD_SCALED = 1.0
SPAN_SCALED = 2.0
CHORD_MM = 50.0
SPAN_MM = 100.0
TWIST_AXIS_X = 0.25
TWIST_AXIS_Y = 0.0
TWIST_MAX_DEG = 20.0


def twist_angle_rad(z: np.ndarray | float) -> np.ndarray | float:
    """Linear twist angle (rad) from 0 deg at z=0 to 20 deg at z=SPAN_SCALED."""
    return np.deg2rad(TWIST_MAX_DEG * (z / SPAN_SCALED))


def twist_xy(x: np.ndarray, y: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate (x, y) about quarter-chord (0.25, 0) by linear twist at span z."""
    alpha = float(twist_angle_rad(z))
    ca, sa = np.cos(alpha), np.sin(alpha)
    dx = x - TWIST_AXIS_X
    dy = y - TWIST_AXIS_Y
    xr = TWIST_AXIS_X + dx * ca - dy * sa
    yr = TWIST_AXIS_Y + dx * sa + dy * ca
    return xr, yr


def untwist_xy(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse twist from span z back to untwisted NACA 2412 coordinates."""
    alpha = twist_angle_rad(z)
    ca, sa = np.cos(-alpha), np.sin(-alpha)
    dx = x - TWIST_AXIS_X
    dy = y - TWIST_AXIS_Y
    xu = TWIST_AXIS_X + dx * ca - dy * sa
    yu = TWIST_AXIS_Y + dx * sa + dy * ca
    return xu, yu


def compute_tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed volumes of 4-node tetrahedra."""
    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]
    return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0


def compute_boundary_faces_and_normals(
    points: np.ndarray, tets: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract boundary triangles, centroids, and outward unit normals from a tet mesh."""
    face_map: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
    for tet in tets:
        a, b, c, d = int(tet[0]), int(tet[1]), int(tet[2]), int(tet[3])
        for u, v, w, opp in ((a, b, c, d), (a, b, d, c), (a, c, d, b), (b, c, d, a)):
            key = tuple(sorted((u, v, w)))
            if key in face_map:
                face_map[key] = (-1, -1, -1, -1)  # interior face
            else:
                face_map[key] = (u, v, w, opp)

    bnd_faces = []
    centroids = []
    normals = []

    for u, v, w, opp in face_map.values():
        if u == -1:
            continue
        pu, pv, pw, popp = points[u], points[v], points[w], points[opp]
        tri_centroid = (pu + pv + pw) / 3.0
        tet_centroid = (pu + pv + pw + popp) / 4.0

        n = np.cross(pv - pu, pw - pu)
        norm = float(np.linalg.norm(n))
        if norm == 0.0:
            continue
        n = n / norm
        # Ensure normal points away from the adjacent tetrahedron centroid
        if np.dot(n, tet_centroid - tri_centroid) > 0.0:
            n = -n
            v, w = w, v
        bnd_faces.append([u, v, w])
        centroids.append(tri_centroid)
        normals.append(n)

    return (
        np.array(bnd_faces, dtype=np.int64),
        np.array(centroids, dtype=np.float64),
        np.array(normals, dtype=np.float64),
    )


def verify_outward_normals_against_tets(
    points: np.ndarray, tets: np.ndarray
) -> dict[str, tuple[int, int]]:
    """Verify dot(normal, tet_centroid - tri_centroid) < 0 separately for skin, root, tip."""
    face_map: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
    for tet in tets:
        a, b, c, d = int(tet[0]), int(tet[1]), int(tet[2]), int(tet[3])
        for u, v, w, opp in ((a, b, c, d), (a, b, d, c), (a, c, d, b), (b, c, d, a)):
            key = tuple(sorted((u, v, w)))
            if key in face_map:
                face_map[key] = (-1, -1, -1, -1)
            else:
                face_map[key] = (u, v, w, opp)

    counts = {"skin": [0, 0], "root": [0, 0], "tip": [0, 0]}
    bnd_faces, centroids, normals = compute_boundary_faces_and_normals(points, tets)

    for face, tri_c, n in zip(bnd_faces, centroids, normals):
        key = tuple(sorted((int(face[0]), int(face[1]), int(face[2]))))
        u, v, w, opp = face_map[key]
        tet_c = (points[u] + points[v] + points[w] + points[opp]) / 4.0

        if abs(tri_c[2] - 0.0) < 1e-6 and abs(n[2] + 1.0) < 1e-3:
            region = "root"
        elif abs(tri_c[2] - SPAN_SCALED) < 1e-6 and abs(n[2] - 1.0) < 1e-3:
            region = "tip"
        else:
            region = "skin"

        counts[region][0] += 1
        if np.dot(n, tet_c - tri_c) < 0.0:
            counts[region][1] += 1

    return {k: (v[0], v[1]) for k, v in counts.items()}


def build_simple_blade_mesh(
    lc: float = 0.06,
    n_sections: int = 11,
    n_curve_pts: int = 70,
    msh_path: Path | None = Path("data/geometry_3d/blade_simple.msh"),
) -> tuple[np.ndarray, np.ndarray]:
    """Build 3D tetrahedral mesh of the simplified twisted NACA 2412 blade."""
    upper, lower = naca2412_surfaces(n_pts=n_curve_pts)
    z_levels = np.linspace(0.0, SPAN_SCALED, n_sections)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("blade_simple_3d")

        wire_tags = []
        for z in z_levels:
            zf = float(z)
            xu, yu = twist_xy(upper[:, 0], upper[:, 1], zf)
            xl, yl = twist_xy(lower[:, 0], lower[:, 1], zf)

            p_le = gmsh.model.occ.addPoint(float(xu[0]), float(yu[0]), zf, lc)
            p_te = gmsh.model.occ.addPoint(float(xu[-1]), float(yu[-1]), zf, lc)

            up_pts = [p_le] + [
                gmsh.model.occ.addPoint(float(x), float(y), zf, lc)
                for x, y in zip(xu[1:-1], yu[1:-1])
            ] + [p_te]
            lo_pts = [p_te] + [
                gmsh.model.occ.addPoint(float(x), float(y), zf, lc)
                for x, y in zip(xl[-2:0:-1], yl[-2:0:-1])
            ] + [p_le]

            c_up = gmsh.model.occ.addSpline(up_pts)
            c_lo = gmsh.model.occ.addSpline(lo_pts)
            wire_tags.append(gmsh.model.occ.addWire([c_up, c_lo]))

        vols = gmsh.model.occ.addThruSections(wire_tags, makeSolid=True, makeRuled=False)
        gmsh.model.occ.synchronize()

        vol_tags = [tag for dim, tag in vols if dim == 3]
        if len(vol_tags) != 1:
            raise RuntimeError(f"Expected 1 solid volume, got {len(vol_tags)}.")
        gmsh.model.addPhysicalGroup(3, vol_tags, tag=1, name="blade_solid")

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc * 0.5)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)
        gmsh.model.mesh.generate(3)

        if msh_path is not None:
            msh_path = Path(msh_path)
            msh_path.parent.mkdir(parents=True, exist_ok=True)
            gmsh.write(str(msh_path))

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags)}

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
        tet_list = []
        for etype, enodes in zip(elem_types, elem_node_tags):
            if etype == 4:  # 4-node tetrahedron
                raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
                mapped = np.vectorize(tag_to_idx.__getitem__)(raw)
                tet_list.append(mapped)

        if not tet_list:
            raise RuntimeError("Gmsh generated no 3D tetrahedra.")
        tets = np.vstack(tet_list)

        # Strip unreferenced 0D/1D/2D nodes so FEM has zero orphan DOFs
        used_nodes, inverse = np.unique(tets, return_inverse=True)
        coords = coords[used_nodes]
        tets = inverse.reshape(-1, 4)

        # Ensure positive orientation for every tetrahedron
        signed_vols = compute_tet_volumes(coords, tets)
        neg = signed_vols < 0.0
        if np.any(neg):
            tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
            signed_vols = compute_tet_volumes(coords, tets)
        if np.any(signed_vols <= 0.0):
            raise RuntimeError("Mesh contains degenerate/non-positive volume tetrahedra.")
    finally:
        gmsh.finalize()

    return coords, tets


def plot_blade_mesh_and_normals(
    points: np.ndarray,
    tets: np.ndarray,
    out_path: Path = Path("data/geometry_3d/blade_simple_mesh_normals.png"),
    normal_stride: int = 12,
) -> None:
    """Save 3D surface mesh and outward normal preview under data/geometry_3d/."""
    bnd_faces, centroids, normals = compute_boundary_faces_and_normals(points, tets)

    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        triangles=bnd_faces,
        color="lightsteelblue",
        edgecolor="steelblue",
        linewidth=0.15,
        alpha=0.85,
    )
    ax.quiver(
        centroids[::normal_stride, 0],
        centroids[::normal_stride, 1],
        centroids[::normal_stride, 2],
        normals[::normal_stride, 0],
        normals[::normal_stride, 1],
        normals[::normal_stride, 2],
        length=0.12,
        color="crimson",
        linewidth=0.7,
        label="Outward normals",
    )

    ax.set_xlabel("x / chord (chord=50 mm)")
    ax.set_ylabel("y / chord")
    ax.set_zlabel("z / chord (span=100 mm)")
    ax.set_box_aspect((1.0, 0.4, 2.0))
    ax.set_title(
        f"Simplified 3D NACA 2412 Blade ({len(points)} nodes, {len(tets)} tets, {len(bnd_faces)} bnd faces)"
    )
    ax.legend(loc="upper right")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3D simplified NACA 2412 blade mesh.")
    parser.add_argument("--lc", type=float, default=0.06, help="Target 3D mesh size (scaled).")
    args = parser.parse_args()

    msh_path = Path("data/geometry_3d/blade_simple.msh")
    plot_path = Path("data/geometry_3d/blade_simple_mesh_normals.png")

    points, tets = build_simple_blade_mesh(lc=args.lc, msh_path=msh_path)
    vols = compute_tet_volumes(points, tets)
    bnd_faces, _, _ = compute_boundary_faces_and_normals(points, tets)
    plot_blade_mesh_and_normals(points, tets, out_path=plot_path)

    bb_min = points.min(axis=0)
    bb_max = points.max(axis=0)
    print(f"Mesh saved to: {msh_path}")
    print(f"Plot saved to: {plot_path}")
    print(f"Nodes: {len(points)} | Tetrahedra: {len(tets)} | Boundary faces: {len(bnd_faces)}")
    print(f"Total volume (scaled): {vols.sum():.6f} (chord^3) | Min tet vol: {vols.min():.3e}")
    print(
        f"Scaled bbox: X=[{bb_min[0]:.4f}, {bb_max[0]:.4f}], "
        f"Y=[{bb_min[1]:.4f}, {bb_max[1]:.4f}], Z=[{bb_min[2]:.4f}, {bb_max[2]:.4f}]"
    )
    print(
        f"Physical bbox (mm, chord=50 mm): "
        f"X=[{bb_min[0]*CHORD_MM:.2f}, {bb_max[0]*CHORD_MM:.2f}], "
        f"Y=[{bb_min[1]*CHORD_MM:.2f}, {bb_max[1]*CHORD_MM:.2f}], "
        f"Z=[{bb_min[2]*CHORD_MM:.2f}, {bb_max[2]*CHORD_MM:.2f}]"
    )


if __name__ == "__main__":
    main()
