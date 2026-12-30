"""Phase 1: NACA 2412 airfoil geometry, Gmsh mesh generation, and normal plotting."""

import argparse
from pathlib import Path

import gmsh
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


def naca2412_surfaces(n_pts: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Return closed-TE NACA 2412 upper and lower surfaces (chord = 1.0).

    Uses -0.1036 as the final thickness coefficient for a closed trailing edge.
    """
    m = 0.02
    p = 0.4
    t = 0.12

    beta = np.linspace(0.0, np.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )

    yc = np.where(
        x < p,
        (m / (p**2)) * (2.0 * p * x - x**2),
        (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
    )
    dyc_dx = np.where(
        x < p,
        (2.0 * m / (p**2)) * (p - x),
        (2.0 * m / ((1.0 - p) ** 2)) * (p - x),
    )
    theta = np.arctan(dyc_dx)

    x_upper = x - yt * np.sin(theta)
    y_upper = yc + yt * np.cos(theta)
    x_lower = x + yt * np.sin(theta)
    y_lower = yc - yt * np.cos(theta)

    # Enforce exact endpoints at leading edge (0, 0) and trailing edge (1, 0)
    x_upper[0], y_upper[0] = 0.0, 0.0
    x_lower[0], y_lower[0] = 0.0, 0.0
    x_upper[-1], y_upper[-1] = 1.0, 0.0
    x_lower[-1], y_lower[-1] = 1.0, 0.0

    upper = np.column_stack([x_upper, y_upper])
    lower = np.column_stack([x_lower, y_lower])
    return upper, lower


def naca2412_polygon(n_pts: int = 101) -> np.ndarray:
    """Return a single closed CCW polygon (N, 2) for the NACA 2412 airfoil."""
    upper, lower = naca2412_surfaces(n_pts=n_pts)
    # LE -> lower -> TE -> upper (reversed, excluding duplicate endpoints)
    return np.vstack([lower, upper[-2:0:-1]])


def compute_boundary_edges_and_normals(
    points: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract boundary edges, midpoints, and outward unit normals from a 2D mesh."""
    edge_map: dict[tuple[int, int], tuple[int, int, int]] = {}
    for tri in triangles:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            if key in edge_map:
                edge_map[key] = (-1, -1, -1)  # interior edge
            else:
                edge_map[key] = (u, v, opp)

    boundary_edges = []
    midpoints = []
    normals = []

    for u, v, opp in edge_map.values():
        if u == -1:
            continue
        p_u = points[u]
        p_v = points[v]
        p_opp = points[opp]

        edge_vec = p_v - p_u
        length = np.linalg.norm(edge_vec)
        if length == 0.0:
            continue

        normal = np.array([edge_vec[1], -edge_vec[0]], dtype=np.float64) / length
        # Ensure normal points away from the opposite interior vertex
        if np.dot(normal, p_opp - p_u) > 0.0:
            normal = -normal

        boundary_edges.append([u, v])
        midpoints.append(0.5 * (p_u + p_v))
        normals.append(normal)

    return (
        np.array(boundary_edges, dtype=np.int64),
        np.array(midpoints, dtype=np.float64),
        np.array(normals, dtype=np.float64),
    )


def build_airfoil_mesh(
    lc: float = 0.025,
    n_curve_pts: int = 101,
    msh_path: Path | None = Path("data/geometry/naca2412.msh"),
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 2D triangular Gmsh mesh of NACA 2412 and optionally save .msh."""
    upper, lower = naca2412_surfaces(n_pts=n_curve_pts)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("naca2412")

        p_le = gmsh.model.geo.addPoint(0.0, 0.0, 0.0, lc)
        p_te = gmsh.model.geo.addPoint(1.0, 0.0, 0.0, lc)

        lower_tags = [p_le]
        for x, y in lower[1:-1]:
            lower_tags.append(gmsh.model.geo.addPoint(float(x), float(y), 0.0, lc))
        lower_tags.append(p_te)

        upper_tags = [p_te]
        for x, y in upper[-2:0:-1]:
            upper_tags.append(gmsh.model.geo.addPoint(float(x), float(y), 0.0, lc))
        upper_tags.append(p_le)

        c_lower = gmsh.model.geo.addSpline(lower_tags)
        c_upper = gmsh.model.geo.addSpline(upper_tags)

        loop = gmsh.model.geo.addCurveLoop([c_lower, c_upper])
        surface = gmsh.model.geo.addPlaneSurface([loop])
        gmsh.model.geo.synchronize()

        gmsh.model.addPhysicalGroup(1, [c_lower, c_upper], tag=1, name="surface")
        gmsh.model.addPhysicalGroup(2, [surface], tag=2, name="solid")

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc * 0.5)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc)
        gmsh.model.mesh.generate(2)

        if msh_path is not None:
            msh_path = Path(msh_path)
            msh_path.parent.mkdir(parents=True, exist_ok=True)
            gmsh.write(str(msh_path))

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)[:, :2]
        tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags)}

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=2)
        triangles_list = []
        for etype, enodes in zip(elem_types, elem_node_tags):
            if etype == 2:  # 3-node triangle
                raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 3)
                mapped = np.vectorize(tag_to_idx.__getitem__)(raw)
                triangles_list.append(mapped)

        if not triangles_list:
            raise RuntimeError("Gmsh generated no 2D triangles.")
        triangles = np.vstack(triangles_list)

        # Keep only nodes referenced by 2D triangles (avoids orphan DOFs in FEM)
        used_nodes, inverse = np.unique(triangles, return_inverse=True)
        coords = coords[used_nodes]
        triangles = inverse.reshape(-1, 3)
    finally:
        gmsh.finalize()

    return coords, triangles


def plot_mesh_and_normals(
    points: np.ndarray,
    triangles: np.ndarray,
    out_path: Path = Path("data/geometry/naca2412_mesh_normals.png"),
    stride: int = 3,
) -> None:
    """Plot the triangular mesh and outward unit normals."""
    _, midpoints, normals = compute_boundary_edges_and_normals(points, triangles)

    fig, ax = plt.subplots(figsize=(10, 4))
    triang = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
    ax.triplot(triang, lw=0.5, color="steelblue", alpha=0.8)

    ax.quiver(
        midpoints[::stride, 0],
        midpoints[::stride, 1],
        normals[::stride, 0],
        normals[::stride, 1],
        color="crimson",
        scale=18,
        width=0.0025,
        label="Outward normals",
    )

    ax.set_aspect("equal")
    ax.set_xlabel("x / chord")
    ax.set_ylabel("y / chord")
    ax.set_title(
        f"NACA 2412 Mesh ({len(points)} nodes, {len(triangles)} triangles) & Outward Normals"
    )
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NACA 2412 mesh and plot normals.")
    parser.add_argument("--lc", type=float, default=0.025, help="Target mesh size.")
    args = parser.parse_args()

    msh_path = Path("data/geometry/naca2412.msh")
    plot_path = Path("data/geometry/naca2412_mesh_normals.png")

    points, triangles = build_airfoil_mesh(lc=args.lc, msh_path=msh_path)
    edges, _, _ = compute_boundary_edges_and_normals(points, triangles)
    plot_mesh_and_normals(points, triangles, out_path=plot_path)

    print(f"Mesh saved to: {msh_path}")
    print(f"Nodes: {len(points)} | Triangles: {len(triangles)} | Boundary edges: {len(edges)}")
    print(f"Plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
