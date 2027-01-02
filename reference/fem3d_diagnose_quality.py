"""Read-only diagnostic: mesh quality, local gradients at t=0.1, and full min(theta) history."""

from pathlib import Path
import sys

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import compute_tet_volumes
from reference.fem3d import BI, FO, assemble_fem3d_system, g_gas_default
from reference.fem3d_spatial_convergence import cache_path_for

TARGET_PTS = np.array(
    [
        [0.7132, 0.1267, 1.2776],
        [0.6981, 0.1183, 1.3011],
        [0.7889, 0.0156, 0.0404],
    ],
    dtype=np.float64,
)


def tet_edge_lengths_and_aspect(points: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (min_edge, max_edge, edge_aspect_ratio) per tetrahedron."""
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    edges = np.stack(
        [np.linalg.norm(points[tets[:, j]] - points[tets[:, i]], axis=1) for i, j in pairs],
        axis=1,
    )
    e_min = edges.min(axis=1)
    e_max = edges.max(axis=1)
    return e_min, e_max, e_max / np.maximum(e_min, 1e-12)


def tet_grad_norm(points: np.ndarray, tets: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Compute |grad(theta)| inside each P1 tetrahedron."""
    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]
    mats = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=-1)  # (T, 3, 3)
    rhs = np.stack(
        [
            theta[tets[:, 1]] - theta[tets[:, 0]],
            theta[tets[:, 2]] - theta[tets[:, 0]],
            theta[tets[:, 3]] - theta[tets[:, 0]],
        ],
        axis=1,
    )  # (T, 3)
    # mats^T @ grad = rhs -> grad = inv(mats^T) @ rhs
    grads = np.linalg.solve(np.transpose(mats, (0, 2, 1)), rhs[..., None])[..., 0]
    return np.linalg.norm(grads, axis=1)


def inspect_mesh_and_targets() -> None:
    print("=== 1. Mesh Quality & Local Gradients at t = 0.1 ===")
    for lc in [0.035, 0.025]:
        d = dict(np.load(cache_path_for(lc, 3200)))
        pts, tets, th_01 = d["points"], d["tets"], d["theta_eval"][0]
        vols = compute_tet_volumes(pts, tets)
        e_min, e_max, ar = tet_edge_lengths_and_aspect(pts, tets)
        g_norm = tet_grad_norm(pts, tets, th_01)
        centroids = pts[tets].mean(axis=1)

        print(f"\n  lc = {lc:.3f} (nodes={len(pts)}, tets={len(tets)}):")
        print(
            f"    Edge length: min={e_min.min():.4f}, median={np.median(e_max):.4f}, max={e_max.max():.4f} | "
            f"Aspect ratio: median={np.median(ar):.2f}, max={ar.max():.2f} | "
            f"Min vol={vols.min():.3e}"
        )
        print(f"    |grad(theta)| at t=0.1: median={np.median(g_norm):.3f}, max={g_norm.max():.3f}")

        for pt in TARGET_PTS:
            tid = int(np.argmin(np.linalg.norm(centroids - pt, axis=1)))
            print(
                f"    Near ({pt[0]:.4f}, {pt[1]:.4f}, {pt[2]:.4f}) -> "
                f"tet_edge=[{e_min[tid]:.4f}, {e_max[tid]:.4f}], AR={ar[tid]:.2f}, "
                f"|grad(theta)|={g_norm[tid]:.3f}"
            )


def track_full_min_history() -> None:
    print("\n=== 2. Full Time-History Global Minimum on lc = 0.025 (nt = 3200) ===")
    d = dict(np.load(cache_path_for(0.025, 3200)))
    pts, tets = d["points"], d["tets"]
    nt = 3200

    sys_mats = assemble_fem3d_system(pts, tets, fo=FO, bi=BI)
    mass = diags(np.asarray(sys_mats["mass"].sum(axis=1)).ravel(), format="csc")
    bnd_mass = diags(np.asarray(sys_mats["bnd_mass"].sum(axis=1)).ravel(), format="csc")
    stiff = sys_mats["stiff"]
    bnd_vec = sys_mats["bnd_vec"]

    dt = 1.0 / nt
    lhs = (mass + dt * FO * stiff + dt * FO * BI * bnd_mass).tocsc()
    lu = splu(lhs)
    rhs_scale = dt * FO * BI

    theta = np.zeros(len(pts), dtype=np.float64)
    global_min = 0.0
    global_min_step = 0
    global_min_node = 0

    for n in range(nt):
        t_next = (n + 1) * dt
        g_next = g_gas_default(t_next)
        rhs = mass @ theta + rhs_scale * g_next * bnd_vec
        theta = lu.solve(rhs)

        step_min_idx = int(np.argmin(theta))
        step_min = float(theta[step_min_idx])
        if step_min < global_min:
            global_min = step_min
            global_min_step = n + 1
            global_min_node = step_min_idx

    p_min = pts[global_min_node]
    print(
        f"  Global min(theta) = {global_min:+.6e} at step {global_min_step}/{nt} "
        f"(t = {global_min_step * dt:.6f}), node {global_min_node} = "
        f"({p_min[0]:.4f}, {p_min[1]:.4f}, {p_min[2]:.4f})"
    )


if __name__ == "__main__":
    inspect_mesh_and_targets()
    track_full_min_history()
