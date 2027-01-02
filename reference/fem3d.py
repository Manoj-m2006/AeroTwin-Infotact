"""Day 3 Phase 2: Independent 3D transient heat FEM reference solver (scikit-fem)."""

import argparse
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Callable

import gmsh
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTetP1, FacetBasis, LinearForm, MeshTet
from skfem.helpers import dot, grad

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import (
    CHORD_MM,
    SPAN_MM,
    SPAN_SCALED,
    build_simple_blade_mesh,
    compute_boundary_faces_and_normals,
    compute_tet_volumes,
)

FO = 0.0163
BI = 2.5
EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]
MSH_PATH = Path("data/geometry_3d/blade_simple.msh")


def g_gas_default(t: float) -> float:
    """Dimensionless gas temperature ramp g(t) = min(t / 0.1, 1.0)."""
    return min(t / 0.1, 1.0)


def load_tet_mesh_from_msh(msh_path: Path = MSH_PATH) -> tuple[np.ndarray, np.ndarray]:
    """Read an existing 3D Gmsh .msh file without regenerating it."""
    if not msh_path.exists():
        raise FileNotFoundError(f"Mesh file not found: {msh_path}")

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.open(str(msh_path))
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.asarray(node_coords, dtype=np.float64).reshape(-1, 3)
        tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags)}

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(dim=3)
        tet_list = []
        for etype, enodes in zip(elem_types, elem_node_tags):
            if etype == 4:
                raw = np.asarray(enodes, dtype=np.int64).reshape(-1, 4)
                mapped = np.vectorize(tag_to_idx.__getitem__)(raw)
                tet_list.append(mapped)
        if not tet_list:
            raise RuntimeError(f"No 3D tetrahedra found in {msh_path}")
        tets = np.vstack(tet_list)

        used_nodes, inverse = np.unique(tets, return_inverse=True)
        coords = coords[used_nodes]
        tets = inverse.reshape(-1, 4)

        vols = compute_tet_volumes(coords, tets)
        neg = vols < 0.0
        if np.any(neg):
            tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
            vols = compute_tet_volumes(coords, tets)
        if np.any(vols <= 0.0):
            raise RuntimeError("Mesh contains non-positive volume tetrahedra.")
    finally:
        gmsh.finalize()

    return coords, tets


def assemble_fem3d_system(
    points: np.ndarray, triangles_tets: np.ndarray, fo: float = FO, bi: float = BI
) -> dict:
    """Assemble 3D P1 tetrahedral mass, stiffness, and Robin boundary matrices."""
    mesh = MeshTet(points.T, triangles_tets.T)
    basis = Basis(mesh, ElementTetP1())
    fbasis = FacetBasis(mesh, ElementTetP1())

    mass = BilinearForm(lambda u, v, w: u * v).assemble(basis)
    stiff = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
    bnd_mass = BilinearForm(lambda u, v, w: u * v).assemble(fbasis)
    bnd_vec = LinearForm(lambda v, w: v).assemble(fbasis)
    vol_vec = LinearForm(lambda v, w: v).assemble(basis)

    return {
        "mesh": mesh,
        "basis": basis,
        "fbasis": fbasis,
        "mass": mass,
        "stiff": stiff,
        "bnd_mass": bnd_mass,
        "bnd_vec": bnd_vec,
        "vol_vec": vol_vec,
        "fo": fo,
        "bi": bi,
    }


def solve_fem3d(
    points: np.ndarray,
    tets: np.ndarray,
    nt: int = 400,
    fo: float = FO,
    bi: float = BI,
    g_func: Callable[[float], float] = g_gas_default,
    lump_mass: bool = True,
) -> dict:
    """Solve 3D transient heat equation using P1 tetrahedra and backward Euler.

    Uses row-sum mass lumping by default to avoid consistent-mass undershoots
    while preserving exact discrete energy conservation.
    """
    t0 = time.perf_counter()
    tracemalloc.start()

    sys_mats = assemble_fem3d_system(points, tets, fo=fo, bi=bi)
    mass = sys_mats["mass"]
    stiff = sys_mats["stiff"]
    bnd_mass = sys_mats["bnd_mass"]
    bnd_vec = sys_mats["bnd_vec"]
    vol_vec = sys_mats["vol_vec"]

    if lump_mass:
        mass = diags(np.asarray(mass.sum(axis=1)).ravel(), format="csc")
        bnd_mass = diags(np.asarray(bnd_mass.sum(axis=1)).ravel(), format="csc")

    times = np.linspace(0.0, 1.0, nt + 1)
    dt = times[1] - times[0]
    lhs = (mass + dt * fo * stiff + dt * fo * bi * bnd_mass).tocsc()
    lu = splu(lhs)
    rhs_scale = dt * fo * bi

    theta_hist = np.zeros((nt + 1, len(points)), dtype=np.float64)
    theta = np.zeros(len(points), dtype=np.float64)

    max_rel_res = 0.0
    bnd_heat_in = 0.0

    for n in range(nt):
        g_next = float(g_func(float(times[n + 1])))
        rhs = mass @ theta + rhs_scale * g_next * bnd_vec
        theta = lu.solve(rhs)
        theta_hist[n + 1] = theta

        res_norm = float(np.linalg.norm(lhs @ theta - rhs))
        rhs_norm = float(np.linalg.norm(rhs))
        if rhs_norm > 0.0:
            max_rel_res = max(max_rel_res, res_norm / rhs_norm)

        # Discrete Robin flux integral: dt * Fo * Bi * int_bnd (g_next - theta^{n+1}) ds
        bnd_heat_in += dt * fo * bi * float(
            g_next * np.sum(bnd_vec) - bnd_vec @ theta
        )

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    stored_heat = float(vol_vec @ theta)
    energy_rel_diff = (
        abs(stored_heat - bnd_heat_in) / max(abs(stored_heat), 1e-12)
        if stored_heat > 0.0
        else abs(stored_heat - bnd_heat_in)
    )

    return {
        "times": times,
        "theta_hist": theta_hist,
        "mesh": sys_mats["mesh"],
        "max_rel_res": max_rel_res,
        "stored_heat": stored_heat,
        "bnd_heat_in": bnd_heat_in,
        "energy_rel_diff": energy_rel_diff,
        "runtime_s": elapsed,
        "peak_mem_mb": peak_mem_bytes / (1024.0 * 1024.0),
    }


def rel_l2_percent(a: np.ndarray, b: np.ndarray) -> float:
    """Compute relative L2 difference (%) between two arrays."""
    return float(np.linalg.norm(a - b) / np.linalg.norm(b) * 100.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 Phase 2: 3D FEM reference solver.")
    parser.add_argument(
        "--nt-list",
        type=int,
        nargs="+",
        default=[200, 400, 800, 1600, 3200],
        help="Time steps for temporal convergence on blade_simple.msh.",
    )
    parser.add_argument(
        "--spatial",
        action="store_true",
        help="Also run optional spatial check at lc=0.07, 0.05, 0.038 (in memory).",
    )
    args = parser.parse_args()

    points, tets = load_tet_mesh_from_msh(MSH_PATH)
    vols = compute_tet_volumes(points, tets)
    bnd_faces, _, _ = compute_boundary_faces_and_normals(points, tets)
    mesh = MeshTet(points.T, tets.T)

    bb_min = points.min(axis=0)
    bb_max = points.max(axis=0)
    print(f"Loaded mesh: {MSH_PATH}")
    print(
        f"  Nodes (DOFs): {len(points)} | Tetrahedra: {len(tets)} | "
        f"Boundary faces: {len(bnd_faces)} (skfem boundary facets: {len(mesh.boundary_facets())})"
    )
    print(f"  Min tet volume: {vols.min():.3e} | Total volume: {vols.sum():.6f} (scaled)")
    print(
        f"  Scaled span Z: [{bb_min[2]:.4f}, {bb_max[2]:.4f}] ({(bb_max[2]-bb_min[2])*CHORD_MM:.2f} mm), "
        f"z=0 X-chord: [{points[np.isclose(points[:,2],0,atol=1e-6),0].min():.4f}, "
        f"{points[np.isclose(points[:,2],0,atol=1e-6),0].max():.4f}] ({CHORD_MM:.1f} mm)"
    )

    # Temporal convergence on the existing validated mesh
    nt_list = sorted(args.nt_list)
    print("\n=== Temporal Convergence (on blade_simple.msh, solver: sparse LU splu) ===")
    runs: dict[int, dict] = {}
    for nt in nt_list:
        res = solve_fem3d(points, tets, nt=nt)
        runs[nt] = res
        th = res["theta_hist"]
        print(
            f"  nt={nt:4d} (dt={1.0/nt:.5f}) | time={res['runtime_s']:.2f}s | "
            f"peak_mem={res['peak_mem_mb']:.1f} MB | max_res={res['max_rel_res']:.2e} | "
            f"energy_diff={res['energy_rel_diff']:.2e} | "
            f"theta=[{th.min():.5f}, {th.max():.5f}]"
        )

    print("\n  Successive temporal relative L2 differences (%):")
    print("  Comparison     | t=0.1    | t=0.3    | t=0.6    | t=1.0")
    conv_rows = []
    for i in range(1, len(nt_list)):
        nt_p, nt_c = nt_list[i - 1], nt_list[i]
        th_p, th_c = runs[nt_p]["theta_hist"], runs[nt_c]["theta_hist"]
        diffs = []
        for t_val in EVAL_TIMES:
            ip = int(round(t_val * nt_p))
            ic = int(round(t_val * nt_c))
            diffs.append(rel_l2_percent(th_p[ip], th_c[ic]))
        conv_rows.append((f"{nt_p}->{nt_c}", diffs))
        print(
            f"  nt {nt_p:3d} -> {nt_c:4d} | {diffs[0]:6.4f}% | {diffs[1]:6.4f}% | "
            f"{diffs[2]:6.4f}% | {diffs[3]:6.4f}%"
        )

    # Save finest temporal solution on blade_simple.msh
    nt_finest = nt_list[-1]
    finest_res = runs[nt_finest]
    out_dir = Path("data/reference_3d")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / "fem3d_blade_simple.npz"

    eval_indices = [int(round(t_val * nt_finest)) for t_val in EVAL_TIMES]
    np.savez(
        out_npz,
        points=points,
        tets=tets,
        bnd_faces=bnd_faces,
        times=finest_res["times"],
        theta=finest_res["theta_hist"],
        eval_times=np.array(EVAL_TIMES, dtype=np.float64),
        theta_eval=finest_res["theta_hist"][eval_indices],
        fo=np.float64(FO),
        bi=np.float64(BI),
        chord_mm=np.float64(CHORD_MM),
        span_mm=np.float64(SPAN_MM),
    )
    print(f"\nSaved 3D FEM reference to {out_npz} (nt={nt_finest}, DOFs={len(points)})")

    # Convergence plot
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x_pos = np.arange(len(EVAL_TIMES))
    for label, diffs in conv_rows:
        ax.plot(x_pos, diffs, "o-", label=f"nt {label}")
    ax.axhline(0.5, color="crimson", ls="--", lw=1.2, label="0.5% target")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"t={t:.1f}" for t in EVAL_TIMES])
    ax.set_ylabel("Relative L2 Difference (%)")
    ax.set_title("Day 3 3D FEM Temporal Convergence (blade_simple.msh)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    plot_path = Path("eval/day3_fem3d_convergence.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved convergence plot to {plot_path}")

    if args.spatial:
        print("\n=== Optional Spatial Mesh Check (in-memory, nt=400) ===")
        for lc in [0.07, 0.05, 0.038]:
            pts_s, tets_s = build_simple_blade_mesh(lc=lc, msh_path=None)
            res_s = solve_fem3d(pts_s, tets_s, nt=400)
            print(
                f"  lc={lc:.3f} | DOFs={len(pts_s):5d} | tets={len(tets_s):6d} | "
                f"time={res_s['runtime_s']:.2f}s | mem={res_s['peak_mem_mb']:.1f} MB | "
                f"stored_heat={res_s['stored_heat']:.6f}"
            )


if __name__ == "__main__":
    main()
