"""Phase A Step 2: 3D P2 tetrahedral FEM solver (consistent mass, preconditioned CG)."""

import argparse
import inspect
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import LinearOperator, cg, spilu
from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, LinearForm, MeshTet
from skfem.helpers import dot, grad

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import compute_boundary_faces_and_normals
from reference.fem3d import BI, EVAL_TIMES, FO, g_gas_default, load_tet_mesh_from_msh, rel_l2_percent
from reference.fem3d_spatial_convergence import (
    SPATIAL_MSH_DIR,
    SPATIAL_REF_DIR,
    closest_point_on_triangle,
    make_common_3d_eval_points,
    msh_path_for,
)

P2_CACHE_DIR = SPATIAL_REF_DIR / "p2_cache"


def mesh_path_for_tag(tag: str) -> Path:
    if tag == "graded_vol014":
        return SPATIAL_MSH_DIR / "blade_graded_vol014.msh"
    return msh_path_for(float(tag))


def p2_cache_path(tag: str | float, nt: int = 3200) -> Path:
    name = tag if isinstance(tag, str) and tag == "graded_vol014" else f"lc{float(tag):.3f}"
    return P2_CACHE_DIR / f"fem3d_p2_{name}_nt{nt}.npz"


def interp_p2_fast(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    theta_eval: np.ndarray,
    query_pts: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, int, float]:
    """Fast AABB-filtered P2 tetrahedral interpolation with boundary fallback."""
    mesh = MeshTet(points.T, tets.T)
    basis = Basis(mesh, ElementTetP2())
    elem_dofs = basis.element_dofs  # (10, T)
    doflocs = basis.doflocs.T  # (N_dofs, 3)

    # Determine edge-midpoint ordering for ElementTetP2 on tet 0
    v_coords0 = points[tets[0]]
    edge_pairs = []
    for k in range(4, 10):
        mid = doflocs[elem_dofs[k, 0]]
        matched = None
        for i in range(4):
            for j in range(i + 1, 4):
                if np.linalg.norm(mid - 0.5 * (v_coords0[i] + v_coords0[j])) < 1e-10:
                    matched = (i, j)
                    break
            if matched is not None:
                break
        if matched is None:
            raise RuntimeError("Could not map P2 edge midpoint DOFs.")
        edge_pairs.append(matched)

    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]
    tet_coords = points[tets]
    tet_min = tet_coords.min(axis=1)
    tet_max = tet_coords.max(axis=1)
    inv_mats = np.linalg.inv(np.stack([p1 - p0, p2 - p0, p3 - p0], axis=-1))

    n_q = len(query_pts)
    out = np.zeros((len(theta_eval), n_q), dtype=np.float64)
    outside_indices: list[int] = []

    for qi in range(n_q):
        q = query_pts[qi]
        cand = np.where(np.all((q >= tet_min - 1e-6) & (q <= tet_max + 1e-6), axis=1))[0]
        if len(cand) > 0:
            w123 = np.einsum("tij,tj->ti", inv_mats[cand], q - p0[cand])
            w0 = 1.0 - w123.sum(axis=1)
            min_w = np.minimum(w0, np.min(w123, axis=1))
            best_local = int(np.argmax(min_w))
            if min_w[best_local] >= -tol:
                ti = int(cand[best_local])
                w = [
                    float(w0[best_local]),
                    float(w123[best_local, 0]),
                    float(w123[best_local, 1]),
                    float(w123[best_local, 2]),
                ]
                phi = np.array(
                    [wi * (2.0 * wi - 1.0) for wi in w]
                    + [4.0 * w[i] * w[j] for i, j in edge_pairs],
                    dtype=np.float64,
                )
                dofs_ti = elem_dofs[:, ti]
                out[:, qi] = theta_eval[:, dofs_ti] @ phi
                continue
        outside_indices.append(qi)

    n_outside = len(outside_indices)
    max_dist = 0.0
    if n_outside > 0:
        tri_centroids = points[bnd_faces].mean(axis=1)
        for qi in outside_indices:
            q = query_pts[qi]
            near_ids = np.argsort(np.linalg.norm(tri_centroids - q, axis=1))[:24]
            best_d = float("inf")
            best_w = (1.0, 0.0, 0.0)
            best_f = bnd_faces[near_ids[0]]
            for fid in near_ids:
                fa, fb, fc = bnd_faces[fid]
                d_f, wa, wb, wc = closest_point_on_triangle(
                    q, points[fa], points[fb], points[fc]
                )
                if d_f < best_d:
                    best_d = d_f
                    best_w = (wa, wb, wc)
                    best_f = (fa, fb, fc)
            max_dist = max(max_dist, best_d)
            fa, fb, fc = best_f
            wa, wb, wc = best_w
            out[:, qi] = wa * theta_eval[:, fa] + wb * theta_eval[:, fb] + wc * theta_eval[:, fc]

    return out, n_outside, max_dist


def solve_fem3d_p2(tag: str | float, nt: int = 3200, tol: float = 1e-10, ckpt_every: int = 320) -> Path:
    """Solve 3D heat equation with P2 tetrahedra, consistent mass, and ILU-CG."""
    tag_str = tag if isinstance(tag, str) else f"{tag:.3f}"
    out_npz = p2_cache_path(tag_str, nt)
    if out_npz.exists():
        print(f"[SKIP] Already cached: {out_npz}")
        return out_npz

    msh_file = mesh_path_for_tag(tag_str)
    points, tets = load_tet_mesh_from_msh(msh_file)
    bnd_faces, _, _ = compute_boundary_faces_and_normals(points, tets)

    mesh = MeshTet(points.T, tets.T)
    basis = Basis(mesh, ElementTetP2())
    fbasis = FacetBasis(mesh, ElementTetP2())

    n_dofs = basis.N
    # Pre-assembly estimate: P2 tet ~65 nnz/DOF; ILU(fill_factor=20) worst-case ~5-10x nnz
    est_mat_mb = (n_dofs * 65 * 12) / (1024.0 * 1024.0)
    est_ilu_mb = est_mat_mb * 8.0
    print(f"[P2] mesh={tag_str}, nt={nt} | Vertices={len(points)}, Tets={len(tets)}, P2 DOFs={n_dofs}")
    print(
        f"     Estimated memory before solving: matrix ~{est_mat_mb:.0f} MB, "
        f"ILU preconditioner ~{est_ilu_mb:.0f} MB (total ~{est_mat_mb + est_ilu_mb:.0f} MB, "
        f"tol={tol:.1e})"
    )

    t0 = time.perf_counter()
    tracemalloc.start()

    mass = BilinearForm(lambda u, v, w: u * v).assemble(basis)
    stiff = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))).assemble(basis)
    bnd_mass = BilinearForm(lambda u, v, w: u * v).assemble(fbasis)
    bnd_vec = LinearForm(lambda v, w: v).assemble(fbasis)
    vol_vec = LinearForm(lambda v, w: v).assemble(basis)

    times = np.linspace(0.0, 1.0, nt + 1)
    dt = times[1] - times[0]
    lhs = (mass + dt * FO * stiff + dt * FO * BI * bnd_mass).tocsc()

    inv_diag = 1.0 / lhs.diagonal()
    jacobi_precond = LinearOperator(lhs.shape, matvec=lambda x: inv_diag * x, dtype=np.float64)

    try:
        ilu = spilu(lhs, drop_tol=1e-5, fill_factor=20)
        precond = LinearOperator(lhs.shape, matvec=ilu.solve, dtype=np.float64)
        precond_name = "ILU(drop_tol=1e-5)"
    except (RuntimeError, MemoryError):
        precond = jacobi_precond
        precond_name = "Jacobi"

    cg_params = inspect.signature(cg).parameters
    tol_kwargs = {"rtol": tol, "atol": 0.0} if "rtol" in cg_params else {"tol": tol}

    ckpt_npz = out_npz.with_name(out_npz.stem + "_ckpt.npz")
    eval_indices = {int(round(t_val * nt)): i for i, t_val in enumerate(EVAL_TIMES)}

    if ckpt_npz.exists():
        ck = np.load(ckpt_npz)
        start_step = int(ck["step"])
        theta = np.array(ck["theta"], dtype=np.float64)
        theta_eval = np.array(ck["theta_eval"], dtype=np.float64)
        bnd_heat_in = float(ck["bnd_heat_in"])
        min_theta = float(ck["min_theta"])
        max_theta = float(ck["max_theta"])
        max_rel_res = float(ck["max_rel_res"])
        iter_counts = list(ck["iter_counts"].astype(int))
        print(f"     [RESUME] Resuming from checkpoint {ckpt_npz} at step {start_step}/{nt}")
    else:
        start_step = 0
        theta = np.zeros(n_dofs, dtype=np.float64)
        theta_eval = np.zeros((len(EVAL_TIMES), n_dofs), dtype=np.float64)
        bnd_heat_in = 0.0
        min_theta = 0.0
        max_theta = 0.0
        max_rel_res = 0.0
        iter_counts = []

    rhs_scale = dt * FO * BI
    total_bnd_area = float(np.sum(bnd_vec))

    for n in range(start_step, nt):
        g_next = float(g_gas_default(float(times[n + 1])))
        rhs = mass @ theta + rhs_scale * g_next * bnd_vec

        step_iters = [0]

        def _cb(_xk: np.ndarray) -> None:
            step_iters[0] += 1

        theta_next, info = cg(
            lhs, rhs, x0=theta, M=precond, maxiter=1000, callback=_cb, **tol_kwargs
        )
        if info != 0 and precond is not jacobi_precond:
            print(f"     [INFO] {precond_name} stalled at step {n + 1} (info={info}); switching to SPD Jacobi CG.")
            precond = jacobi_precond
            precond_name = "Jacobi"
            step_iters[0] = 0
            theta_next, info = cg(
                lhs, rhs, x0=theta, M=precond, maxiter=1000, callback=_cb, **tol_kwargs
            )
        if info != 0:
            raise RuntimeError(f"CG did not converge at step {n + 1} (info={info}).")
        theta = theta_next
        iter_counts.append(step_iters[0])

        res_norm = float(np.linalg.norm(lhs @ theta - rhs))
        rhs_norm = float(np.linalg.norm(rhs))
        if rhs_norm > 0.0:
            max_rel_res = max(max_rel_res, res_norm / rhs_norm)

        min_theta = min(min_theta, float(theta.min()))
        max_theta = max(max_theta, float(theta.max()))
        bnd_heat_in += dt * FO * BI * (g_next * total_bnd_area - float(bnd_vec @ theta))

        if (n + 1) in eval_indices:
            theta_eval[eval_indices[n + 1]] = theta

        if (n + 1) % ckpt_every == 0 or (n + 1) == nt:
            ckpt_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                ckpt_npz,
                step=np.int64(n + 1),
                theta=theta,
                theta_eval=theta_eval,
                bnd_heat_in=np.float64(bnd_heat_in),
                min_theta=np.float64(min_theta),
                max_theta=np.float64(max_theta),
                max_rel_res=np.float64(max_rel_res),
                iter_counts=np.array(iter_counts, dtype=np.int64),
            )
            print(
                f"     Step {n + 1:4d}/{nt} (t={(n+1)*dt:.2f}) | "
                f"elapsed={time.perf_counter()-t0:.1f}s | CG={step_iters[0]} | "
                f"theta=[{theta.min():+.3e}, {theta.max():.4f}]"
            )

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    stored_heat = float(vol_vec @ theta)
    energy_rel_diff = abs(stored_heat - bnd_heat_in) / max(abs(stored_heat), 1e-12)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        points=points,
        tets=tets,
        bnd_faces=bnd_faces,
        eval_times=np.array(EVAL_TIMES, dtype=np.float64),
        theta_eval=theta_eval,
        lc=np.float64(-1.0 if tag_str == "graded_vol014" else float(tag_str)),
        mesh_tag=tag_str,
        nt=np.int64(nt),
        n_dofs=np.int64(n_dofs),
        runtime_s=np.float64(elapsed),
        peak_mem_mb=np.float64(peak_mem_bytes / (1024.0 * 1024.0)),
        energy_rel_diff=np.float64(energy_rel_diff),
        min_theta=np.float64(min_theta),
        max_theta=np.float64(max_theta),
        mean_cg_iters=np.float64(np.mean(iter_counts)),
        max_cg_iters=np.int64(np.max(iter_counts)),
        max_rel_res=np.float64(max_rel_res),
    )
    print(
        f"[DONE] Saved {out_npz} | precond={precond_name} | "
        f"CG iters mean={np.mean(iter_counts):.1f}, max={np.max(iter_counts)} | "
        f"max_res={max_rel_res:.2e} | time={elapsed:.2f}s | "
        f"peak_mem={peak_mem_bytes / (1024.0 * 1024.0):.1f} MB"
    )
    print(
        f"       theta=[{min_theta:+.6e}, {max_theta:.6f}] (no clipping) | "
        f"energy_rel_diff={energy_rel_diff:.2e}"
    )
    return out_npz


def compare_p2(tag_a: str = "0.035", tag_b: str = "0.025", nt: int = 3200) -> None:
    """Evaluate cached P2 tag_a vs tag_b on the 2,000 common points."""
    pa, pb = p2_cache_path(tag_a, nt), p2_cache_path(tag_b, nt)
    for p in (pa, pb):
        if not p.exists():
            print(f"Missing cache: {p}. Run both meshes first.")
            return

    da = dict(np.load(pa))
    db = dict(np.load(pb))
    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)

    vals = {}
    for tag, d in [(tag_a, da), (tag_b, db)]:
        out, n_out, max_dist = interp_p2_fast(
            d["points"], d["tets"], d["bnd_faces"], d["theta_eval"], eval_pts
        )
        vals[tag] = out
        print(
            f"  P2 {tag:<13} | DOFs={int(d['n_dofs']):6d} | outside={n_out} (max_dist={max_dist:.2e}) | "
            f"time={float(d['runtime_s']):6.2f}s | mem={float(d['peak_mem_mb']):6.1f} MB | "
            f"CG mean/max={float(d['mean_cg_iters']):.1f}/{int(d['max_cg_iters'])} | "
            f"theta=[{float(d['min_theta']):+.2e}, {float(d['max_theta']):.5f}] | "
            f"energy_diff={float(d['energy_rel_diff']):.2e}"
        )

    bnd_centroids = db["points"][db["bnd_faces"]].mean(axis=1)
    eval_depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    depth_bands = [
        ("Overall           ", np.ones(len(eval_pts), dtype=bool)),
        ("d <= 0.020        ", eval_depths <= 0.020),
        ("0.020 < d <= 0.045", (eval_depths > 0.020) & (eval_depths <= 0.045)),
        ("d > 0.045         ", eval_depths > 0.045),
    ]

    print(f"\n=== P2 Comparison: {tag_a} -> {tag_b} (2,000 common points) ===")
    all_pass = True
    for k, t_val in enumerate(EVAL_TIMES):
        print(f"\n  t = {t_val:.1f}:")
        print("    Depth Band         | n    | Rel L2 (%) | RMS Diff | Max Abs")
        for name, mask in depth_bands:
            rl2 = rel_l2_percent(vals[tag_a][k, mask], vals[tag_b][k, mask])
            diff = vals[tag_a][k, mask] - vals[tag_b][k, mask]
            rms = float(np.sqrt(np.mean(diff**2)))
            m_err = float(np.max(np.abs(diff)))
            if name.startswith("Overall") and rl2 >= 0.5:
                all_pass = False
            print(f"    {name} | {int(np.sum(mask)):4d} | {rl2:9.4f}% | {rms:.6f} | {m_err:.6f}")

    print(f"\nTarget (< 0.5% overall at all 4 times): {'PASS' if all_pass else 'FAIL'}")
    print(
        "Note: Both meshes use straight-sided (affine) tetrahedral geometry; "
        "P2 improves interior/field approximation to O(h^3) while curved-surface "
        "geometry remains piecewise-linear O(h^2)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase A Step 2: P2 3D FEM solver.")
    parser.add_argument(
        "--lc",
        type=str,
        choices=["0.035", "0.025", "graded_vol014"],
        help="Run one mesh (0.035, 0.025, or graded_vol014).",
    )
    parser.add_argument("--nt", type=int, default=3200)
    parser.add_argument("--compare", action="store_true", help="Compare cached P2 0.035 vs 0.025.")
    parser.add_argument(
        "--compare-graded",
        action="store_true",
        help="Compare cached P2 0.025 vs graded_vol014.",
    )
    args = parser.parse_args()

    if args.lc is not None:
        solve_fem3d_p2(args.lc, nt=args.nt)
    elif args.compare_graded:
        compare_p2("0.025", "graded_vol014", nt=args.nt)
    elif args.compare:
        compare_p2("0.035", "0.025", nt=args.nt)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
