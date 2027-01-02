"""Targeted leading-edge P2 refinement (LE SizeMin=0.005 + graded_vol014) vs graded_vol014."""

import argparse
import inspect
from pathlib import Path
import sys
import time
import tracemalloc

import gmsh
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import LinearOperator, cg, spilu
from skfem import Basis, BilinearForm, ElementTetP2, FacetBasis, LinearForm, MeshTet
from skfem.helpers import dot, grad

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.airfoil import naca2412_surfaces
from geometry_3d.blade_simple import (
    SPAN_SCALED,
    compute_boundary_faces_and_normals,
    compute_tet_volumes,
    twist_xy,
    untwist_xy,
)
from reference.fem3d import BI, EVAL_TIMES, FO, g_gas_default, load_tet_mesh_from_msh, rel_l2_percent
from reference.fem3d_p2 import P2_CACHE_DIR, interp_p2_fast, p2_cache_path
from reference.fem3d_spatial_convergence import SPATIAL_MSH_DIR, make_common_3d_eval_points

LE_MSH = SPATIAL_MSH_DIR / "blade_graded_le005.msh"
LE_NPZ = P2_CACHE_DIR / "fem3d_p2_graded_le005_nt3200.npz"


def build_le_refined_blade_mesh(
    le_size_min: float = 0.005,
    vol_size_min: float = 0.014,
    vol_size_max: float = 0.018,
    n_sections: int = 11,
    n_curve_pts: int = 70,
    msh_path: Path = LE_MSH,
) -> tuple[np.ndarray, np.ndarray]:
    """Build NACA 2412 3D blade with graded_vol014 + targeted LE (SizeMin=0.005) field."""
    upper, lower = naca2412_surfaces(n_pts=n_curve_pts)
    z_levels = np.linspace(0.0, SPAN_SCALED, n_sections)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("blade_graded_le005")

        wire_tags = []
        for z in z_levels:
            zf = float(z)
            xu, yu = twist_xy(upper[:, 0], upper[:, 1], zf)
            xl, yl = twist_xy(lower[:, 0], lower[:, 1], zf)

            p_le = gmsh.model.occ.addPoint(float(xu[0]), float(yu[0]), zf, vol_size_min)
            p_te = gmsh.model.occ.addPoint(float(xu[-1]), float(yu[-1]), zf, vol_size_min)

            up_pts = [p_le] + [
                gmsh.model.occ.addPoint(float(x), float(y), zf, vol_size_min)
                for x, y in zip(xu[1:-1], yu[1:-1])
            ] + [p_te]
            lo_pts = [p_te] + [
                gmsh.model.occ.addPoint(float(x), float(y), zf, vol_size_min)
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

        # Field 1+2: graded_vol014 surface+volume field
        bnd_surfs = [
            tag for dim, tag in gmsh.model.getBoundary([(3, vol_tags[0])], oriented=False) if dim == 2
        ]
        f_surf_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_surf_dist, "SurfacesList", bnd_surfs)
        gmsh.model.mesh.field.setNumber(f_surf_dist, "Sampling", 100)

        f_vol_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_vol_thr, "InField", f_surf_dist)
        gmsh.model.mesh.field.setNumber(f_vol_thr, "SizeMin", vol_size_min)
        gmsh.model.mesh.field.setNumber(f_vol_thr, "SizeMax", vol_size_max)
        gmsh.model.mesh.field.setNumber(f_vol_thr, "DistMin", 0.045)
        gmsh.model.mesh.field.setNumber(f_vol_thr, "DistMax", 0.080)

        # Identify spanwise leading-edge curve(s): z-span > 1.5 and untwisted x < 0.05
        le_curves = []
        for _, ctag in gmsh.model.getEntities(1):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(1, ctag)
            if (zmax - zmin) > 1.5:
                xm, ym, zm = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
                xu_m, _ = untwist_xy(np.array([xm]), np.array([ym]), np.array([zm]))
                if xu_m[0] < 0.05:
                    le_curves.append(ctag)
        if not le_curves:
            raise RuntimeError("Could not locate spanwise leading-edge curve.")

        # Field 3+4: targeted leading-edge refinement
        f_le_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_le_dist, "CurvesList", le_curves)
        gmsh.model.mesh.field.setNumber(f_le_dist, "Sampling", 200)

        f_le_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_le_thr, "InField", f_le_dist)
        gmsh.model.mesh.field.setNumber(f_le_thr, "SizeMin", le_size_min)
        gmsh.model.mesh.field.setNumber(f_le_thr, "SizeMax", vol_size_max)
        gmsh.model.mesh.field.setNumber(f_le_thr, "DistMin", 0.025)
        gmsh.model.mesh.field.setNumber(f_le_thr, "DistMax", 0.080)

        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_vol_thr, f_le_thr])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

        gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
        gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)
        gmsh.model.mesh.generate(3)

        msh_path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(msh_path))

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
        tets = np.vstack(tet_list)

        used_nodes, inverse = np.unique(tets, return_inverse=True)
        coords = coords[used_nodes]
        tets = inverse.reshape(-1, 4)

        vols_arr = compute_tet_volumes(coords, tets)
        neg = vols_arr < 0.0
        if np.any(neg):
            tets[neg, 2], tets[neg, 3] = tets[neg, 3].copy(), tets[neg, 2].copy()
            vols_arr = compute_tet_volumes(coords, tets)
        if np.any(vols_arr <= 0.0):
            raise RuntimeError("Mesh contains non-positive volume tetrahedra.")
    finally:
        gmsh.finalize()

    return coords, tets


def solve_le_p2(nt: int = 3200, tol: float = 1e-10, ckpt_every: int = 320) -> None:
    if LE_NPZ.exists():
        print(f"[SKIP] Already cached: {LE_NPZ}")
        return

    if LE_MSH.exists():
        print(f"[LOAD] Loading existing LE-refined mesh {LE_MSH}")
        points, tets = load_tet_mesh_from_msh(LE_MSH)
    else:
        print(f"[MESH] Building LE-refined mesh -> {LE_MSH}")
        points, tets = build_le_refined_blade_mesh()

    bnd_faces, _, _ = compute_boundary_faces_and_normals(points, tets)
    mesh = MeshTet(points.T, tets.T)
    basis = Basis(mesh, ElementTetP2())
    fbasis = FacetBasis(mesh, ElementTetP2())

    n_dofs = basis.N
    est_mat_mb = (n_dofs * 65 * 12) / (1024.0 * 1024.0)
    est_ilu_mb = est_mat_mb * 8.0
    print(f"[P2] mesh=graded_le005, nt={nt} | Vertices={len(points)}, Tets={len(tets)}, P2 DOFs={n_dofs}")
    print(
        f"     Estimated memory before solving: matrix ~{est_mat_mb:.0f} MB, "
        f"ILU preconditioner ~{est_ilu_mb:.0f} MB (total ~{est_mat_mb + est_ilu_mb:.0f} MB, tol={tol:.1e})"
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

    ckpt_npz = LE_NPZ.with_name(LE_NPZ.stem + "_ckpt.npz")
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

    LE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        LE_NPZ,
        points=points,
        tets=tets,
        bnd_faces=bnd_faces,
        eval_times=np.array(EVAL_TIMES, dtype=np.float64),
        theta_eval=theta_eval,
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
        f"[DONE] Saved {LE_NPZ} | precond={precond_name} | "
        f"CG mean={np.mean(iter_counts):.1f}, max={np.max(iter_counts)} | "
        f"time={elapsed:.2f}s | peak_mem={peak_mem_bytes/(1024.0*1024.0):.1f} MB | "
        f"energy_diff={energy_rel_diff:.2e}"
    )


def compare_vol_vs_le(nt: int = 3200) -> None:
    p_vol = p2_cache_path("graded_vol014", nt)
    if not p_vol.exists() or not LE_NPZ.exists():
        print("Missing P2 cache. Run --solve first.")
        return

    d_vol = dict(np.load(p_vol))
    d_le = dict(np.load(LE_NPZ))
    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)

    v_vol, out_vol, dist_vol = interp_p2_fast(
        d_vol["points"], d_vol["tets"], d_vol["bnd_faces"], d_vol["theta_eval"], eval_pts
    )
    v_le, out_le, dist_le = interp_p2_fast(
        d_le["points"], d_le["tets"], d_le["bnd_faces"], d_le["theta_eval"], eval_pts
    )

    print(
        f"  P2 graded_vol014 | DOFs={int(d_vol['n_dofs']):6d} | outside={out_vol} (max_dist={dist_vol:.2e}) | "
        f"energy_diff={float(d_vol['energy_rel_diff']):.2e}"
    )
    print(
        f"  P2 graded_le005  | DOFs={int(d_le['n_dofs']):6d} | outside={out_le} (max_dist={dist_le:.2e}) | "
        f"time={float(d_le['runtime_s']):6.1f}s | mem={float(d_le['peak_mem_mb']):6.1f} MB | "
        f"energy_diff={float(d_le['energy_rel_diff']):.2e}"
    )

    print("\n=== Global Comparison: P2 graded_vol014 -> P2 graded_le005 (2,000 common points) ===")
    print("  t   | Rel L2 (%) | RMS Diff | Max Abs")
    all_pass = True
    for k, t_val in enumerate(EVAL_TIMES):
        rl2 = rel_l2_percent(v_vol[k], v_le[k])
        diff = v_vol[k] - v_le[k]
        rms = float(np.sqrt(np.mean(diff**2)))
        m_err = float(np.max(np.abs(diff)))
        if rl2 >= 0.5:
            all_pass = False
        print(f"  {t_val:3.1f} | {rl2:9.4f}% | {rms:.6f} | {m_err:.6f}")

    bnd_centroids = d_le["points"][d_le["bnd_faces"]].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    print("\n=== Regional & Depth Breakdown at t=0.1 ===")
    diff_01 = v_vol[0] - v_le[0]
    for name, mask in (
        ("LE  (x<=0.15)        ", x <= 0.15),
        ("Mid (0.15..0.85)     ", (x > 0.15) & (x < 0.85)),
        ("TE  (x>=0.85)        ", x >= 0.85),
        ("Caps (z<=0.05|>=1.95)", (z <= 0.05) | (z >= 1.95)),
        ("Mid-span             ", (z > 0.05) & (z < 1.95)),
        ("d <= 0.020           ", depths <= 0.020),
        ("0.020 < d <= 0.045   ", (depths > 0.020) & (depths <= 0.045)),
        ("d > 0.045            ", depths > 0.045),
    ):
        rl2 = rel_l2_percent(v_vol[0, mask], v_le[0, mask])
        rms = float(np.sqrt(np.mean(diff_01[mask] ** 2)))
        print(f"  {name} | n={int(np.sum(mask)):4d} | Rel L2={rl2:6.4f}% | RMS={rms:.6f}")

    print(f"\nTarget (< 0.5% global at all 4 times): {'PASS' if all_pass else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted LE P2 refinement.")
    parser.add_argument("--solve", action="store_true", help="Build mesh & solve P2.")
    parser.add_argument("--compare", action="store_true", help="Compare graded_vol014 vs graded_le005.")
    args = parser.parse_args()

    if args.solve:
        solve_le_p2()
    if args.compare:
        compare_vol_vs_le()
    if not args.solve and not args.compare:
        parser.print_help()


if __name__ == "__main__":
    main()
