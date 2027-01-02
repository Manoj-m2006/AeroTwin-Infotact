"""Surface-graded 3D mesh refinement (SizeMin=0.014, SizeMax=0.028) vs lc=0.025 at nt=3200."""

from pathlib import Path
import sys

import gmsh
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.airfoil import naca2412_surfaces
from geometry_3d.blade_simple import (
    SPAN_SCALED,
    compute_boundary_faces_and_normals,
    compute_tet_volumes,
    twist_xy,
)
from reference.fem3d import EVAL_TIMES, rel_l2_percent, solve_fem3d
from reference.fem3d_spatial_convergence import (
    SPATIAL_MSH_DIR,
    SPATIAL_REF_DIR,
    cache_path_for,
    interp_3d_with_boundary_fallback,
    make_common_3d_eval_points,
)

GRADED_MSH = SPATIAL_MSH_DIR / "blade_graded_s014.msh"
GRADED_NPZ = SPATIAL_REF_DIR / "fem3d_graded_s014_nt3200.npz"


def build_graded_blade_mesh(
    size_min: float = 0.014,
    size_max: float = 0.028,
    dist_min: float = 0.015,
    dist_max: float = 0.060,
    n_sections: int = 11,
    n_curve_pts: int = 70,
    msh_path: Path = GRADED_MSH,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact NACA 2412 3D blade with Gmsh Distance+Threshold surface grading."""
    upper, lower = naca2412_surfaces(n_pts=n_curve_pts)
    z_levels = np.linspace(0.0, SPAN_SCALED, n_sections)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        gmsh.model.add("blade_simple_graded")

        wire_tags = []
        for z in z_levels:
            zf = float(z)
            xu, yu = twist_xy(upper[:, 0], upper[:, 1], zf)
            xl, yl = twist_xy(lower[:, 0], lower[:, 1], zf)

            p_le = gmsh.model.occ.addPoint(float(xu[0]), float(yu[0]), zf, size_min)
            p_te = gmsh.model.occ.addPoint(float(xu[-1]), float(yu[-1]), zf, size_min)

            up_pts = [p_le] + [
                gmsh.model.occ.addPoint(float(x), float(y), zf, size_min)
                for x, y in zip(xu[1:-1], yu[1:-1])
            ] + [p_te]
            lo_pts = [p_te] + [
                gmsh.model.occ.addPoint(float(x), float(y), zf, size_min)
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

        # Distance + Threshold background field from all outer boundary surfaces
        bnd_surfs = [tag for dim, tag in gmsh.model.getBoundary([(3, vol_tags[0])], oriented=False) if dim == 2]
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", bnd_surfs)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)

        f_thr = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thr, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMin", size_min)
        gmsh.model.mesh.field.setNumber(f_thr, "SizeMax", size_max)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMin", dist_min)
        gmsh.model.mesh.field.setNumber(f_thr, "DistMax", dist_max)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_thr)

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


def main() -> None:
    nt = 3200
    if GRADED_NPZ.exists():
        print(f"[SKIP] Already cached: {GRADED_NPZ}")
        d_grad = dict(np.load(GRADED_NPZ))
    else:
        print(f"[MESH] Building surface-graded mesh -> {GRADED_MSH}")
        pts, tets = build_graded_blade_mesh()
        bnd_faces, _, _ = compute_boundary_faces_and_normals(pts, tets)
        print(
            f"[SOLVE] graded_s014, nt={nt} | nodes={len(pts)}, tets={len(tets)}, "
            f"bnd_faces={len(bnd_faces)} ..."
        )
        res = solve_fem3d(pts, tets, nt=nt, lump_mass=True)
        eval_indices = [int(round(t_val * nt)) for t_val in EVAL_TIMES]

        GRADED_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            GRADED_NPZ,
            points=pts,
            tets=tets,
            bnd_faces=bnd_faces,
            eval_times=np.array(EVAL_TIMES, dtype=np.float64),
            theta_eval=res["theta_hist"][eval_indices],
            nt=np.int64(nt),
            runtime_s=np.float64(res["runtime_s"]),
            peak_mem_mb=np.float64(res["peak_mem_mb"]),
            max_rel_res=np.float64(res["max_rel_res"]),
            energy_rel_diff=np.float64(res["energy_rel_diff"]),
        )
        print(
            f"[DONE] Saved {GRADED_NPZ} | time={res['runtime_s']:.2f}s | "
            f"peak_mem={res['peak_mem_mb']:.1f} MB | "
            f"theta=[{res['theta_hist'].min():+.6e}, {res['theta_hist'].max():.6f}]"
        )
        d_grad = dict(np.load(GRADED_NPZ))

    d_025 = dict(np.load(cache_path_for(0.025, nt)))
    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)

    v_025, out_025, dist_025 = interp_3d_with_boundary_fallback(
        d_025["points"], d_025["tets"], d_025["bnd_faces"], d_025["theta_eval"], eval_pts
    )
    v_grad, out_grad, dist_grad = interp_3d_with_boundary_fallback(
        d_grad["points"], d_grad["tets"], d_grad["bnd_faces"], d_grad["theta_eval"], eval_pts
    )

    print(f"\n=== Comparison: lc=0.025 -> graded_s014 (nt={nt}, {len(eval_pts)} common points) ===")
    print(f"  lc=0.025    : nodes={len(d_025['points']):6d}, tets={len(d_025['tets']):6d}, outside={out_025}, max_dist={dist_025:.3e}")
    print(f"  graded_s014 : nodes={len(d_grad['points']):6d}, tets={len(d_grad['tets']):6d}, outside={out_grad}, max_dist={dist_grad:.3e}")

    print("\n  t   | Rel L2 (%) | RMS Diff | Max Abs Diff")
    all_pass = True
    for k, t_val in enumerate(EVAL_TIMES):
        rl2 = rel_l2_percent(v_025[k], v_grad[k])
        diff = v_025[k] - v_grad[k]
        rms = float(np.sqrt(np.mean(diff**2)))
        m_err = float(np.max(np.abs(diff)))
        if rl2 >= 0.5:
            all_pass = False
        print(f"  {t_val:3.1f} | {rl2:9.4f}% | {rms:.6f} | {m_err:.6f}")

    print(f"\nTarget (< 0.5% at all 4 times): {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
