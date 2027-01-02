"""Volume-graded 3D mesh refinement (SizeMin=0.014, DistMin=0.045, SizeMax=0.018) vs graded_s014."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import compute_boundary_faces_and_normals
from reference.fem3d import EVAL_TIMES, rel_l2_percent, solve_fem3d
from reference.fem3d_graded_refinement import GRADED_NPZ, build_graded_blade_mesh
from reference.fem3d_spatial_convergence import (
    SPATIAL_MSH_DIR,
    SPATIAL_REF_DIR,
    interp_3d_with_boundary_fallback,
    make_common_3d_eval_points,
)

VOL_GRADED_MSH = SPATIAL_MSH_DIR / "blade_graded_vol014.msh"
VOL_GRADED_NPZ = SPATIAL_REF_DIR / "fem3d_graded_vol014_nt3200.npz"


def main() -> None:
    nt = 3200
    if VOL_GRADED_NPZ.exists():
        print(f"[SKIP] Already cached: {VOL_GRADED_NPZ}")
        d_vol = dict(np.load(VOL_GRADED_NPZ))
    else:
        print(f"[MESH] Building volume-graded mesh -> {VOL_GRADED_MSH}")
        pts, tets = build_graded_blade_mesh(
            size_min=0.014,
            size_max=0.018,
            dist_min=0.045,
            dist_max=0.080,
            msh_path=VOL_GRADED_MSH,
        )
        bnd_faces, _, _ = compute_boundary_faces_and_normals(pts, tets)
        print(
            f"[SOLVE] graded_vol014, nt={nt} | nodes={len(pts)}, tets={len(tets)}, "
            f"bnd_faces={len(bnd_faces)} ..."
        )
        res = solve_fem3d(pts, tets, nt=nt, lump_mass=True)
        eval_indices = [int(round(t_val * nt)) for t_val in EVAL_TIMES]

        VOL_GRADED_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            VOL_GRADED_NPZ,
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
            f"[DONE] Saved {VOL_GRADED_NPZ} | time={res['runtime_s']:.2f}s | "
            f"peak_mem={res['peak_mem_mb']:.1f} MB | "
            f"theta=[{res['theta_hist'].min():+.6e}, {res['theta_hist'].max():.6f}]"
        )
        d_vol = dict(np.load(VOL_GRADED_NPZ))

    d_s014 = dict(np.load(GRADED_NPZ))
    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)

    v_s014, out_s014, dist_s014 = interp_3d_with_boundary_fallback(
        d_s014["points"], d_s014["tets"], d_s014["bnd_faces"], d_s014["theta_eval"], eval_pts
    )
    v_vol, out_vol, dist_vol = interp_3d_with_boundary_fallback(
        d_vol["points"], d_vol["tets"], d_vol["bnd_faces"], d_vol["theta_eval"], eval_pts
    )

    print(f"\n=== Comparison: graded_s014 -> graded_vol014 (nt={nt}, {len(eval_pts)} common points) ===")
    print(f"  graded_s014   : nodes={len(d_s014['points']):6d}, tets={len(d_s014['tets']):6d}, outside={out_s014}, max_dist={dist_s014:.3e}")
    print(f"  graded_vol014 : nodes={len(d_vol['points']):6d}, tets={len(d_vol['tets']):6d}, outside={out_vol}, max_dist={dist_vol:.3e}")

    print("\n  Global Relative L2 & Errors:")
    print("  t   | Rel L2 (%) | RMS Diff | Max Abs Diff")
    all_pass = True
    for k, t_val in enumerate(EVAL_TIMES):
        rl2 = rel_l2_percent(v_s014[k], v_vol[k])
        diff = v_s014[k] - v_vol[k]
        rms = float(np.sqrt(np.mean(diff**2)))
        m_err = float(np.max(np.abs(diff)))
        if rl2 >= 0.5:
            all_pass = False
        print(f"  {t_val:3.1f} | {rl2:9.4f}% | {rms:.6f} | {m_err:.6f}")

    # Regional and depth breakdowns at t=0.1 and t=0.3
    bnd_centroids = d_vol["points"][d_vol["bnd_faces"]].mean(axis=1)
    eval_depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    x = eval_pts[:, 0]

    for k, t_val in [(0, 0.1), (1, 0.3)]:
        diff = v_s014[k] - v_vol[k]
        print(f"\n  Breakdown at t={t_val:.1f}:")
        for name, mask in (
            ("LE  (x<=0.15)", x <= 0.15),
            ("Mid (0.15..0.85)", (x > 0.15) & (x < 0.85)),
            ("TE  (x>=0.85)", x >= 0.85),
            ("d <= 0.020", eval_depths <= 0.020),
            ("0.020 < d <= 0.045", (eval_depths > 0.020) & (eval_depths <= 0.045)),
            ("d > 0.045", eval_depths > 0.045),
        ):
            if np.any(mask):
                rl2 = rel_l2_percent(v_s014[k, mask], v_vol[k, mask])
                rms = float(np.sqrt(np.mean(diff[mask] ** 2)))
                print(f"    {name:<18} | n={int(np.sum(mask)):4d} | Rel L2={rl2:6.3f}% | RMS={rms:.5f}")

    print(f"\nTarget (< 0.5% at all 4 times): {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
