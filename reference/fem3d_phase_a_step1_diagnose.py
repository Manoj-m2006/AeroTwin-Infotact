"""Phase A Step 1: Read-only comparison of graded_s014 vs graded_vol014 by depth."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import compute_tet_volumes
from reference.fem3d import EVAL_TIMES, rel_l2_percent
from reference.fem3d_diagnose_quality import tet_edge_lengths_and_aspect
from reference.fem3d_graded_refinement import GRADED_NPZ
from reference.fem3d_spatial_convergence import (
    interp_3d_with_boundary_fallback,
    make_common_3d_eval_points,
)
from reference.fem3d_volume_graded_refinement import VOL_GRADED_NPZ


def report_mesh_stats(label: str, d: dict) -> cKDTree:
    """Print geometry bounds, volume, and element size by depth; return boundary KDTree."""
    pts, tets, bnd = d["points"], d["tets"], d["bnd_faces"]
    vols = compute_tet_volumes(pts, tets)
    bb_min, bb_max = pts.min(axis=0), pts.max(axis=0)

    bnd_centroids = pts[bnd].mean(axis=1)
    tree = cKDTree(bnd_centroids)
    tet_depths, _ = tree.query(pts[tets].mean(axis=1))
    _, e_max, ar = tet_edge_lengths_and_aspect(pts, tets)

    print(f"\n=== {label} ===")
    print(
        f"  Nodes={len(pts)}, Tets={len(tets)}, BndFaces={len(bnd)} | "
        f"TotalVol={vols.sum():.6f} | MinVol={vols.min():.3e}"
    )
    print(
        f"  BBox: X=[{bb_min[0]:.4f},{bb_max[0]:.4f}], "
        f"Y=[{bb_min[1]:.4f},{bb_max[1]:.4f}], Z=[{bb_min[2]:.4f},{bb_max[2]:.4f}]"
    )
    for name, mask in (
        ("d <= 0.020        ", tet_depths <= 0.020),
        ("0.020 < d <= 0.045", (tet_depths > 0.020) & (tet_depths <= 0.045)),
        ("d > 0.045         ", tet_depths > 0.045),
    ):
        if np.any(mask):
            print(
                f"  {name} | tets={int(np.sum(mask)):6d} | "
                f"edge med={np.median(e_max[mask]):.4f}, p90={np.percentile(e_max[mask], 90):.4f} | "
                f"AR med={np.median(ar[mask]):.2f}"
            )
    return tree


def main() -> None:
    d_s014 = dict(np.load(GRADED_NPZ))
    d_vol = dict(np.load(VOL_GRADED_NPZ))

    report_mesh_stats("Mesh 1: graded_s014", d_s014)
    tree_vol = report_mesh_stats("Mesh 2: graded_vol014", d_vol)

    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)
    v_s014, out_s014, dist_s014 = interp_3d_with_boundary_fallback(
        d_s014["points"], d_s014["tets"], d_s014["bnd_faces"], d_s014["theta_eval"], eval_pts
    )
    v_vol, out_vol, dist_vol = interp_3d_with_boundary_fallback(
        d_vol["points"], d_vol["tets"], d_vol["bnd_faces"], d_vol["theta_eval"], eval_pts
    )

    print("\n=== Interpolation Check (2,000 Common Points) ===")
    print(f"  graded_s014   : outside={out_s014}, max_dist={dist_s014:.3e}")
    print(f"  graded_vol014 : outside={out_vol}, max_dist={dist_vol:.3e}")

    eval_depths, _ = tree_vol.query(eval_pts)
    depth_bands = [
        ("d <= 0.020        ", eval_depths <= 0.020),
        ("0.020 < d <= 0.045", (eval_depths > 0.020) & (eval_depths <= 0.045)),
        ("d > 0.045         ", eval_depths > 0.045),
    ]

    print("\n=== Absolute & Relative Differences by Depth (graded_s014 -> graded_vol014) ===")
    for k, t_val in enumerate(EVAL_TIMES):
        print(f"\n  t = {t_val:.1f}:")
        print("    Depth Band         | n    | ||theta||_rms | Rel L2 (%) | RMS Diff | Max Abs")
        for name, mask in depth_bands:
            if np.any(mask):
                ref_rms = float(np.sqrt(np.mean(v_vol[k, mask] ** 2)))
                rl2 = rel_l2_percent(v_s014[k, mask], v_vol[k, mask])
                diff = v_s014[k, mask] - v_vol[k, mask]
                rms = float(np.sqrt(np.mean(diff**2)))
                m_err = float(np.max(np.abs(diff)))
                print(
                    f"    {name} | {int(np.sum(mask)):4d} | {ref_rms:13.5f} | "
                    f"{rl2:9.4f}% | {rms:.6f} | {m_err:.6f}"
                )


if __name__ == "__main__":
    main()
