"""Read-only diagnostic: graded_s014 element sizing & spatial diff breakdown (t=0.1, t=0.3)."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reference.fem3d import rel_l2_percent
from reference.fem3d_diagnose_quality import tet_edge_lengths_and_aspect
from reference.fem3d_graded_refinement import GRADED_NPZ
from reference.fem3d_spatial_convergence import (
    cache_path_for,
    interp_3d_with_boundary_fallback,
    make_common_3d_eval_points,
)


def main() -> None:
    d_025 = dict(np.load(cache_path_for(0.025, 3200)))
    d_grad = dict(np.load(GRADED_NPZ))

    pts_g, tets_g, bnd_g = d_grad["points"], d_grad["tets"], d_grad["bnd_faces"]
    bnd_centroids = pts_g[bnd_g].mean(axis=1)
    tree = cKDTree(bnd_centroids)

    tet_centroids = pts_g[tets_g].mean(axis=1)
    tet_depths, _ = tree.query(tet_centroids)
    _, e_max, ar = tet_edge_lengths_and_aspect(pts_g, tets_g)

    print("=== 1. Element Size Variation in graded_s014 by Depth from Surface ===")
    for label, mask in (
        ("d <= 0.015       ", tet_depths <= 0.015),
        ("0.015 < d <= 0.04", (tet_depths > 0.015) & (tet_depths <= 0.040)),
        ("0.040 < d <= 0.06", (tet_depths > 0.040) & (tet_depths <= 0.060)),
        ("d > 0.060        ", tet_depths > 0.060),
    ):
        if np.any(mask):
            print(
                f"  {label} | tets={int(np.sum(mask)):6d} | "
                f"max_edge median={np.median(e_max[mask]):.4f}, p90={np.percentile(e_max[mask], 90):.4f} | "
                f"AR median={np.median(ar[mask]):.2f}"
            )

    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)
    v_025, _, _ = interp_3d_with_boundary_fallback(
        d_025["points"], d_025["tets"], d_025["bnd_faces"], d_025["theta_eval"], eval_pts
    )
    v_grad, _, _ = interp_3d_with_boundary_fallback(
        pts_g, tets_g, bnd_g, d_grad["theta_eval"], eval_pts
    )
    eval_depths, _ = tree.query(eval_pts)
    x = eval_pts[:, 0]

    for k, t_val in [(0, 0.1), (1, 0.3)]:
        diff = v_025[k] - v_grad[k]
        print(f"\n=== 2. Difference Breakdown (lc=0.025 -> graded_s014) at t={t_val:.1f} ===")
        print("  By region:")
        for name, mask in (
            ("LE  (x<=0.15)", x <= 0.15),
            ("Mid (0.15..0.85)", (x > 0.15) & (x < 0.85)),
            ("TE  (x>=0.85)", x >= 0.85),
        ):
            rl2 = rel_l2_percent(v_025[k, mask], v_grad[k, mask])
            rms = float(np.sqrt(np.mean(diff[mask] ** 2)))
            print(f"    {name:<16} | n={int(np.sum(mask)):4d} | Rel L2={rl2:6.3f}% | RMS={rms:.5f}")

        print("  By depth from surface:")
        for name, mask in (
            ("d <= 0.020      ", eval_depths <= 0.020),
            ("0.020 < d <= 0.045", (eval_depths > 0.020) & (eval_depths <= 0.045)),
            ("d > 0.045       ", eval_depths > 0.045),
        ):
            if np.any(mask):
                rl2 = rel_l2_percent(v_025[k, mask], v_grad[k, mask])
                rms = float(np.sqrt(np.mean(diff[mask] ** 2)))
                print(f"    {name:<18} | n={int(np.sum(mask)):4d} | Rel L2={rl2:6.3f}% | RMS={rms:.5f}")


if __name__ == "__main__":
    main()
