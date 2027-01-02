"""Read-only diagnostic: locate t=0.1 differences between P2 lc=0.025 and P2 graded_vol014."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reference.fem3d import rel_l2_percent
from reference.fem3d_diagnose_quality import tet_edge_lengths_and_aspect
from reference.fem3d_p2 import interp_p2_fast, p2_cache_path
from reference.fem3d_spatial_convergence import make_common_3d_eval_points


def main() -> None:
    d_025 = dict(np.load(p2_cache_path("0.025", 3200)))
    d_vol = dict(np.load(p2_cache_path("graded_vol014", 3200)))
    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)

    v_025, _, _ = interp_p2_fast(
        d_025["points"], d_025["tets"], d_025["bnd_faces"], d_025["theta_eval"], eval_pts
    )
    v_vol, _, _ = interp_p2_fast(
        d_vol["points"], d_vol["tets"], d_vol["bnd_faces"], d_vol["theta_eval"], eval_pts
    )

    diff_01 = v_025[0] - v_vol[0]
    abs_01 = np.abs(diff_01)

    bnd_centroids = d_vol["points"][d_vol["bnd_faces"]].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)

    x, z = eval_pts[:, 0], eval_pts[:, 2]
    print("=== Regional Breakdown at t=0.1 (P2 lc=0.025 -> P2 graded_vol014) ===")
    for name, mask in (
        ("LE  (x<=0.15)      ", x <= 0.15),
        ("Mid (0.15..0.85)   ", (x > 0.15) & (x < 0.85)),
        ("TE  (x>=0.85)      ", x >= 0.85),
        ("Caps (z<=0.05|>=1.95)", (z <= 0.05) | (z >= 1.95)),
        ("Mid-span           ", (z > 0.05) & (z < 1.95)),
    ):
        rl2 = rel_l2_percent(v_025[0, mask], v_vol[0, mask])
        rms = float(np.sqrt(np.mean(diff_01[mask] ** 2)))
        print(f"  {name} | n={int(np.sum(mask)):4d} | Rel L2={rl2:6.4f}% | RMS={rms:.6f} | Max={abs_01[mask].max():.6f}")

    _, e_max_025, _ = tet_edge_lengths_and_aspect(d_025["points"], d_025["tets"])
    _, e_max_vol, _ = tet_edge_lengths_and_aspect(d_vol["points"], d_vol["tets"])
    tree_025 = cKDTree(d_025["points"][d_025["tets"]].mean(axis=1))
    tree_vol = cKDTree(d_vol["points"][d_vol["tets"]].mean(axis=1))

    top_idx = np.argsort(abs_01)[-10:][::-1]
    print("\n=== Top 10 Worst-Difference Points at t=0.1 ===")
    print("  #  | (x, y, z)                 | depth  | th_025  | th_vol  | |diff|   | edge_025 | edge_vol")
    for rank, idx in enumerate(top_idx, start=1):
        p = eval_pts[idx]
        _, t025 = tree_025.query(p)
        _, tvol = tree_vol.query(p)
        print(
            f"  {rank:2d} | ({p[0]:.4f}, {p[1]:+.4f}, {p[2]:.4f}) | {depths[idx]:.4f} | "
            f"{v_025[0, idx]:.5f} | {v_vol[0, idx]:.5f} | {abs_01[idx]:.6f} | "
            f"{e_max_025[t025]:.4f}   | {e_max_vol[tvol]:.4f}"
        )


if __name__ == "__main__":
    main()
