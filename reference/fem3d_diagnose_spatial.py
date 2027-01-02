"""Read-only diagnostic: locate lc=0.035->0.025 t=0.1 diff & test consistent mass."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reference.fem3d import EVAL_TIMES, load_tet_mesh_from_msh, rel_l2_percent, solve_fem3d
from reference.fem3d_spatial_convergence import (
    cache_path_for,
    interp_3d_with_boundary_fallback,
    make_common_3d_eval_points,
    msh_path_for,
)


def main() -> None:
    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)

    # Part A: Spatial breakdown of existing lumped-mass cache at t=0.1
    d35 = dict(np.load(cache_path_for(0.035, 3200)))
    d25 = dict(np.load(cache_path_for(0.025, 3200)))

    v35, out35, _ = interp_3d_with_boundary_fallback(
        d35["points"], d35["tets"], d35["bnd_faces"], d35["theta_eval"], eval_pts
    )
    v25, out25, _ = interp_3d_with_boundary_fallback(
        d25["points"], d25["tets"], d25["bnd_faces"], d25["theta_eval"], eval_pts
    )
    print(f"=== Part A: Cached Lumped-Mass (lc=0.035 -> 0.025) Breakdown at t=0.1 ===")
    print(f"  Outside points: lc=0.035 -> {out35}, lc=0.025 -> {out25}")
    diff_01 = v35[0] - v25[0]
    abs_01 = np.abs(diff_01)
    x = eval_pts[:, 0]
    for name, mask in (
        ("LE  (x<=0.15)", x <= 0.15),
        ("Mid (0.15..0.85)", (x > 0.15) & (x < 0.85)),
        ("TE  (x>=0.85)", x >= 0.85),
    ):
        rl2 = rel_l2_percent(v35[0, mask], v25[0, mask])
        rms = float(np.sqrt(np.mean(diff_01[mask] ** 2)))
        print(f"  {name:<16} | n={int(np.sum(mask)):4d} | Rel L2={rl2:6.3f}% | RMS={rms:.5f} | Max={abs_01[mask].max():.5f}")

    top_idx = np.argsort(abs_01)[-3:][::-1]
    print("  Top 3 worst-diff points at t=0.1:")
    for idx in top_idx:
        p = eval_pts[idx]
        print(
            f"    ({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}) | "
            f"lc0.035={v35[0, idx]:.5f}, lc0.025={v25[0, idx]:.5f}, |diff|={abs_01[idx]:.5f}"
        )

    # Part B: Consistent mass (lump_mass=False) on existing meshes
    print("\n=== Part B: Consistent Mass (lump_mass=False) on Existing Meshes (nt=3200) ===")
    eval_indices = [int(round(t_val * 3200)) for t_val in EVAL_TIMES]
    cons_vals = {}
    for lc in [0.035, 0.025]:
        pts, tets = load_tet_mesh_from_msh(msh_path_for(lc))
        res = solve_fem3d(pts, tets, nt=3200, lump_mass=False)
        th_eval = res["theta_hist"][eval_indices]
        vals, n_out, _ = interp_3d_with_boundary_fallback(
            pts, tets, d35["bnd_faces"] if lc == 0.035 else d25["bnd_faces"], th_eval, eval_pts
        )
        cons_vals[lc] = vals
        print(
            f"  lc={lc:.3f} | time={res['runtime_s']:.2f}s | mem={res['peak_mem_mb']:.1f} MB | "
            f"min_theta={res['theta_hist'].min():+.6e} | outside={n_out}"
        )

    print("  Consistent-mass lc 0.035 -> 0.025 Rel L2 (%):")
    for k, t_val in enumerate(EVAL_TIMES):
        rl2 = rel_l2_percent(cons_vals[0.035][k], cons_vals[0.025][k])
        print(f"    t={t_val:.1f}: {rl2:.4f}%")


if __name__ == "__main__":
    main()
