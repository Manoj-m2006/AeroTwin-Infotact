"""Refined 2D FEM convergence study (spatial lc and temporal nt, one variable at a time)."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.airfoil import build_airfoil_mesh, compute_boundary_edges_and_normals
from reference.fem2d import EVAL_TIMES, rel_l2_percent, solve_fem2d

CACHE_DIR = Path("data/reference/refined_cache")

SPATIAL_RUNS = [(0.01, 1600), (0.005, 1600), (0.0025, 1600)]
TEMPORAL_RUNS = [(0.005, 400), (0.005, 800), (0.005, 1600), (0.005, 3200)]
FINAL_RUN = (0.0025, 3200)


def cache_path(lc: float, nt: int) -> Path:
    """Return cache file path for a given (lc, nt) configuration."""
    return CACHE_DIR / f"fem_lc{lc:.4f}_nt{nt}.npz"


def run_single(lc: float, nt: int) -> Path:
    """Run one (lc, nt) FEM simulation if not already cached, saving EVAL_TIMES slices."""
    out_path = cache_path(lc, nt)
    if out_path.exists():
        print(f"[SKIP] Already cached: {out_path}")
        return out_path

    t0 = time.perf_counter()
    print(f"[RUN] lc={lc:.4f}, nt={nt} (dt={1.0/nt:.6f}) ...")
    points, triangles = build_airfoil_mesh(lc=lc, msh_path=None)
    times, theta_hist = solve_fem2d(points, triangles, nt=nt)

    indices = [int(round(t_val * (len(times) - 1))) for t_val in EVAL_TIMES]
    theta_eval = theta_hist[indices]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        points=points,
        triangles=triangles,
        eval_times=np.array(EVAL_TIMES, dtype=np.float64),
        theta_eval=theta_eval,
        lc=np.float64(lc),
        nt=np.int64(nt),
    )
    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] Saved {out_path} in {elapsed:.1f}s "
        f"(nodes={len(points)}, tris={len(triangles)})"
    )
    return out_path


def interp_with_boundary_fallback(
    points: np.ndarray,
    triangles: np.ndarray,
    theta_eval: np.ndarray,
    query_pts: np.ndarray,
    tol: float = 1e-10,
    max_allowed_dist: float = 0.001,
) -> tuple[np.ndarray, int, float]:
    """Interpolate P1 FEM solution onto query_pts using barycentric coords + nearest boundary."""
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]
    v0 = p1 - p0
    v1 = p2 - p0
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]

    n_q = len(query_pts)
    n_t_slices = len(theta_eval)
    out = np.zeros((n_t_slices, n_q), dtype=np.float64)

    outside_indices: list[int] = []
    chunk_size = 128

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        q = query_pts[start:end]  # (C, 2)
        v2 = q[:, None, :] - p0[None, :, :]  # (C, T, 2)

        w1 = (v2[:, :, 0] * v1[None, :, 1] - v2[:, :, 1] * v1[None, :, 0]) / det[None, :]
        w2 = (v0[None, :, 0] * v2[:, :, 1] - v0[None, :, 1] * v2[:, :, 0]) / det[None, :]
        w0 = 1.0 - w1 - w2

        min_w = np.minimum(w0, np.minimum(w1, w2))
        best_tri = np.argmax(min_w, axis=1)
        best_min_w = min_w[np.arange(end - start), best_tri]

        for local_i in range(end - start):
            qi = start + local_i
            if best_min_w[local_i] >= -tol:
                ti = int(best_tri[local_i])
                a, b, c = triangles[ti]
                wb0 = w0[local_i, ti]
                wb1 = w1[local_i, ti]
                wb2 = w2[local_i, ti]
                out[:, qi] = (
                    wb0 * theta_eval[:, a]
                    + wb1 * theta_eval[:, b]
                    + wb2 * theta_eval[:, c]
                )
            else:
                outside_indices.append(qi)

    n_outside = len(outside_indices)
    max_dist = 0.0

    if n_outside > 0:
        bnd_edges, _, _ = compute_boundary_edges_and_normals(points, triangles)
        e_a = points[bnd_edges[:, 0]]
        e_b = points[bnd_edges[:, 1]]
        e_vec = e_b - e_a
        e_len2 = np.sum(e_vec**2, axis=1)

        for qi in outside_indices:
            q = query_pts[qi]
            s = np.clip(np.sum((q[None, :] - e_a) * e_vec, axis=1) / e_len2, 0.0, 1.0)
            proj = e_a + s[:, None] * e_vec
            dists = np.linalg.norm(q[None, :] - proj, axis=1)
            best_e = int(np.argmin(dists))
            d_min = float(dists[best_e])
            if d_min > max_dist:
                max_dist = d_min
            if d_min > max_allowed_dist:
                raise RuntimeError(
                    f"Query point {qi} ({q[0]:.6f}, {q[1]:.6f}) is {d_min:.6e} chord "
                    f"outside mesh (exceeds limit {max_allowed_dist}). Stopping."
                )
            u, v = bnd_edges[best_e]
            s_best = float(s[best_e])
            out[:, qi] = (1.0 - s_best) * theta_eval[:, u] + s_best * theta_eval[:, v]

    return out, n_outside, max_dist


def compare_all() -> None:
    """Compare cached refined runs on identical points (all 1091 day2_metrics.py nodes)."""
    ref = np.load("data/reference/fem_naca2412.npz")
    eval_pts = ref["points"]  # exact 1091 points used by eval/day2_metrics.py
    te_mask = eval_pts[:, 0] >= 0.90

    all_configs = sorted(set(SPATIAL_RUNS + TEMPORAL_RUNS + [FINAL_RUN]))
    loaded: dict[tuple[float, int], dict] = {}
    missing = []
    for lc, nt in all_configs:
        p = cache_path(lc, nt)
        if not p.exists():
            missing.append((lc, nt))
        else:
            loaded[(lc, nt)] = dict(np.load(p))

    if missing:
        print("Missing cached runs (run them first):")
        for lc, nt in missing:
            print(f"  python reference/fem2d_convergence_refined.py --lc {lc} --nt {nt}")
        return

    print(
        f"\n=== Point-Inclusion & Boundary Projection Check "
        f"(query set: {len(eval_pts)} nodes from day2_metrics.py, {int(np.sum(te_mask))} in TE x>=0.90) ==="
    )
    interp_vals: dict[tuple[float, int], np.ndarray] = {}
    for cfg in all_configs:
        d = loaded[cfg]
        vals, n_out, max_dist = interp_with_boundary_fallback(
            d["points"], d["triangles"], d["theta_eval"], eval_pts
        )
        interp_vals[cfg] = vals
        print(
            f"  lc={cfg[0]:.4f}, nt={cfg[1]:4d} (nodes={len(d['points']):5d}, tris={len(d['triangles']):5d}) | "
            f"inside={len(eval_pts) - n_out:4d}/{len(eval_pts)} | outside={n_out:3d} | "
            f"max_dist={max_dist:.3e} chord"
        )

    def print_pair_table(title: str, pairs: list[tuple[tuple[float, int], tuple[float, int]]]) -> None:
        print(f"\n=== {title} ===")
        print(
            "  Comparison                          | t=0.1    | t=0.3    | t=0.6    | t=1.0    | "
            "TE t=0.1 | RMS t=0.1"
        )
        for c_prev, c_curr in pairs:
            v_p, v_c = interp_vals[c_prev], interp_vals[c_curr]
            diffs = [rel_l2_percent(v_p[i], v_c[i]) for i in range(len(EVAL_TIMES))]
            te_d = rel_l2_percent(v_p[0, te_mask], v_c[0, te_mask])
            rms_01 = float(np.sqrt(np.mean((v_p[0] - v_c[0]) ** 2)))
            label = f"({c_prev[0]:.4f},{c_prev[1]:4d}) -> ({c_curr[0]:.4f},{c_curr[1]:4d})"
            print(
                f"  {label:<35} | {diffs[0]:6.4f}% | {diffs[1]:6.4f}% | "
                f"{diffs[2]:6.4f}% | {diffs[3]:6.4f}% | {te_d:6.4f}% | {rms_01:.3e}"
            )

    print_pair_table(
        "Spatial Convergence (nt = 1600)",
        [((0.01, 1600), (0.005, 1600)), ((0.005, 1600), (0.0025, 1600))],
    )
    print_pair_table(
        "Temporal Convergence (lc = 0.005)",
        [
            ((0.005, 400), (0.005, 800)),
            ((0.005, 800), (0.005, 1600)),
            ((0.005, 1600), (0.005, 3200)),
        ],
    )
    print_pair_table(
        "Finest Mesh / Time Checks & Original vs Finest",
        [((0.005, 1600), (0.0025, 3200)), ((0.0025, 1600), (0.0025, 3200))],
    )

    # Compare original saved FEM reference directly against finest (0.0025, 3200)
    orig_theta_eval = ref["theta"][[int(round(t * (len(ref["times"]) - 1))) for t in EVAL_TIMES]]
    finest = interp_vals[FINAL_RUN]
    diffs_orig = [rel_l2_percent(orig_theta_eval[i], finest[i]) for i in range(len(EVAL_TIMES))]
    te_orig = rel_l2_percent(orig_theta_eval[0, te_mask], finest[0, te_mask])
    rms_orig = float(np.sqrt(np.mean((orig_theta_eval[0] - finest[0]) ** 2)))
    print(
        f"  {'orig(0.0100, 400) -> (0.0025,3200)':<35} | {diffs_orig[0]:6.4f}% | "
        f"{diffs_orig[1]:6.4f}% | {diffs_orig[2]:6.4f}% | {diffs_orig[3]:6.4f}% | "
        f"{te_orig:6.4f}% | {rms_orig:.3e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Refined 2D FEM convergence study.")
    parser.add_argument("--lc", type=float, help="Mesh size lc for a single run.")
    parser.add_argument("--nt", type=int, help="Time steps nt for a single run.")
    parser.add_argument("--all", action="store_true", help="Run all missing configurations.")
    parser.add_argument("--compare", action="store_true", help="Compare all cached configurations.")
    args = parser.parse_args()

    if args.lc is not None and args.nt is not None:
        run_single(args.lc, args.nt)
    elif args.all:
        for lc, nt in sorted(set(SPATIAL_RUNS + TEMPORAL_RUNS + [FINAL_RUN])):
            run_single(lc, nt)
        compare_all()
    elif args.compare:
        compare_all()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
