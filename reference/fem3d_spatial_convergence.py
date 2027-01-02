"""Day 3 Phase 2: 3D FEM spatial convergence study (lc = 0.075, 0.050, 0.035 at nt = 3200)."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import (
    build_simple_blade_mesh,
    compute_boundary_faces_and_normals,
)
from geometry_3d.sampling_3d import points_inside_blade_3d, sample_volume_uniform_interior
from reference.fem3d import (
    EVAL_TIMES,
    MSH_PATH,
    load_tet_mesh_from_msh,
    rel_l2_percent,
    solve_fem3d,
)

SPATIAL_MSH_DIR = Path("data/geometry_3d/spatial_study")
SPATIAL_REF_DIR = Path("data/reference_3d/spatial_study")
DEFAULT_LCS = [0.075, 0.050, 0.035, 0.025]
DEFAULT_NT = 3200


def msh_path_for(lc: float) -> Path:
    return SPATIAL_MSH_DIR / f"blade_lc{lc:.3f}.msh"


def cache_path_for(lc: float, nt: int) -> Path:
    return SPATIAL_REF_DIR / f"fem3d_lc{lc:.3f}_nt{nt}.npz"


def run_single(lc: float, nt: int = DEFAULT_NT) -> Path:
    """Generate/load mesh for lc, run 3D FEM at nt, and cache EVAL_TIMES slices."""
    out_npz = cache_path_for(lc, nt)
    if out_npz.exists():
        print(f"[SKIP] Already cached: {out_npz}")
        return out_npz

    if abs(lc - 0.050) < 1e-9 and MSH_PATH.exists():
        print(f"[LOAD] Reusing existing validated mesh {MSH_PATH} for lc={lc:.3f}")
        points, tets = load_tet_mesh_from_msh(MSH_PATH)
    else:
        msh_file = msh_path_for(lc)
        print(f"[MESH] Generating lc={lc:.3f} -> {msh_file}")
        points, tets = build_simple_blade_mesh(lc=lc, msh_path=msh_file)

    bnd_faces, _, _ = compute_boundary_faces_and_normals(points, tets)
    print(
        f"[SOLVE] lc={lc:.3f}, nt={nt} | nodes={len(points)}, tets={len(tets)}, "
        f"bnd_faces={len(bnd_faces)} ..."
    )
    res = solve_fem3d(points, tets, nt=nt, lump_mass=True)
    eval_indices = [int(round(t_val * nt)) for t_val in EVAL_TIMES]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        points=points,
        tets=tets,
        bnd_faces=bnd_faces,
        eval_times=np.array(EVAL_TIMES, dtype=np.float64),
        theta_eval=res["theta_hist"][eval_indices],
        lc=np.float64(lc),
        nt=np.int64(nt),
        runtime_s=np.float64(res["runtime_s"]),
        peak_mem_mb=np.float64(res["peak_mem_mb"]),
        max_rel_res=np.float64(res["max_rel_res"]),
        energy_rel_diff=np.float64(res["energy_rel_diff"]),
    )
    print(
        f"[DONE] Saved {out_npz} | time={res['runtime_s']:.2f}s | "
        f"peak_mem={res['peak_mem_mb']:.1f} MB | "
        f"theta=[{res['theta_hist'].min():.5f}, {res['theta_hist'].max():.5f}]"
    )
    return out_npz


def make_common_3d_eval_points(n_pts: int = 2000, seed: int = 777) -> np.ndarray:
    """Create fixed interior points strictly inside the blade for all spatial meshes."""
    pts_base, tets_base = load_tet_mesh_from_msh(MSH_PATH)
    rng = np.random.default_rng(seed)
    collected = []
    remaining = n_pts
    eps = 0.004
    offsets = np.array(
        [
            [eps, 0.0, 0.0],
            [-eps, 0.0, 0.0],
            [0.0, eps, 0.0],
            [0.0, -eps, 0.0],
            [0.0, 0.0, eps],
            [0.0, 0.0, -eps],
        ]
    )

    while remaining > 0:
        cand = sample_volume_uniform_interior(pts_base, tets_base, max(remaining * 2, 512), rng)
        ok = points_inside_blade_3d(cand)
        for off in offsets:
            ok &= points_inside_blade_3d(cand + off)
        valid = cand[ok]
        if len(valid) > 0:
            take = valid[:remaining]
            collected.append(take)
            remaining -= len(take)

    return np.vstack(collected)


def closest_point_on_triangle(
    q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[float, float, float, float]:
    """Return (dist, w_a, w_b, w_c) for closest point on triangle (a, b, c) to q."""
    ab = b - a
    ac = c - a
    ap = q - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(q - a)), 1.0, 0.0, 0.0

    bp = q - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(q - b)), 0.0, 1.0, 0.0

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        proj = a + v * ab
        return float(np.linalg.norm(q - proj)), 1.0 - v, v, 0.0

    cp = q - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(q - c)), 0.0, 0.0, 1.0

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        proj = a + w * ac
        return float(np.linalg.norm(q - proj)), 1.0 - w, 0.0, w

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        proj = b + w * (c - b)
        return float(np.linalg.norm(q - proj)), 0.0, 1.0 - w, w

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    proj = u * a + v * b + w * c
    return float(np.linalg.norm(q - proj)), u, v, w


def interp_3d_with_boundary_fallback(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    theta_eval: np.ndarray,
    query_pts: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, int, float]:
    """Interpolate P1 3D FEM solution onto query_pts with nearest-boundary fallback."""
    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]

    tet_coords = points[tets]  # (T, 4, 3)
    tet_min = tet_coords.min(axis=1)
    tet_max = tet_coords.max(axis=1)

    mats = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=-1)  # (T, 3, 3)
    inv_mats = np.linalg.inv(mats)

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
                a, b, c, d = tets[ti]
                wb0 = float(w0[best_local])
                wb1, wb2, wb3 = [float(x) for x in w123[best_local]]
                out[:, qi] = (
                    wb0 * theta_eval[:, a]
                    + wb1 * theta_eval[:, b]
                    + wb2 * theta_eval[:, c]
                    + wb3 * theta_eval[:, d]
                )
                continue
        outside_indices.append(qi)

    n_outside = len(outside_indices)
    max_dist = 0.0
    if n_outside > 0:
        tri_centroids = points[bnd_faces].mean(axis=1)
        for qi in outside_indices:
            q = query_pts[qi]
            # Check top 24 closest boundary triangles by centroid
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


def compare_spatial(lc_list: list[float], nt: int = DEFAULT_NT) -> None:
    """Interpolate cached spatial FEM solutions onto common 3D points and compare."""
    loaded = {}
    for lc in lc_list:
        p = cache_path_for(lc, nt)
        if not p.exists():
            print(f"Missing cache: {p}. Run with --lc {lc} --nt {nt} first.")
            return
        loaded[lc] = dict(np.load(p))

    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)
    print(f"\n=== 3D Spatial Convergence Summary (nt={nt}, common interior points={len(eval_pts)}) ===")
    print("  lc    | Nodes  | Tets   | BndFaces | Time (s) | Peak Mem (MB) | Outside | Max Dist")

    interp_vals: dict[float, np.ndarray] = {}
    for lc in lc_list:
        d = loaded[lc]
        vals, n_out, max_dist = interp_3d_with_boundary_fallback(
            d["points"], d["tets"], d["bnd_faces"], d["theta_eval"], eval_pts
        )
        interp_vals[lc] = vals
        print(
            f"  {lc:.3f} | {len(d['points']):6d} | {len(d['tets']):6d} | "
            f"{len(d['bnd_faces']):8d} | {float(d['runtime_s']):8.2f} | "
            f"{float(d['peak_mem_mb']):13.1f} | {n_out:7d} | {max_dist:.3e}"
        )

    print("\n=== Successive Spatial Relative L2 Differences (%) ===")
    print("  Comparison        | t=0.1    | t=0.3    | t=0.6    | t=1.0")
    conv_rows = []
    report_lines = [
        f"3D FEM Spatial Convergence Report (nt={nt}, common points={len(eval_pts)})",
        "====================================================================",
    ]
    for i in range(1, len(lc_list)):
        lc_p, lc_c = lc_list[i - 1], lc_list[i]
        vp, vc = interp_vals[lc_p], interp_vals[lc_c]
        diffs = [rel_l2_percent(vp[k], vc[k]) for k in range(len(EVAL_TIMES))]
        conv_rows.append((f"lc {lc_p:.3f} -> {lc_c:.3f}", diffs))
        line = (
            f"  lc {lc_p:.3f} -> {lc_c:.3f} | {diffs[0]:6.4f}% | {diffs[1]:6.4f}% | "
            f"{diffs[2]:6.4f}% | {diffs[3]:6.4f}%"
        )
        print(line)
        report_lines.append(line)

    finest_diffs = conv_rows[-1][1]
    all_below_05 = all(d < 0.5 for d in finest_diffs)
    status_line = (
        f"\nTarget (< 0.5% at all 4 times for {lc_list[-2]:.3f} -> {lc_list[-1]:.3f}): "
        f"{'PASS' if all_below_05 else 'FAIL'}"
    )
    print(status_line)
    report_lines.append(status_line)

    # Quantify undershoot in the finest mesh without clipping
    finest_d = loaded[lc_list[-1]]
    finest_th = finest_d["theta_eval"]
    finest_pts = finest_d["points"]
    print(f"\n=== Undershoot Quantification in Finest Mesh (lc={lc_list[-1]:.3f}, no clipping) ===")
    report_lines.append(f"\nUndershoot Quantification (lc={lc_list[-1]:.3f}):")
    for k, t_val in enumerate(EVAL_TIMES):
        th_k = finest_th[k]
        neg_mask = th_k < 0.0
        n_neg = int(np.sum(neg_mask))
        pct_neg = 100.0 * n_neg / len(th_k)
        min_idx = int(np.argmin(th_k))
        min_val = float(th_k[min_idx])
        p_min = finest_pts[min_idx]
        u_line = (
            f"  t={t_val:.1f} | min={min_val:+.6e} at ({p_min[0]:.3f},{p_min[1]:.3f},{p_min[2]:.3f}) | "
            f"neg_nodes={n_neg}/{len(th_k)} ({pct_neg:.2f}%)"
        )
        print(u_line)
        report_lines.append(u_line)

    report_path = SPATIAL_REF_DIR / "spatial_convergence_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"\nSaved spatial convergence report to {report_path}")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x_pos = np.arange(len(EVAL_TIMES))
    for label, diffs in conv_rows:
        ax.plot(x_pos, diffs, "o-", label=label)
    ax.axhline(0.5, color="crimson", ls="--", lw=1.2, label="0.5% target")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"t={t:.1f}" for t in EVAL_TIMES])
    ax.set_ylabel("Relative L2 Difference (%)")
    ax.set_title(f"Day 3 3D FEM Spatial Convergence (nt={nt})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()

    plot_path = Path("eval/day3_fem3d_spatial_convergence_4meshes.png")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved spatial convergence plot to {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 3D FEM spatial convergence study.")
    parser.add_argument("--lc", type=float, help="Run a single mesh size lc.")
    parser.add_argument("--nt", type=int, default=DEFAULT_NT, help="Number of time steps.")
    parser.add_argument("--all", action="store_true", help="Run all 3 meshes and compare.")
    parser.add_argument("--compare", action="store_true", help="Compare cached spatial runs.")
    args = parser.parse_args()

    if args.lc is not None:
        run_single(args.lc, nt=args.nt)
    elif args.all:
        for lc in DEFAULT_LCS:
            run_single(lc, nt=args.nt)
        compare_spatial(DEFAULT_LCS, nt=args.nt)
    elif args.compare:
        compare_spatial(DEFAULT_LCS, nt=args.nt)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
