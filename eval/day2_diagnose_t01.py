"""Read-only diagnostic for Day 2 t=0.1 error, FEM convergence at t=0.1, and error locations."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.airfoil import build_airfoil_mesh, compute_boundary_edges_and_normals
from pinn.day2_airfoil import AirfoilHeatPINN
from reference.fem2d import (
    interpolate_at_times,
    make_common_eval_points,
    rel_l2_percent,
    solve_fem2d,
)

EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]
SEEDS = [0, 1, 2]


def diagnose_saved_models() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = np.load("data/reference/fem_naca2412.npz")
    points = ref["points"]
    triangles = ref["triangles"]
    times = ref["times"]
    theta_fem = ref["theta"]

    edges, _, _ = compute_boundary_edges_and_normals(points, triangles)
    bnd_mask = np.zeros(len(points), dtype=bool)
    bnd_mask[np.unique(edges)] = True
    int_mask = ~bnd_mask
    te_mask = points[:, 0] >= 0.90
    le_mask = points[:, 0] <= 0.10

    x_t = torch.tensor(points[:, 0:1], dtype=torch.float32, device=device)
    y_t = torch.tensor(points[:, 1:2], dtype=torch.float32, device=device)

    print("=== 1. Saved Model Errors (Rel L2 %, RMS, Max) ===")
    for seed in SEEDS:
        ckpt = Path(f"pinn/checkpoints/day2_seed{seed}_lbfgs.pt")
        model = AirfoilHeatPINN(width=64, depth=4).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()

        print(f"\nSeed {seed}:")
        print("  t   | ||FEM||_rms | Rel L2 (%) | RMS      | Max Abs")
        for t_val in EVAL_TIMES:
            idx = int(round(t_val * (len(times) - 1)))
            ref_t = theta_fem[idx]
            with torch.no_grad():
                pred_t = model(x_t, y_t, torch.full_like(x_t, t_val)).cpu().numpy().squeeze()
            diff = pred_t - ref_t
            rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref_t) * 100.0)
            rms = float(np.sqrt(np.mean(diff**2)))
            max_err = float(np.max(np.abs(diff)))
            ref_rms = float(np.sqrt(np.mean(ref_t**2)))
            print(f"  {t_val:3.1f} | {ref_rms:11.4f} | {rel_l2:9.2f}% | {rms:.6f} | {max_err:.6f}")

            if t_val == 0.1:
                abs_err = np.abs(diff)
                worst = int(np.argmax(abs_err))
                loc = "boundary" if bnd_mask[worst] else "interior"
                print(
                    f"      -> t=0.1 regions (RMS / Max): "
                    f"Surface=({np.sqrt(np.mean(diff[bnd_mask]**2)):.5f} / {abs_err[bnd_mask].max():.5f}), "
                    f"Interior=({np.sqrt(np.mean(diff[int_mask]**2)):.5f} / {abs_err[int_mask].max():.5f}), "
                    f"LE(x<=0.1)=({np.sqrt(np.mean(diff[le_mask]**2)):.5f} / {abs_err[le_mask].max():.5f}), "
                    f"TE(x>=0.9)=({np.sqrt(np.mean(diff[te_mask]**2)):.5f} / {abs_err[te_mask].max():.5f})"
                )
                print(
                    f"      -> Worst node at t=0.1: ({points[worst, 0]:.4f}, {points[worst, 1]:.4f}) [{loc}] | "
                    f"FEM={ref_t[worst]:.5f}, PINN={pred_t[worst]:.5f}, |err|={abs_err[worst]:.5f}"
                )


def diagnose_fem_t01() -> None:
    print("\n=== 2. FEM Convergence at t = 0.1 Specifically ===")
    eval_pts = make_common_eval_points(n_pts=1000, seed=999)
    lc_list = [0.04, 0.02, 0.01]
    nt_list = [100, 200, 400]

    mesh_t01 = []
    finest_pts = finest_tris = None
    for lc in lc_list:
        pts, tris = build_airfoil_mesh(lc=lc, msh_path=None)
        times, theta_hist = solve_fem2d(pts, tris, nt=400)
        vals = interpolate_at_times(pts, tris, times, theta_hist, eval_pts, [0.1])[0]
        mesh_t01.append((lc, vals))
        if lc == lc_list[-1]:
            finest_pts, finest_tris = pts, tris

    for i in range(1, len(mesh_t01)):
        lc_p, v_p = mesh_t01[i - 1]
        lc_c, v_c = mesh_t01[i]
        print(f"  Mesh lc {lc_p:.3f} -> {lc_c:.3f} at t=0.1: Rel L2 = {rel_l2_percent(v_p, v_c):.4f}%")

    dt_t01 = []
    for nt in nt_list:
        times, theta_hist = solve_fem2d(finest_pts, finest_tris, nt=nt)
        vals = interpolate_at_times(finest_pts, finest_tris, times, theta_hist, eval_pts, [0.1])[0]
        dt_t01.append((nt, vals))

    for i in range(1, len(dt_t01)):
        nt_p, v_p = dt_t01[i - 1]
        nt_c, v_c = dt_t01[i]
        print(f"  Time nt {nt_p:3d} -> {nt_c:3d} at t=0.1: Rel L2 = {rel_l2_percent(v_p, v_c):.4f}%")


if __name__ == "__main__":
    diagnose_saved_models()
    diagnose_fem_t01()
