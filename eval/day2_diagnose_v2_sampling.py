"""Diagnostic for Day 2 V2 stratified sampling (counts, distributions, and rejection rates)."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_count_points import camber_y
from geometry.sampling import points_inside_airfoil, sample_airfoil_points_v2
from pinn.day2_airfoil import AirfoilHeatPINN
from pinn.day2_airfoil_v2 import make_spacetime_set_v2, sample_batch_time_torch


def main() -> None:
    device = torch.device("cpu")
    ref = np.load("data/reference/fem_naca2412.npz")
    mesh_points = ref["points"]
    mesh_tris = ref["triangles"]

    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        adam_pool = sample_airfoil_points_v2(
            mesh_points,
            mesh_tris,
            n_interior_total=40000,
            n_boundary_total=6000,
            seed=1000 + seed,
        )
        lbfgs_pts = make_spacetime_set_v2(
            mesh_points,
            mesh_tris,
            n_interior_total=12000,
            n_boundary_total=1500,
            seed=2000 + seed,
            device=device,
        )

        # Verify all interior points are inside the airfoil
        all_inside_adam = bool(np.all(points_inside_airfoil(adam_pool["interior"])))
        lb_xy = np.column_stack(
            [lbfgs_pts["x_f"].numpy().squeeze(), lbfgs_pts["y_f"].numpy().squeeze()]
        )
        all_inside_lbfgs = bool(np.all(points_inside_airfoil(lb_xy)))

        # Replay Adam temporal draws
        _ = AirfoilHeatPINN(width=64, depth=4)
        pool_xf = adam_pool["interior"][:, 0]
        pool_xb = adam_pool["boundary"][:, 0]
        pool_yb = adam_pool["boundary"][:, 1]

        adam_early_f = adam_early_b = 0
        adam_te09_t015_int = adam_te09_t015_up = adam_te09_t015_low = 0
        for _ in range(5000):
            idx_f = torch.randint(0, len(pool_xf), (2000,)).numpy()
            idx_b = torch.randint(0, len(pool_xb), (400,)).numpy()
            t_f = sample_batch_time_torch(2000, device).numpy().squeeze()
            t_b = sample_batch_time_torch(400, device).numpy().squeeze()

            adam_early_f += int(np.sum(t_f <= 0.2))
            adam_early_b += int(np.sum(t_b <= 0.2))
            adam_te09_t015_int += int(np.sum((pool_xf[idx_f] >= 0.90) & (t_f <= 0.15)))

            xb_s, yb_s = pool_xb[idx_b], pool_yb[idx_b]
            yc_s = camber_y(xb_s)
            m = (xb_s >= 0.90) & (t_b <= 0.15)
            adam_te09_t015_up += int(np.sum(m & (yb_s >= yc_s)))
            adam_te09_t015_low += int(np.sum(m & (yb_s < yc_s)))

        lb_xf = lbfgs_pts["x_f"].numpy().squeeze()
        lb_tf = lbfgs_pts["t_f"].numpy().squeeze()
        lb_xb = lbfgs_pts["x_b"].numpy().squeeze()
        lb_yb = lbfgs_pts["y_b"].numpy().squeeze()
        lb_tb = lbfgs_pts["t_b"].numpy().squeeze()
        lb_yc = camber_y(lb_xb)

        lb_te85_int = int(np.sum(lb_xf >= 0.85))
        lb_te85_up = int(np.sum((lb_xb >= 0.85) & (lb_yb >= lb_yc)))
        lb_te85_low = int(np.sum((lb_xb >= 0.85) & (lb_yb < lb_yc)))

        lb_09_015_int = int(np.sum((lb_xf >= 0.90) & (lb_tf <= 0.15)))
        lb_09_015_up = int(np.sum((lb_xb >= 0.90) & (lb_tb <= 0.15) & (lb_yb >= lb_yc)))
        lb_09_015_low = int(np.sum((lb_xb >= 0.90) & (lb_tb <= 0.15) & (lb_yb < lb_yc)))

        print(f"\n=== Seed {seed} V2 Sampling Diagnostic ===")
        print(f"  All interior inside airfoil: Adam={all_inside_adam}, L-BFGS={all_inside_lbfgs}")
        print(
            f"  Adam pool: Interior={len(adam_pool['interior'])} "
            f"(Uni={len(adam_pool['interior_uniform'])}, Surf={len(adam_pool['interior_surface'])}, "
            f"TE={len(adam_pool['interior_te'])}) | Boundary={len(adam_pool['boundary'])}"
        )
        print(
            f"  Adam t<=0.20: PDE={adam_early_f}/10000000 ({100*adam_early_f/1e7:.1f}%), "
            f"BC={adam_early_b}/2000000 ({100*adam_early_b/2e6:.1f}%)"
        )
        print(
            f"  Adam (x>=0.90, t<=0.15): Interior={adam_te09_t015_int}, "
            f"Upper={adam_te09_t015_up}, Lower={adam_te09_t015_low}"
        )
        print(
            f"  L-BFGS totals: Interior={len(lb_xf)}, Boundary={len(lb_xb)} | "
            f"t<=0.20: PDE={int(np.sum(lb_tf<=0.2))}/{len(lb_tf)}, "
            f"BC={int(np.sum(lb_tb<=0.2))}/{len(lb_tb)}"
        )
        print(
            f"  L-BFGS TE (x>=0.85): Interior={lb_te85_int}, "
            f"Upper={lb_te85_up}, Lower={lb_te85_low}"
        )
        print(
            f"  L-BFGS (x>=0.90, t<=0.15): Interior={lb_09_015_int}, "
            f"Upper={lb_09_015_up}, Lower={lb_09_015_low}"
        )
        print("  Near-surface rejection rates (Adam pool):")
        for reg, (att, rej) in adam_pool["rejection_stats"].items():
            rate = (100.0 * rej / att) if att > 0 else 0.0
            print(f"    {reg:<3}: {rej}/{att} ({rate:.2f}%)")


if __name__ == "__main__":
    main()
