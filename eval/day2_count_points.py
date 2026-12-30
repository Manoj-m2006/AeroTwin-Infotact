"""Count training points with x >= 0.9 and t <= 0.15 for seeds 0, 1, 2 (Adam & L-BFGS)."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.sampling import sample_airfoil_points
from pinn.day2_airfoil import AirfoilHeatPINN, make_spacetime_set


def camber_y(x: np.ndarray) -> np.ndarray:
    """NACA 2412 camber line y_c(x) for splitting upper vs lower surface."""
    m, p = 0.02, 0.4
    return np.where(
        x < p,
        (m / (p**2)) * (2.0 * p * x - x**2),
        (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
    )


def count_region(
    x: np.ndarray, y: np.ndarray, t: np.ndarray, is_boundary: bool
) -> tuple[int, int] | int:
    """Count points with x >= 0.9 and t <= 0.15 (split upper/lower if boundary)."""
    mask = (x >= 0.9) & (t <= 0.15)
    if not is_boundary:
        return int(np.sum(mask))
    yc = camber_y(x)
    upper = int(np.sum(mask & (y >= yc)))
    lower = int(np.sum(mask & (y < yc)))
    return upper, lower


def main() -> None:
    device = torch.device("cpu")
    ref = np.load("data/reference/fem_naca2412.npz")
    mesh_points = ref["points"]
    mesh_tris = ref["triangles"]

    for seed in [0, 1, 2]:
        torch.manual_seed(seed)
        np.random.seed(seed)

        adam_pool = sample_airfoil_points(
            mesh_points,
            mesh_tris,
            n_interior_uniform=25000,
            n_interior_surface=15000,
            n_boundary=6000,
            seed=1000 + seed,
        )
        lbfgs_pts = make_spacetime_set(
            mesh_points,
            mesh_tris,
            n_uniform=8000,
            n_surface=4000,
            n_boundary=1500,
            seed=2000 + seed,
            device=device,
        )

        # Match exact RNG consumption of model initialization before Adam loop
        _ = AirfoilHeatPINN(width=64, depth=4)

        adam_int_count = 0
        adam_up_count = 0
        adam_low_count = 0

        pool_xf = adam_pool["interior"][:, 0]
        pool_xb = adam_pool["boundary"][:, 0]
        pool_yb = adam_pool["boundary"][:, 1]

        for _ in range(5000):
            idx_f = torch.randint(0, len(pool_xf), (2000,)).numpy()
            idx_b = torch.randint(0, len(pool_xb), (400,)).numpy()
            t_f = torch.rand(2000).numpy()
            t_b = torch.rand(400).numpy()

            adam_int_count += count_region(pool_xf[idx_f], np.zeros_like(t_f), t_f, False)
            up, low = count_region(pool_xb[idx_b], pool_yb[idx_b], t_b, True)
            adam_up_count += up
            adam_low_count += low

        lb_int = count_region(
            lbfgs_pts["x_f"].numpy().squeeze(),
            lbfgs_pts["y_f"].numpy().squeeze(),
            lbfgs_pts["t_f"].numpy().squeeze(),
            False,
        )
        lb_up, lb_low = count_region(
            lbfgs_pts["x_b"].numpy().squeeze(),
            lbfgs_pts["y_b"].numpy().squeeze(),
            lbfgs_pts["t_b"].numpy().squeeze(),
            True,
        )

        print(f"\n=== Seed {seed} (points with x >= 0.90 and t <= 0.15) ===")
        print(
            f"  Adam (5000 steps total) : Interior={adam_int_count} ({adam_int_count/5000:.1f}/step) | "
            f"Upper={adam_up_count} ({adam_up_count/5000:.1f}/step) | "
            f"Lower={adam_low_count} ({adam_low_count/5000:.1f}/step)"
        )
        print(
            f"  L-BFGS (fixed batch)    : Interior={lb_int}/12000 | "
            f"Upper={lb_up}/1500 | Lower={lb_low}/1500"
        )


if __name__ == "__main__":
    main()
