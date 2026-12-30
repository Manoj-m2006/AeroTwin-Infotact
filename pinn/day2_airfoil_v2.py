"""Day 2 V2: 2D transient heat PINN with stratified space-time sampling."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.sampling import sample_airfoil_points_v2, sample_stratified_time
from pinn.day2_airfoil import (
    AirfoilHeatPINN,
    eval_losses_float,
    make_spacetime_set,
    physics_losses,
)


def make_spacetime_set_v2(
    mesh_points: np.ndarray,
    mesh_tris: np.ndarray,
    n_interior_total: int,
    n_boundary_total: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Sample V2 stratified spatial points paired with 50/50 early-time t."""
    spatial = sample_airfoil_points_v2(
        mesh_points,
        mesh_tris,
        n_interior_total=n_interior_total,
        n_boundary_total=n_boundary_total,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 500)
    t_int = sample_stratified_time(len(spatial["interior"]), rng, early_frac=0.5, t_split=0.2)
    t_bnd = sample_stratified_time(len(spatial["boundary"]), rng, early_frac=0.5, t_split=0.2)

    return {
        "x_f": torch.tensor(spatial["interior"][:, 0:1], dtype=torch.float32, device=device),
        "y_f": torch.tensor(spatial["interior"][:, 1:2], dtype=torch.float32, device=device),
        "t_f": torch.tensor(t_int, dtype=torch.float32, device=device),
        "x_b": torch.tensor(spatial["boundary"][:, 0:1], dtype=torch.float32, device=device),
        "y_b": torch.tensor(spatial["boundary"][:, 1:2], dtype=torch.float32, device=device),
        "t_b": torch.tensor(t_bnd, dtype=torch.float32, device=device),
        "nx_b": torch.tensor(spatial["normals"][:, 0:1], dtype=torch.float32, device=device),
        "ny_b": torch.tensor(spatial["normals"][:, 1:2], dtype=torch.float32, device=device),
    }


def sample_batch_time_torch(n_samples: int, device: torch.device) -> torch.Tensor:
    """Draw 50% t in [0.0, 0.2] and 50% t in [0.2, 1.0] on device."""
    n_early = n_samples // 2
    n_late = n_samples - n_early
    t_early = 0.2 * torch.rand(n_early, 1, device=device)
    t_late = 0.2 + 0.8 * torch.rand(n_late, 1, device=device)
    t_all = torch.cat([t_early, t_late], dim=0)
    perm = torch.randperm(n_samples, device=device)
    return t_all[perm]


def train_seed_v2(
    seed: int,
    mesh_points: np.ndarray,
    mesh_tris: np.ndarray,
    val_pts: dict[str, torch.Tensor],
    device: torch.device,
    quick: bool = False,
) -> None:
    """Train Day 2 V2 PINN (Adam -> L-BFGS) and save to pinn/checkpoints_v2/."""
    t0_wall = time.perf_counter()

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    adam_steps = 200 if quick else 5000
    lbfgs_iters = 50 if quick else 500
    adam_batch_f = 512 if quick else 2000
    adam_batch_b = 128 if quick else 400
    n_lbfgs_int = 1500 if quick else 12000
    n_lbfgs_bnd = 300 if quick else 1500

    adam_pool = sample_airfoil_points_v2(
        mesh_points,
        mesh_tris,
        n_interior_total=3000 if quick else 40000,
        n_boundary_total=500 if quick else 6000,
        seed=1000 + seed,
    )
    adam_xf_all = torch.tensor(adam_pool["interior"][:, 0:1], dtype=torch.float32, device=device)
    adam_yf_all = torch.tensor(adam_pool["interior"][:, 1:2], dtype=torch.float32, device=device)
    adam_xb_all = torch.tensor(adam_pool["boundary"][:, 0:1], dtype=torch.float32, device=device)
    adam_yb_all = torch.tensor(adam_pool["boundary"][:, 1:2], dtype=torch.float32, device=device)
    adam_nxb_all = torch.tensor(adam_pool["normals"][:, 0:1], dtype=torch.float32, device=device)
    adam_nyb_all = torch.tensor(adam_pool["normals"][:, 1:2], dtype=torch.float32, device=device)

    lbfgs_pts = make_spacetime_set_v2(
        mesh_points,
        mesh_tris,
        n_interior_total=n_lbfgs_int,
        n_boundary_total=n_lbfgs_bnd,
        seed=2000 + seed,
        device=device,
    )

    model = AirfoilHeatPINN(width=64, depth=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\n=== Seed {seed} V2 ({'quick' if quick else 'full'}) ===")
    print(
        f"Adam: {adam_steps} steps (batch {adam_batch_f} PDE, {adam_batch_b} BC) | "
        f"L-BFGS: {lbfgs_iters} iters (fixed {len(lbfgs_pts['x_f'])} PDE, {len(lbfgs_pts['x_b'])} BC)"
    )

    model.train()
    n_pool_f = len(adam_xf_all)
    n_pool_b = len(adam_xb_all)
    print_every = max(1, adam_steps // 5)

    for step in range(1, adam_steps + 1):
        optimizer.zero_grad()

        idx_f = torch.randint(0, n_pool_f, (adam_batch_f,), device=device)
        idx_b = torch.randint(0, n_pool_b, (adam_batch_b,), device=device)
        batch_pts = {
            "x_f": adam_xf_all[idx_f],
            "y_f": adam_yf_all[idx_f],
            "t_f": sample_batch_time_torch(adam_batch_f, device),
            "x_b": adam_xb_all[idx_b],
            "y_b": adam_yb_all[idx_b],
            "t_b": sample_batch_time_torch(adam_batch_b, device),
            "nx_b": adam_nxb_all[idx_b],
            "ny_b": adam_nyb_all[idx_b],
        }

        loss_pde, loss_bc = physics_losses(model, batch_pts)
        loss = loss_pde + loss_bc
        loss.backward()
        optimizer.step()

        if step % print_every == 0 or step == 1:
            print(
                f"  Adam {step:4d}/{adam_steps} | "
                f"PDE: {loss_pde.item():.3e} | BC: {loss_bc.item():.3e}"
            )

    train_before = eval_losses_float(model, lbfgs_pts)
    val_before = eval_losses_float(model, val_pts)

    ckpt_dir = Path("pinn/checkpoints_v2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"day2_v2_seed{seed}_adam.pt")

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=lbfgs_iters,
        history_size=50,
        line_search_fn="strong_wolfe",
    )
    model.train()

    def closure() -> torch.Tensor:
        lbfgs.zero_grad()
        loss_pde, loss_bc = physics_losses(model, lbfgs_pts)
        loss = loss_pde + loss_bc
        loss.backward()
        return loss

    lbfgs.step(closure)

    train_after = eval_losses_float(model, lbfgs_pts)
    val_after = eval_losses_float(model, val_pts)
    elapsed = time.perf_counter() - t0_wall

    torch.save(model.state_dict(), ckpt_dir / f"day2_v2_seed{seed}_lbfgs.pt")
    np.savez(
        ckpt_dir / f"day2_v2_seed{seed}_losses.npz",
        train_before=np.array(train_before),
        train_after=np.array(train_after),
        val_before=np.array(val_before),
        val_after=np.array(val_after),
        elapsed_s=np.float64(elapsed),
    )

    print(
        f"  Before L-BFGS -> Train(PDE={train_before[0]:.3e}, BC={train_before[1]:.3e}) | "
        f"Val(PDE={val_before[0]:.3e}, BC={val_before[1]:.3e})"
    )
    print(
        f"  After L-BFGS  -> Train(PDE={train_after[0]:.3e}, BC={train_after[1]:.3e}) | "
        f"Val(PDE={val_after[0]:.3e}, BC={val_after[1]:.3e})"
    )
    print(f"  Seed {seed} finished in {elapsed:.1f}s (saved to {ckpt_dir})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Day 2 V2 2D airfoil heat PINN.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test run.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ref = np.load("data/reference/fem_naca2412.npz")
    mesh_points = ref["points"]
    mesh_tris = ref["triangles"]

    # Keep validation set identical to V1 for fair comparison
    val_pts = make_spacetime_set(
        mesh_points,
        mesh_tris,
        n_uniform=500 if args.quick else 3000,
        n_surface=250 if args.quick else 1500,
        n_boundary=200 if args.quick else 800,
        seed=9000,
        device=device,
    )

    for seed in args.seeds:
        train_seed_v2(seed, mesh_points, mesh_tris, val_pts, device, quick=args.quick)


if __name__ == "__main__":
    main()
