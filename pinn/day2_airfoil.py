"""Phase 3: 2D transient heat PINN on NACA 2412 (Adam + L-BFGS)."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.sampling import sample_airfoil_points

FO = 0.0163
BI = 2.5


def g_gas(t: torch.Tensor) -> torch.Tensor:
    """Scaled gas temperature ramp g(t) = min(t / 0.1, 1)."""
    return torch.clamp(t / 0.1, max=1.0)


class AirfoilHeatPINN(nn.Module):
    """Tanh MLP with hard initial condition theta(x, y, t) = t * net(x, y, t)."""

    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        xyt = torch.cat([x, y, t], dim=1)
        return t * self.net(xyt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute d(outputs)/d(inputs) retaining graph for higher-order derivatives."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def make_spacetime_set(
    mesh_points: np.ndarray,
    mesh_tris: np.ndarray,
    n_uniform: int,
    n_surface: int,
    n_boundary: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Sample spatial points and pair with uniform t in [0, 1]."""
    spatial = sample_airfoil_points(
        mesh_points,
        mesh_tris,
        n_interior_uniform=n_uniform,
        n_interior_surface=n_surface,
        n_boundary=n_boundary,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 500)
    t_int = rng.random((len(spatial["interior"]), 1))
    t_bnd = rng.random((len(spatial["boundary"]), 1))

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


def physics_losses(
    model: AirfoilHeatPINN, pts: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute PDE and boundary MSE losses on a spacetime point dict."""
    xf = pts["x_f"].detach().requires_grad_(True)
    yf = pts["y_f"].detach().requires_grad_(True)
    tf = pts["t_f"].detach().requires_grad_(True)

    theta_f = model(xf, yf, tf)
    theta_t = grad(theta_f, tf)
    theta_x = grad(theta_f, xf)
    theta_y = grad(theta_f, yf)
    theta_xx = grad(theta_x, xf)
    theta_yy = grad(theta_y, yf)
    res_pde = theta_t - FO * (theta_xx + theta_yy)
    loss_pde = torch.mean(res_pde**2)

    xb = pts["x_b"].detach().requires_grad_(True)
    yb = pts["y_b"].detach().requires_grad_(True)
    tb = pts["t_b"].detach()
    theta_b = model(xb, yb, tb)
    theta_bx = grad(theta_b, xb)
    theta_by = grad(theta_b, yb)
    dtheta_dn = theta_bx * pts["nx_b"] + theta_by * pts["ny_b"]
    res_bc = dtheta_dn + BI * (theta_b - g_gas(tb))
    loss_bc = torch.mean(res_bc**2)

    return loss_pde, loss_bc


def eval_losses_float(
    model: AirfoilHeatPINN, pts: dict[str, torch.Tensor]
) -> tuple[float, float]:
    """Evaluate PDE and BC losses as Python floats."""
    model.eval()
    lp, lb = physics_losses(model, pts)
    return float(lp.item()), float(lb.item())


def train_seed(
    seed: int,
    mesh_points: np.ndarray,
    mesh_tris: np.ndarray,
    val_pts: dict[str, torch.Tensor],
    device: torch.device,
    quick: bool = False,
) -> None:
    """Train 2D airfoil PINN for one seed (Adam -> L-BFGS) and save checkpoints."""
    t0_wall = time.perf_counter()

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    adam_steps = 200 if quick else 5000
    lbfgs_iters = 50 if quick else 500
    adam_batch_f = 512 if quick else 2000
    adam_batch_b = 128 if quick else 400
    n_lbfgs_uni = 1000 if quick else 8000
    n_lbfgs_surf = 500 if quick else 4000
    n_lbfgs_bnd = 300 if quick else 1500

    # Separate spatial pools for Adam and fixed L-BFGS
    adam_pool = sample_airfoil_points(
        mesh_points,
        mesh_tris,
        n_interior_uniform=2000 if quick else 25000,
        n_interior_surface=1000 if quick else 15000,
        n_boundary=500 if quick else 6000,
        seed=1000 + seed,
    )
    adam_xf_all = torch.tensor(adam_pool["interior"][:, 0:1], dtype=torch.float32, device=device)
    adam_yf_all = torch.tensor(adam_pool["interior"][:, 1:2], dtype=torch.float32, device=device)
    adam_xb_all = torch.tensor(adam_pool["boundary"][:, 0:1], dtype=torch.float32, device=device)
    adam_yb_all = torch.tensor(adam_pool["boundary"][:, 1:2], dtype=torch.float32, device=device)
    adam_nxb_all = torch.tensor(adam_pool["normals"][:, 0:1], dtype=torch.float32, device=device)
    adam_nyb_all = torch.tensor(adam_pool["normals"][:, 1:2], dtype=torch.float32, device=device)

    lbfgs_pts = make_spacetime_set(
        mesh_points,
        mesh_tris,
        n_uniform=n_lbfgs_uni,
        n_surface=n_lbfgs_surf,
        n_boundary=n_lbfgs_bnd,
        seed=2000 + seed,
        device=device,
    )

    model = AirfoilHeatPINN(width=64, depth=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\n=== Seed {seed} ({'quick' if quick else 'full'}) ===")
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
            "t_f": torch.rand(adam_batch_f, 1, device=device),
            "x_b": adam_xb_all[idx_b],
            "y_b": adam_yb_all[idx_b],
            "t_b": torch.rand(adam_batch_b, 1, device=device),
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

    ckpt_dir = Path("pinn/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"day2_seed{seed}_adam.pt")

    # Stage 2: L-BFGS on fixed lbfgs_pts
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

    torch.save(model.state_dict(), ckpt_dir / f"day2_seed{seed}_lbfgs.pt")
    np.savez(
        ckpt_dir / f"day2_seed{seed}_losses.npz",
        train_before=np.array(train_before),
        train_after=np.array(train_after),
        val_before=np.array(val_before),
        val_after=np.array(val_after),
        elapsed_s=np.float64(elapsed),
    )

    print(f"  Before L-BFGS -> Train(PDE={train_before[0]:.3e}, BC={train_before[1]:.3e}) | "
          f"Val(PDE={val_before[0]:.3e}, BC={val_before[1]:.3e})")
    print(f"  After L-BFGS  -> Train(PDE={train_after[0]:.3e}, BC={train_after[1]:.3e}) | "
          f"Val(PDE={val_after[0]:.3e}, BC={val_after[1]:.3e})")
    print(f"  Seed {seed} finished in {elapsed:.1f}s (saved to {ckpt_dir})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Day 2 2D airfoil heat PINN.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test run.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ref = np.load("data/reference/fem_naca2412.npz")
    mesh_points = ref["points"]
    mesh_tris = ref["triangles"]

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
        train_seed(seed, mesh_points, mesh_tris, val_pts, device, quick=args.quick)


if __name__ == "__main__":
    main()
