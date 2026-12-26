"""Diagnose training vs validation losses before and after L-BFGS for seeds 0, 1, 2."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pinn.day1_heat1d import BI, FO, LR, STEPS, HeatPINN, g_gas, grad
from pinn.day1_seeds import compute_physics_losses, make_fixed_validation_points


def print_loss_block(label: str, losses: tuple[float, float, float]) -> None:
    """Print PDE, left BC, right BC, and total loss."""
    loss_pde, loss_bc0, loss_bc1 = losses
    total = loss_pde + loss_bc0 + loss_bc1
    print(
        f"  {label:<10} | Total: {total:.4e} | PDE: {loss_pde:.4e} | "
        f"Left BC: {loss_bc0:.4e} | Right BC: {loss_bc1:.4e}"
    )


def diagnose_seed(
    seed: int,
    val_points: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> None:
    """Train one seed with Adam then L-BFGS and print train/val losses before and after."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = HeatPINN(width=32, depth=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    n_f = 2000
    n_b = 256

    model.train()
    for _ in range(1, STEPS + 1):
        optimizer.zero_grad()

        x_f = torch.rand(n_f, 1, device=device, requires_grad=True)
        t_f = torch.rand(n_f, 1, device=device, requires_grad=True)
        theta_f = model(x_f, t_f)
        theta_t = grad(theta_f, t_f)
        theta_x = grad(theta_f, x_f)
        theta_xx = grad(theta_x, x_f)
        loss_pde = torch.mean((theta_t - FO * theta_xx) ** 2)

        x_0 = torch.zeros(n_b, 1, device=device, requires_grad=True)
        t_0 = torch.rand(n_b, 1, device=device)
        theta_0 = model(x_0, t_0)
        theta_0_x = grad(theta_0, x_0)
        loss_bc0 = torch.mean((-theta_0_x + BI * (theta_0 - g_gas(t_0))) ** 2)

        x_1 = torch.ones(n_b, 1, device=device, requires_grad=True)
        t_1 = torch.rand(n_b, 1, device=device)
        theta_1 = model(x_1, t_1)
        theta_1_x = grad(theta_1, x_1)
        loss_bc1 = torch.mean(theta_1_x**2)

        loss = loss_pde + loss_bc0 + loss_bc1
        loss.backward()
        optimizer.step()

    # Fixed L-BFGS training batch drawn from this seed's RNG
    x_f_lbfgs = torch.rand(n_f, 1, device=device, requires_grad=True)
    t_f_lbfgs = torch.rand(n_f, 1, device=device, requires_grad=True)
    x_0_lbfgs = torch.zeros(n_b, 1, device=device, requires_grad=True)
    t_0_lbfgs = torch.rand(n_b, 1, device=device)
    x_1_lbfgs = torch.ones(n_b, 1, device=device, requires_grad=True)
    t_1_lbfgs = torch.rand(n_b, 1, device=device)

    train_points = (x_f_lbfgs, t_f_lbfgs, t_0_lbfgs, t_1_lbfgs)

    before_train = compute_physics_losses(model, *train_points)
    before_val = compute_physics_losses(model, *val_points)

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=500,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    model.train()

    def closure() -> torch.Tensor:
        lbfgs.zero_grad()
        theta_f = model(x_f_lbfgs, t_f_lbfgs)
        theta_t = grad(theta_f, t_f_lbfgs)
        theta_x = grad(theta_f, x_f_lbfgs)
        theta_xx = grad(theta_x, x_f_lbfgs)
        loss_pde = torch.mean((theta_t - FO * theta_xx) ** 2)

        theta_0 = model(x_0_lbfgs, t_0_lbfgs)
        theta_0_x = grad(theta_0, x_0_lbfgs)
        loss_bc0 = torch.mean((-theta_0_x + BI * (theta_0 - g_gas(t_0_lbfgs))) ** 2)

        theta_1 = model(x_1_lbfgs, t_1_lbfgs)
        theta_1_x = grad(theta_1, x_1_lbfgs)
        loss_bc1 = torch.mean(theta_1_x**2)

        loss = loss_pde + loss_bc0 + loss_bc1
        loss.backward()
        return loss

    lbfgs.step(closure)

    after_train = compute_physics_losses(model, *train_points)
    after_val = compute_physics_losses(model, *val_points)

    print(f"\n=== Seed {seed} ===")
    print("Before L-BFGS (after Adam):")
    print_loss_block("Train", before_train)
    print_loss_block("Validation", before_val)
    print("After L-BFGS:")
    print_loss_block("Train", after_train)
    print_loss_block("Validation", after_val)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"Using device: {device}")

    val_points = make_fixed_validation_points(device)
    for seed in [0, 1, 2]:
        diagnose_seed(seed, val_points, device)


if __name__ == "__main__":
    main()
