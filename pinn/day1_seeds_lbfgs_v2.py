"""Day 1 multi-seed V2: Adam + L-BFGS with 5x PDE collocation points in L-BFGS."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pinn.day1_heat1d import BI, FO, LR, STEPS, HeatPINN, g_gas, grad, solve_fd
from pinn.day1_seeds_lbfgs import (
    EVAL_TIMES,
    compute_physics_losses,
    evaluate_l2_errors,
    make_fixed_validation_points,
    predict_at_t1,
)


def print_loss_row(label: str, losses: tuple[float, float, float]) -> None:
    """Print total, PDE, left BC, and right BC losses."""
    loss_pde, loss_bc0, loss_bc1 = losses
    total = loss_pde + loss_bc0 + loss_bc1
    print(
        f"  {label:<18} | Total: {total:.4e} | PDE: {loss_pde:.4e} | "
        f"Left BC: {loss_bc0:.4e} | Right BC: {loss_bc1:.4e}"
    )


def train_seed_v2(
    seed: int,
    x_fd: np.ndarray,
    t_fd: np.ndarray,
    theta_fd: np.ndarray,
    val_points: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> dict:
    """Run Adam (unchanged) followed by L-BFGS with 5x PDE collocation points."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = HeatPINN(width=32, depth=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    n_f = 2000
    n_b = 256
    n_f_lbfgs = 5 * n_f  # 10,000 PDE collocation points for L-BFGS

    # Stage 1: Adam (unchanged from V1)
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

    # Fixed L-BFGS batch: 5x PDE points, unchanged boundary counts
    x_f_lbfgs = torch.rand(n_f_lbfgs, 1, device=device, requires_grad=True)
    t_f_lbfgs = torch.rand(n_f_lbfgs, 1, device=device, requires_grad=True)
    x_0_lbfgs = torch.zeros(n_b, 1, device=device, requires_grad=True)
    t_0_lbfgs = torch.rand(n_b, 1, device=device)
    x_1_lbfgs = torch.ones(n_b, 1, device=device, requires_grad=True)
    t_1_lbfgs = torch.rand(n_b, 1, device=device)
    lbfgs_train_points = (x_f_lbfgs, t_f_lbfgs, t_0_lbfgs, t_1_lbfgs)

    adam_errors = evaluate_l2_errors(model, x_fd, t_fd, theta_fd, device)
    adam_train_losses = compute_physics_losses(model, *lbfgs_train_points)
    adam_val_losses = compute_physics_losses(model, *val_points)
    adam_t1_pred = predict_at_t1(model, x_fd, device)

    # Stage 2: L-BFGS (unchanged optimizer settings, fixed training points)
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

    lbfgs_errors = evaluate_l2_errors(model, x_fd, t_fd, theta_fd, device)
    lbfgs_train_losses = compute_physics_losses(model, *lbfgs_train_points)
    lbfgs_val_losses = compute_physics_losses(model, *val_points)
    lbfgs_t1_pred = predict_at_t1(model, x_fd, device)

    return {
        "seed": seed,
        "adam_errors": adam_errors,
        "lbfgs_errors": lbfgs_errors,
        "adam_train_losses": adam_train_losses,
        "lbfgs_train_losses": lbfgs_train_losses,
        "adam_val_losses": adam_val_losses,
        "lbfgs_val_losses": lbfgs_val_losses,
        "adam_t1_pred": adam_t1_pred,
        "lbfgs_t1_pred": lbfgs_t1_pred,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_tag = "cuda" if device.type == "cuda" else "cpu"
    if device.type == "cuda":
        print(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"Using device: {device}")

    x_fd, t_fd, theta_fd = solve_fd()
    val_points = make_fixed_validation_points(device)

    seeds = [0, 1, 2]
    results = []

    for seed in seeds:
        print(f"\n=== Seed {seed} (V2: n_f_lbfgs = 10000) ===")
        res = train_seed_v2(seed, x_fd, t_fd, theta_fd, val_points, device)
        results.append(res)

        print("Relative L2 errors (%):")
        print("  t     | Before L-BFGS (Adam) | After L-BFGS")
        for t_val in EVAL_TIMES:
            print(
                f"  {t_val:4.1f}  | {res['adam_errors'][t_val]:19.4f}% | "
                f"{res['lbfgs_errors'][t_val]:11.4f}%"
            )

        print("Physics losses:")
        print_loss_row("Train Before", res["adam_train_losses"])
        print_loss_row("Train After", res["lbfgs_train_losses"])
        print_loss_row("Val Before", res["adam_val_losses"])
        print_loss_row("Val After", res["lbfgs_val_losses"])

    adam_t1 = np.array([r["adam_errors"][1.0] for r in results])
    lbfgs_t1 = np.array([r["lbfgs_errors"][1.0] for r in results])
    print("\n=== V2 Summary at t = 1.0 (target < 2.0000%) ===")
    print(
        f"Before L-BFGS (Adam) -> Mean: {adam_t1.mean():.4f}% | "
        f"Min: {adam_t1.min():.4f}% | Max: {adam_t1.max():.4f}%"
    )
    print(
        f"After L-BFGS         -> Mean: {lbfgs_t1.mean():.4f}% | "
        f"Min: {lbfgs_t1.min():.4f}% | Max: {lbfgs_t1.max():.4f}%"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, res in zip(axes, results):
        ax.plot(x_fd, theta_fd[-1], "k-", lw=2, label="FD reference")
        ax.plot(
            x_fd,
            res["adam_t1_pred"],
            "--",
            label=f"Adam ({res['adam_errors'][1.0]:.2f}%)",
        )
        ax.plot(
            x_fd,
            res["lbfgs_t1_pred"],
            ":",
            lw=2,
            label=f"Adam+L-BFGS V2 ({res['lbfgs_errors'][1.0]:.2f}%)",
        )
        ax.set_title(f"Seed {res['seed']} at t=1.0 ({device_tag})")
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("theta(x, 1.0)")
    plt.tight_layout()
    plot_name = f"day1_lbfgs_v2_{device_tag}.png"
    plt.savefig(plot_name, dpi=150)
    plt.close()
    print(f"\nSaved plot to {plot_name}")


if __name__ == "__main__":
    main()
