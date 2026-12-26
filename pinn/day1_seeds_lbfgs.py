"""Day 1 multi-seed experiment: Adam vs Adam + L-BFGS with fixed validation."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pinn.day1_heat1d import BI, FO, LR, STEPS, HeatPINN, g_gas, grad, solve_fd

EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]


def make_fixed_validation_points(
    device: torch.device, n_x: int = 50, n_t: int = 50, n_b: int = 200
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create deterministic fixed validation points on the target device."""
    xs = torch.linspace(0.0, 1.0, n_x, device=device)
    ts = torch.linspace(0.0, 1.0, n_t, device=device)
    grid_x, grid_t = torch.meshgrid(xs, ts, indexing="ij")
    x_val_f = grid_x.reshape(-1, 1)
    t_val_f = grid_t.reshape(-1, 1)
    t_val_0 = torch.linspace(0.0, 1.0, n_b, device=device).unsqueeze(1)
    t_val_1 = torch.linspace(0.0, 1.0, n_b, device=device).unsqueeze(1)
    return x_val_f, t_val_f, t_val_0, t_val_1


def compute_physics_losses(
    model: HeatPINN,
    x_f: torch.Tensor,
    t_f: torch.Tensor,
    t_0: torch.Tensor,
    t_1: torch.Tensor,
) -> tuple[float, float, float]:
    """Evaluate PDE, left BC, and right BC losses on fixed validation points."""
    model.eval()
    device = x_f.device

    xf = x_f.clone().detach().requires_grad_(True)
    tf = t_f.clone().detach().requires_grad_(True)
    theta_f = model(xf, tf)
    theta_t = grad(theta_f, tf)
    theta_x = grad(theta_f, xf)
    theta_xx = grad(theta_x, xf)
    loss_pde = torch.mean((theta_t - FO * theta_xx) ** 2)

    x0 = torch.zeros_like(t_0, device=device, requires_grad=True)
    t0 = t_0.clone().detach()
    theta_0 = model(x0, t0)
    theta_0_x = grad(theta_0, x0)
    loss_bc0 = torch.mean((-theta_0_x + BI * (theta_0 - g_gas(t0))) ** 2)

    x1 = torch.ones_like(t_1, device=device, requires_grad=True)
    t1 = t_1.clone().detach()
    theta_1 = model(x1, t1)
    theta_1_x = grad(theta_1, x1)
    loss_bc1 = torch.mean(theta_1_x**2)

    return float(loss_pde.item()), float(loss_bc0.item()), float(loss_bc1.item())


def evaluate_l2_errors(
    model: HeatPINN,
    x_fd: np.ndarray,
    t_fd: np.ndarray,
    theta_fd: np.ndarray,
    device: torch.device,
) -> dict[float, float]:
    """Compute relative L2 error (%) against FD reference at EVAL_TIMES."""
    model.eval()
    errors: dict[float, float] = {}
    x_eval = torch.tensor(x_fd, dtype=torch.float32, device=device).unsqueeze(1)

    with torch.no_grad():
        for t_val in EVAL_TIMES:
            idx = int(round(t_val * (len(t_fd) - 1)))
            t_tensor = torch.full_like(x_eval, t_val)
            theta_pinn = model(x_eval, t_tensor).cpu().numpy().squeeze()
            theta_ref = theta_fd[idx]
            rel_l2 = np.linalg.norm(theta_pinn - theta_ref) / np.linalg.norm(theta_ref)
            errors[t_val] = float(rel_l2 * 100.0)

    return errors


def predict_at_t1(model: HeatPINN, x_fd: np.ndarray, device: torch.device) -> np.ndarray:
    """Return PINN prediction at t = 1.0."""
    model.eval()
    with torch.no_grad():
        x_eval = torch.tensor(x_fd, dtype=torch.float32, device=device).unsqueeze(1)
        t_one = torch.ones_like(x_eval)
        return model(x_eval, t_one).cpu().numpy().squeeze()


def train_seed(
    seed: int,
    x_fd: np.ndarray,
    t_fd: np.ndarray,
    theta_fd: np.ndarray,
    val_points: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> dict:
    """Run Adam followed by L-BFGS for a single seed and report metrics."""
    # Set seed once at the start of this independent seed run
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = HeatPINN(width=32, depth=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    n_f = 2000
    n_b = 256

    # Stage 1: Adam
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

    adam_errors = evaluate_l2_errors(model, x_fd, t_fd, theta_fd, device)
    adam_losses = compute_physics_losses(model, *val_points)
    adam_t1_pred = predict_at_t1(model, x_fd, device)

    # Stage 2: L-BFGS on a fixed training batch drawn from this seed's RNG
    x_f_lbfgs = torch.rand(n_f, 1, device=device, requires_grad=True)
    t_f_lbfgs = torch.rand(n_f, 1, device=device, requires_grad=True)
    x_0_lbfgs = torch.zeros(n_b, 1, device=device, requires_grad=True)
    t_0_lbfgs = torch.rand(n_b, 1, device=device)
    x_1_lbfgs = torch.ones(n_b, 1, device=device, requires_grad=True)
    t_1_lbfgs = torch.rand(n_b, 1, device=device)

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
    lbfgs_losses = compute_physics_losses(model, *val_points)
    lbfgs_t1_pred = predict_at_t1(model, x_fd, device)

    return {
        "seed": seed,
        "adam_errors": adam_errors,
        "lbfgs_errors": lbfgs_errors,
        "adam_losses": adam_losses,
        "lbfgs_losses": lbfgs_losses,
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
        print(f"\n=== Seed {seed} ===")
        res = train_seed(seed, x_fd, t_fd, theta_fd, val_points, device)
        results.append(res)

        print("Relative L2 errors (%):")
        print("  t     | Before L-BFGS (Adam) | After L-BFGS")
        for t_val in EVAL_TIMES:
            print(
                f"  {t_val:4.1f}  | {res['adam_errors'][t_val]:19.4f}% | "
                f"{res['lbfgs_errors'][t_val]:11.4f}%"
            )

        ap, ab0, ab1 = res["adam_losses"]
        lp, lb0, lb1 = res["lbfgs_losses"]
        print("Fixed-validation physics losses:")
        print(f"  PDE loss      | Before: {ap:.4e} | After: {lp:.4e}")
        print(f"  Left BC loss  | Before: {ab0:.4e} | After: {lb0:.4e}")
        print(f"  Right BC loss | Before: {ab1:.4e} | After: {lb1:.4e}")

    adam_t1 = np.array([r["adam_errors"][1.0] for r in results])
    lbfgs_t1 = np.array([r["lbfgs_errors"][1.0] for r in results])
    print("\n=== Summary at t = 1.0 (target < 2.0000%) ===")
    print(
        f"Before L-BFGS (Adam) -> Mean: {adam_t1.mean():.4f}% | "
        f"Min: {adam_t1.min():.4f}% | Max: {adam_t1.max():.4f}%"
    )
    print(
        f"After L-BFGS         -> Mean: {lbfgs_t1.mean():.4f}% | "
        f"Min: {lbfgs_t1.min():.4f}% | Max: {lbfgs_t1.max():.4f}%"
    )

    # Save device-specific plot without overwriting day1.png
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
            label=f"Adam+L-BFGS ({res['lbfgs_errors'][1.0]:.2f}%)",
        )
        ax.set_title(f"Seed {res['seed']} at t=1.0 ({device_tag})")
        ax.set_xlabel("x")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("theta(x, 1.0)")
    plt.tight_layout()
    plot_name = f"day1_lbfgs_{device_tag}.png"
    plt.savefig(plot_name, dpi=150)
    plt.close()
    print(f"\nSaved plot to {plot_name}")


if __name__ == "__main__":
    main()
