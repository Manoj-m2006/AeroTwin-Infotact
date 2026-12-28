"""Modular 1D transient heat-transfer PINN with Adam + L-BFGS and checkpointing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.metrics import compute_regression_metrics
from reference.heat1d_fd import solve_heat1d_fd


class Heat1DPINN(nn.Module):
    """MLP with hard initial condition theta(x, t) = t * net(x, t)."""

    def __init__(self, width: int = 32, depth: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        xt = torch.cat([x, t], dim=1)
        return t * self.net(xt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute first derivative d(outputs)/d(inputs) with graph retention."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def g_gas_torch(t: torch.Tensor, t_ramp: float = 0.1) -> torch.Tensor:
    """Ramped dimensionless gas temperature g(t) = min(t / t_ramp, 1.0)."""
    return torch.clamp(t / t_ramp, max=1.0)


def compute_1d_physics_loss(
    model: Heat1DPINN,
    x_f: torch.Tensor,
    t_f: torch.Tensor,
    x_0: torch.Tensor,
    t_0: torch.Tensor,
    x_1: torch.Tensor,
    t_1: torch.Tensor,
    fo: float = 0.1,
    bi: float = 2.5,
    t_ramp: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute total, PDE, left Robin BC, and right Neumann BC MSE losses."""
    theta_f = model(x_f, t_f)
    theta_t = grad(theta_f, t_f)
    theta_x = grad(theta_f, x_f)
    theta_xx = grad(theta_x, x_f)
    loss_pde = torch.mean((theta_t - fo * theta_xx) ** 2)

    theta_0 = model(x_0, t_0)
    theta_0_x = grad(theta_0, x_0)
    loss_bc0 = torch.mean((-theta_0_x + bi * (theta_0 - g_gas_torch(t_0, t_ramp))) ** 2)

    theta_1 = model(x_1, t_1)
    theta_1_x = grad(theta_1, x_1)
    loss_bc1 = torch.mean(theta_1_x**2)

    total = loss_pde + loss_bc0 + loss_bc1
    return total, loss_pde, loss_bc0, loss_bc1


def train_heat1d_seed(
    seed: int,
    cfg: dict[str, Any],
    x_fd: np.ndarray,
    t_fd: np.ndarray,
    theta_fd: np.ndarray,
    device: torch.device,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Train 1D PINN for a given seed using Adam followed by L-BFGS."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    fo = float(cfg["physics"]["fo"])
    bi = float(cfg["physics"]["bi"])
    t_ramp = float(cfg["physics"]["t_ramp"])
    eval_times = [float(v) for v in cfg["physics"]["eval_times"]]

    width = int(cfg["model"]["width"])
    depth = int(cfg["model"]["depth"])
    adam_steps = int(cfg["training"]["adam_steps"])
    lr = float(cfg["training"]["lr"])
    n_f_adam = int(cfg["training"]["n_f_adam"])
    n_f_lbfgs = int(cfg["training"]["n_f_lbfgs"])
    n_b = int(cfg["training"]["n_b"])
    lbfgs_max_iter = int(cfg["training"]["lbfgs_max_iter"])
    lbfgs_history = int(cfg["training"]["lbfgs_history_size"])

    model = Heat1DPINN(width=width, depth=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history: list[float] = []

    model.train()
    for _ in range(adam_steps):
        optimizer.zero_grad()
        x_f = torch.rand(n_f_adam, 1, device=device, requires_grad=True)
        t_f = torch.rand(n_f_adam, 1, device=device, requires_grad=True)
        x_0 = torch.zeros(n_b, 1, device=device, requires_grad=True)
        t_0 = torch.rand(n_b, 1, device=device)
        x_1 = torch.ones(n_b, 1, device=device, requires_grad=True)
        t_1 = torch.rand(n_b, 1, device=device)

        loss, _, _, _ = compute_1d_physics_loss(
            model, x_f, t_f, x_0, t_0, x_1, t_1, fo=fo, bi=bi, t_ramp=t_ramp
        )
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    adam_metrics = evaluate_heat1d(model, x_fd, t_fd, theta_fd, eval_times, device)

    # L-BFGS refinement with fixed collocation batch (5x density by default)
    if lbfgs_max_iter > 0:
        x_f_lb = torch.rand(n_f_lbfgs, 1, device=device, requires_grad=True)
        t_f_lb = torch.rand(n_f_lbfgs, 1, device=device, requires_grad=True)
        x_0_lb = torch.zeros(n_b, 1, device=device, requires_grad=True)
        t_0_lb = torch.rand(n_b, 1, device=device)
        x_1_lb = torch.ones(n_b, 1, device=device, requires_grad=True)
        t_1_lb = torch.rand(n_b, 1, device=device)

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_max_iter,
            history_size=lbfgs_history,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_val, _, _, _ = compute_1d_physics_loss(
                model, x_f_lb, t_f_lb, x_0_lb, t_0_lb, x_1_lb, t_1_lb,
                fo=fo, bi=bi, t_ramp=t_ramp,
            )
            loss_val.backward()
            return loss_val

        final_lbfgs_loss = lbfgs.step(closure)
        if final_lbfgs_loss is not None:
            loss_history.append(float(final_lbfgs_loss.item()))

    lbfgs_metrics = evaluate_heat1d(model, x_fd, t_fd, theta_fd, eval_times, device)

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = checkpoint_dir / f"heat1d_seed{seed}.pt"
        torch.save(
            {
                "seed": seed,
                "config": cfg,
                "model_state_dict": model.state_dict(),
                "adam_metrics": adam_metrics,
                "lbfgs_metrics": lbfgs_metrics,
            },
            ckpt_path,
        )

    return {
        "seed": seed,
        "model": model,
        "loss_history": loss_history,
        "adam_metrics": adam_metrics,
        "lbfgs_metrics": lbfgs_metrics,
    }


def evaluate_heat1d(
    model: Heat1DPINN,
    x_fd: np.ndarray,
    t_fd: np.ndarray,
    theta_fd: np.ndarray,
    eval_times: list[float],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Evaluate PINN against FD reference across eval_times."""
    model.eval()
    x_eval = torch.tensor(x_fd, dtype=torch.float32, device=device).unsqueeze(1)
    results: dict[str, dict[str, float]] = {}

    with torch.no_grad():
        for t_val in eval_times:
            idx = int(round(t_val * (len(t_fd) - 1)))
            t_tensor = torch.full_like(x_eval, t_val)
            pred = model(x_eval, t_tensor).cpu().numpy().squeeze()
            ref = theta_fd[idx]
            results[f"{t_val:.1f}"] = compute_regression_metrics(pred, ref)

    return results


def run_experiment(config_path: Path) -> dict[str, Any]:
    """Run full 1D multi-seed experiment, save checkpoints, metrics, and plots."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_fd, t_fd, theta_fd = solve_heat1d_fd(
        nx=int(cfg["fd_reference"]["nx"]),
        nt=int(cfg["fd_reference"]["nt"]),
        fo=float(cfg["physics"]["fo"]),
        bi=float(cfg["physics"]["bi"]),
        t_ramp=float(cfg["physics"]["t_ramp"]),
    )

    ckpt_dir = ROOT_DIR / "data" / "checkpoints"
    ref_dir = ROOT_DIR / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    seed_outputs = []
    for seed in cfg["training"]["seeds"]:
        out = train_heat1d_seed(
            seed=int(seed),
            cfg=cfg,
            x_fd=x_fd,
            t_fd=t_fd,
            theta_fd=theta_fd,
            device=device,
            checkpoint_dir=ckpt_dir,
        )
        seed_outputs.append(out)

    # Save metrics JSON
    summary = {
        "device": str(device),
        "config": cfg,
        "seeds": [
            {
                "seed": out["seed"],
                "adam_metrics": out["adam_metrics"],
                "lbfgs_metrics": out["lbfgs_metrics"],
            }
            for out in seed_outputs
        ],
    }
    metrics_path = ref_dir / "heat1d_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate validation plot (profiles + pointwise error + loss)
    best_out = min(seed_outputs, key=lambda o: o["lbfgs_metrics"]["1.0"]["rel_l2_pct"])
    best_model: Heat1DPINN = best_out["model"]
    best_model.eval()
    x_eval = torch.tensor(x_fd, dtype=torch.float32, device=device).unsqueeze(1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    eval_times = [float(v) for v in cfg["physics"]["eval_times"]]
    with torch.no_grad():
        for t_val in eval_times:
            idx = int(round(t_val * (len(t_fd) - 1)))
            t_tensor = torch.full_like(x_eval, t_val)
            pred = best_model(x_eval, t_tensor).cpu().numpy().squeeze()
            ref = theta_fd[idx]
            (line,) = axes[0].plot(x_fd, ref, label=f"t={t_val:.1f} FD")
            axes[0].plot(x_fd, pred, "--", color=line.get_color(), label=f"t={t_val:.1f} PINN")
            axes[1].plot(x_fd, np.abs(pred - ref), label=f"t={t_val:.1f}")

    axes[0].set_title(f"1D Heat Profile (Best Seed {best_out['seed']})")
    axes[0].set_xlabel("x*")
    axes[0].set_ylabel("theta(x*, t*)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Pointwise Absolute Error |PINN - FD|")
    axes[1].set_xlabel("x*")
    axes[1].set_ylabel("|theta_PINN - theta_FD|")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].semilogy(best_out["loss_history"])
    axes[2].set_title("Training Loss (Adam + L-BFGS)")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Physics Loss")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = ref_dir / "heat1d_validation.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 1D Heat PINN validation.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "heat1d.yaml")
    args = parser.parse_args()
    result = run_experiment(args.config)
    for s in result["seeds"]:
        t1 = s["lbfgs_metrics"]["1.0"]
        print(
            f"Seed {s['seed']} @ t=1.0 -> Rel L2: {t1['rel_l2_pct']:.4f}% | "
            f"MAE: {t1['mae']:.4e} | RMSE: {t1['rmse']:.4e} | MaxAE: {t1['max_ae']:.4e}"
        )
