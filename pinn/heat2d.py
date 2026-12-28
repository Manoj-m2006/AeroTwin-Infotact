"""2D transient heat-transfer PINN on NACA 0012 airfoil validated against FEM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.metrics import compute_regression_metrics
from geometry.airfoil2d import generate_naca0012_boundary, sample_airfoil_interior
from reference.heat2d_fem import solve_heat2d_fem


class Heat2DPINN(nn.Module):
    """MLP for 2D transient heat conduction with hard initial condition theta(x, y, 0) = 0."""

    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(3, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_norm: torch.Tensor, y_norm: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # Scale y_norm (~[-0.06, 0.06]) to ~[-1, 1] for isotropic MLP conditioning;
        # autograd propagates exact derivatives back to x_norm, y_norm, tau.
        xyt = torch.cat([x_norm, y_norm / 0.06, tau], dim=1)
        return tau * self.net(xyt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute first derivative d(outputs)/d(inputs)."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def compute_2d_physics_loss(
    model: Heat2DPINN,
    x_f: torch.Tensor,
    y_f: torch.Tensor,
    tau_f: torch.Tensor,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    tau_b: torch.Tensor,
    nx_b: torch.Tensor,
    ny_b: torch.Tensor,
    fo_2d: float,
    bi_2d: float,
    tau_ramp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2D PDE residual loss and convective Robin BC loss."""
    theta_f = model(x_f, y_f, tau_f)
    theta_tau = grad(theta_f, tau_f)
    theta_x = grad(theta_f, x_f)
    theta_y = grad(theta_f, y_f)
    theta_xx = grad(theta_x, x_f)
    theta_yy = grad(theta_y, y_f)

    res_pde = theta_tau - fo_2d * (theta_xx + theta_yy)
    loss_pde = torch.mean(res_pde**2)

    theta_b = model(x_b, y_b, tau_b)
    theta_bx = grad(theta_b, x_b)
    theta_by = grad(theta_b, y_b)
    dtheta_dn = theta_bx * nx_b + theta_by * ny_b
    g_tau = torch.clamp(tau_b / tau_ramp, max=1.0)
    res_bc = dtheta_dn + bi_2d * (theta_b - g_tau)
    loss_bc = torch.mean(res_bc**2)

    return loss_pde + loss_bc, loss_pde, loss_bc


def evaluate_heat2d(
    model: Heat2DPINN,
    fem_ref: dict[str, np.ndarray],
    chord: float,
    t0_c: float,
    t_gas_max_c: float,
    t_max_s: float,
    eval_times_s: list[float],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Evaluate 2D PINN in Celsius against FEM nodal temperatures."""
    model.eval()
    nodes_xy = fem_ref["nodes_xy"]
    times_s = fem_ref["times_s"]
    temp_c = fem_ref["temp_c"]

    x_norm = torch.tensor(nodes_xy[:, 0] / chord, dtype=torch.float32, device=device).unsqueeze(1)
    y_norm = torch.tensor(nodes_xy[:, 1] / chord, dtype=torch.float32, device=device).unsqueeze(1)

    metrics: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for t_val in eval_times_s:
            idx = int(np.argmin(np.abs(times_s - t_val)))
            tau_val = float(times_s[idx] / t_max_s)
            tau_tensor = torch.full_like(x_norm, tau_val)
            theta_pred = model(x_norm, y_norm, tau_tensor).cpu().numpy().squeeze()
            temp_pred_c = t0_c + (t_gas_max_c - t0_c) * theta_pred
            metrics[f"{t_val:.1f}s"] = compute_regression_metrics(temp_pred_c, temp_c[idx])

    return metrics


def train_heat2d(cfg: dict[str, Any], save_artifacts: bool = True) -> dict[str, Any]:
    """Train 2D NACA 0012 PINN and validate against FEM reference."""
    seed = int(cfg["training"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    chord = float(cfg["geometry"]["chord_m"])
    k = float(cfg["material"]["k_w_mk"])
    rho = float(cfg["material"]["rho_kg_m3"])
    cp = float(cfg["material"]["cp_j_kgk"])
    alpha = k / (rho * cp)

    h = float(cfg["physics"]["h_w_m2k"])
    t0_c = float(cfg["physics"]["t0_c"])
    t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
    t_ramp_s = float(cfg["physics"]["t_ramp_s"])
    t_max_s = float(cfg["physics"]["t_max_s"])
    eval_times_s = [float(v) for v in cfg["physics"]["eval_times_s"]]

    fo_2d = alpha * t_max_s / (chord**2)
    bi_2d = h * chord / k
    tau_ramp = t_ramp_s / t_max_s

    # Independent FEM reference
    fem_ref = solve_heat2d_fem(
        chord=chord,
        mesh_size=float(cfg["fem_reference"]["mesh_size_m"]),
        k=k,
        rho=rho,
        cp=cp,
        h=h,
        t0_c=t0_c,
        t_gas_max_c=t_gas_max_c,
        t_ramp_s=t_ramp_s,
        t_max_s=t_max_s,
        nt=int(cfg["fem_reference"]["nt"]),
    )

    # Geometry sampling pools (normalized by chord)
    boundary, normals = generate_naca0012_boundary(chord=chord, n_per_surface=300)
    interior = sample_airfoil_interior(boundary, n_points=8000, seed=seed)

    int_x_pool = torch.tensor(interior[:, 0] / chord, dtype=torch.float32, device=device).unsqueeze(1)
    int_y_pool = torch.tensor(interior[:, 1] / chord, dtype=torch.float32, device=device).unsqueeze(1)
    bnd_x_pool = torch.tensor(boundary[:, 0] / chord, dtype=torch.float32, device=device).unsqueeze(1)
    bnd_y_pool = torch.tensor(boundary[:, 1] / chord, dtype=torch.float32, device=device).unsqueeze(1)
    bnd_nx_pool = torch.tensor(normals[:, 0], dtype=torch.float32, device=device).unsqueeze(1)
    bnd_ny_pool = torch.tensor(normals[:, 1], dtype=torch.float32, device=device).unsqueeze(1)

    model = Heat2DPINN(
        width=int(cfg["model"]["width"]),
        depth=int(cfg["model"]["depth"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["lr"]))

    adam_steps = int(cfg["training"]["adam_steps"])
    n_f = int(cfg["training"]["n_f"])
    n_b = int(cfg["training"]["n_b"])
    loss_history: list[float] = []

    model.train()
    for _ in range(adam_steps):
        optimizer.zero_grad()
        idx_f = torch.randint(0, len(int_x_pool), (n_f,), device=device)
        idx_b = torch.randint(0, len(bnd_x_pool), (n_b,), device=device)

        x_f = int_x_pool[idx_f].clone().detach().requires_grad_(True)
        y_f = int_y_pool[idx_f].clone().detach().requires_grad_(True)
        tau_f = torch.rand(n_f, 1, device=device, requires_grad=True)

        x_b = bnd_x_pool[idx_b].clone().detach().requires_grad_(True)
        y_b = bnd_y_pool[idx_b].clone().detach().requires_grad_(True)
        tau_b = torch.rand(n_b, 1, device=device)
        nx_b = bnd_nx_pool[idx_b]
        ny_b = bnd_ny_pool[idx_b]

        loss, _, _ = compute_2d_physics_loss(
            model, x_f, y_f, tau_f, x_b, y_b, tau_b, nx_b, ny_b,
            fo_2d=fo_2d, bi_2d=bi_2d, tau_ramp=tau_ramp,
        )
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    lbfgs_max_iter = int(cfg["training"]["lbfgs_max_iter"])
    if lbfgs_max_iter > 0:
        x_f_lb = int_x_pool.clone().detach().requires_grad_(True)
        y_f_lb = int_y_pool.clone().detach().requires_grad_(True)
        tau_f_lb = torch.rand(len(int_x_pool), 1, device=device, requires_grad=True)
        x_b_lb = bnd_x_pool.clone().detach().requires_grad_(True)
        y_b_lb = bnd_y_pool.clone().detach().requires_grad_(True)
        tau_b_lb = torch.rand(len(bnd_x_pool), 1, device=device)

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_val, _, _ = compute_2d_physics_loss(
                model, x_f_lb, y_f_lb, tau_f_lb,
                x_b_lb, y_b_lb, tau_b_lb, bnd_nx_pool, bnd_ny_pool,
                fo_2d=fo_2d, bi_2d=bi_2d, tau_ramp=tau_ramp,
            )
            loss_val.backward()
            return loss_val

        final_lb = lbfgs.step(closure)
        if final_lb is not None:
            loss_history.append(float(final_lb.item()))

    metrics = evaluate_heat2d(
        model, fem_ref, chord, t0_c, t_gas_max_c, t_max_s, eval_times_s, device
    )

    if save_artifacts:
        ckpt_dir = ROOT_DIR / "data" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": seed,
                "config": cfg,
                "model_state_dict": model.state_dict(),
                "metrics": metrics,
            },
            ckpt_dir / f"heat2d_seed{seed}.pt",
        )

        ref_dir = ROOT_DIR / "data" / "reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        with (ref_dir / "heat2d_metrics.json").open("w", encoding="utf-8") as f:
            json.dump({"device": str(device), "fo_2d": fo_2d, "bi_2d": bi_2d, "metrics": metrics}, f, indent=2)

        # Contour comparison plot at t = t_max_s
        nodes_xy = fem_ref["nodes_xy"]
        tris = fem_ref["triangles"]
        triang = mtri.Triangulation(nodes_xy[:, 0] * 1000.0, nodes_xy[:, 1] * 1000.0, tris)

        model.eval()
        with torch.no_grad():
            x_n = torch.tensor(nodes_xy[:, 0] / chord, dtype=torch.float32, device=device).unsqueeze(1)
            y_n = torch.tensor(nodes_xy[:, 1] / chord, dtype=torch.float32, device=device).unsqueeze(1)
            tau_one = torch.ones_like(x_n)
            pred_c = t0_c + (t_gas_max_c - t0_c) * model(x_n, y_n, tau_one).cpu().numpy().squeeze()

        ref_c = fem_ref["temp_c"][-1]
        err_c = np.abs(pred_c - ref_c)

        fig, axes = plt.subplots(3, 1, figsize=(10, 8.5))
        c1 = axes[0].tricontourf(triang, ref_c, levels=24, cmap="inferno")
        plt.colorbar(c1, ax=axes[0], label="T [°C]")
        axes[0].set_title(f"2D FEM Reference Temperature at t = {t_max_s:.0f} s")
        axes[0].set_aspect("equal")

        c2 = axes[1].tricontourf(triang, pred_c, levels=24, cmap="inferno")
        plt.colorbar(c2, ax=axes[1], label="T [°C]")
        axes[1].set_title(f"2D PINN Prediction at t = {t_max_s:.0f} s (Rel L2: {metrics[f'{t_max_s:.1f}s']['rel_l2_pct']:.2f}%)")
        axes[1].set_aspect("equal")

        c3 = axes[2].tricontourf(triang, err_c, levels=24, cmap="viridis")
        plt.colorbar(c3, ax=axes[2], label="|T_PINN - T_FEM| [°C]")
        axes[2].set_title(f"Pointwise Absolute Error (MAE: {metrics[f'{t_max_s:.1f}s']['mae']:.2f} °C)")
        axes[2].set_xlabel("x [mm]")
        axes[2].set_aspect("equal")

        for ax in axes:
            ax.set_ylabel("y [mm]")

        plt.tight_layout()
        plt.savefig(ref_dir / "heat2d_validation.png", dpi=150)
        plt.close()

    return {"model": model, "metrics": metrics, "loss_history": loss_history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and validate 2D NACA 0012 Heat PINN.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "heat2d.yaml")
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out = train_heat2d(config, save_artifacts=True)
    for t_key, m in out["metrics"].items():
        print(f"t={t_key} -> Rel L2: {m['rel_l2_pct']:.4f}% | MAE: {m['mae']:.2f} C | RMSE: {m['rmse']:.2f} C")
