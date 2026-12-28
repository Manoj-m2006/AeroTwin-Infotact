"""Inverse thermal PINN: estimate unknown thermal diffusivity alpha from noisy 3D sensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.metrics import compute_regression_metrics
from pinn.heat3d import (
    Heat3DPINN,
    compute_3d_physics_loss,
    sample_surface_triangles,
    sample_tet_interior,
)


def run_inverse_heat3d(
    cfg: dict[str, Any],
    alpha_init: float = 1.6e-6,
    warmup_steps: int = 500,
    steps: int = 2500,
    data_weight: float = 25.0,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Estimate unknown thermal diffusivity alpha from simulated noisy train-split sensors."""
    seed = int(cfg["training"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ref_data = np.load(ROOT_DIR / "data" / "reference" / "case_001.npz")
    sensors_df = pd.read_csv(ROOT_DIR / "data" / "sensors" / "sensors.csv")

    nodes_xyz = ref_data["nodes_xyz"]
    tets = ref_data["tetrahedra"]
    surface_tris = ref_data["surface_tris"]
    surface_normals = ref_data["surface_normals"]
    is_root_tri = ref_data["is_root_tri"]

    l_ref = float(cfg["geometry"]["chord_root_m"])
    k = float(cfg["material"]["k_w_mk"])
    rho = float(cfg["material"]["rho_kg_m3"])
    cp = float(cfg["material"]["cp_j_kgk"])
    alpha_true = k / (rho * cp)

    h_gas = float(cfg["physics"]["h_gas_w_m2k"])
    h_root = float(cfg["physics"]["h_root_w_m2k"])
    t0_c = float(cfg["physics"]["t0_c"])
    t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
    t_ramp_s = float(cfg["physics"]["t_ramp_s"])
    t_max_s = float(cfg["physics"]["t_max_s"])

    bi_gas = h_gas * l_ref / k
    bi_root = h_root * l_ref / k
    tau_ramp = t_ramp_s / t_max_s

    def make_split_tensors(split_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sub = sensors_df[sensors_df["split"] == split_name]
        x = torch.tensor(sub["x_m"].values / l_ref, dtype=torch.float32, device=device).unsqueeze(1)
        y = torch.tensor(sub["y_m"].values / l_ref, dtype=torch.float32, device=device).unsqueeze(1)
        z = torch.tensor(sub["z_m"].values / l_ref, dtype=torch.float32, device=device).unsqueeze(1)
        tau = torch.tensor(sub["time_s"].values / t_max_s, dtype=torch.float32, device=device).unsqueeze(1)
        theta_obs = torch.tensor(
            (sub["temp_C"].values - t0_c) / (t_gas_max_c - t0_c),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)
        return x, y, z, tau, theta_obs

    x_tr, y_tr, z_tr, tau_tr, theta_tr = make_split_tensors("train")
    x_va, y_va, z_va, tau_va, theta_va = make_split_tensors("val")
    x_te, y_te, z_te, tau_te, theta_te = make_split_tensors("test")

    int_pts = sample_tet_interior(nodes_xyz, tets, n_points=8000, rng=rng) / l_ref
    gas_pts, gas_n = sample_surface_triangles(
        nodes_xyz, surface_tris[~is_root_tri], surface_normals[~is_root_tri], n_points=3000, rng=rng
    )
    gas_pts = gas_pts / l_ref
    root_pts, root_n = sample_surface_triangles(
        nodes_xyz, surface_tris[is_root_tri], surface_normals[is_root_tri], n_points=800, rng=rng
    )
    root_pts = root_pts / l_ref

    int_pool = torch.tensor(int_pts, dtype=torch.float32, device=device)
    gas_pool = torch.tensor(gas_pts, dtype=torch.float32, device=device)
    gas_n_pool = torch.tensor(gas_n, dtype=torch.float32, device=device)
    root_pool = torch.tensor(root_pts, dtype=torch.float32, device=device)
    root_n_pool = torch.tensor(root_n, dtype=torch.float32, device=device)

    model = Heat3DPINN(width=64, depth=4).to(device)
    log_alpha = torch.nn.Parameter(torch.tensor(np.log(alpha_init), dtype=torch.float32, device=device))

    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": 1e-3},
            {"params": [log_alpha], "lr": 5e-3},
        ]
    )

    alpha_history: list[float] = []
    loss_history: list[float] = []
    n_f, n_b_gas, n_b_root = 2000, 384, 96

    model.train()
    for step in range(warmup_steps + steps):
        optimizer.zero_grad()
        idx_f = torch.randint(0, len(int_pool), (n_f,), device=device)
        idx_g = torch.randint(0, len(gas_pool), (n_b_gas,), device=device)
        idx_r = torch.randint(0, len(root_pool), (n_b_root,), device=device)

        pts_f = int_pool[idx_f].clone().detach().requires_grad_(True)
        tau_f = torch.rand(n_f, 1, device=device, requires_grad=True)
        pts_gas = gas_pool[idx_g].clone().detach().requires_grad_(True)
        tau_gas = torch.rand(n_b_gas, 1, device=device)
        pts_root = root_pool[idx_r].clone().detach().requires_grad_(True)
        tau_root = torch.rand(n_b_root, 1, device=device)

        is_warmup = step < warmup_steps
        log_alpha.requires_grad_(not is_warmup)
        alpha_est = torch.exp(log_alpha)
        fo_est = alpha_est * t_max_s / (l_ref**2)

        loss_phys, _, _, _ = compute_3d_physics_loss(
            model, pts_f, tau_f,
            pts_gas, tau_gas, gas_n_pool[idx_g],
            pts_root, tau_root, root_n_pool[idx_r],
            fo_3d=fo_est, bi_gas=bi_gas, bi_root=bi_root, tau_ramp=tau_ramp,
        )

        theta_pred_tr = model(x_tr, y_tr, z_tr, tau_tr)
        loss_data = torch.mean((theta_pred_tr - theta_tr) ** 2)

        total_loss = loss_phys + data_weight * loss_data
        total_loss.backward()
        optimizer.step()

        alpha_history.append(float(torch.exp(log_alpha).item()))
        loss_history.append(float(total_loss.item()))

    alpha_final = float(torch.exp(log_alpha).item())
    alpha_rel_err_pct = abs(alpha_final - alpha_true) / alpha_true * 100.0

    model.eval()
    with torch.no_grad():
        def eval_split(x, y, z, tau, theta_obs):
            pred_c = t0_c + (t_gas_max_c - t0_c) * model(x, y, z, tau).cpu().numpy().squeeze()
            obs_c = t0_c + (t_gas_max_c - t0_c) * theta_obs.cpu().numpy().squeeze()
            return compute_regression_metrics(pred_c, obs_c)

        val_metrics = eval_split(x_va, y_va, z_va, tau_va, theta_va)
        test_metrics = eval_split(x_te, y_te, z_te, tau_te, theta_te)

    results = {
        "parameter": "thermal_diffusivity_m2_s",
        "alpha_true_m2_s": alpha_true,
        "alpha_init_m2_s": alpha_init,
        "alpha_estimated_m2_s": alpha_final,
        "alpha_rel_error_pct": alpha_rel_err_pct,
        "val_sensor_metrics": val_metrics,
        "test_sensor_metrics": test_metrics,
        "is_simulated_sensors": True,
    }

    if save_artifacts:
        ref_dir = ROOT_DIR / "data" / "reference"
        with (ref_dir / "inverse_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(np.array(alpha_history) * 1e6, label="Estimated alpha")
        ax1.axhline(alpha_true * 1e6, color="k", linestyle="--", label=f"Ground Truth ({alpha_true * 1e6:.2f} mm²/s)")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Thermal Diffusivity [mm²/s]")
        ax1.set_title(f"Inverse Diffusivity Convergence (Err: {alpha_rel_err_pct:.2f}%)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.semilogy(loss_history)
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Total Loss (Physics + Data)")
        ax2.set_title("Inverse PINN Training Loss")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(ref_dir / "inverse_convergence.png", dpi=150)
        plt.close()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inverse 3D thermal diffusivity estimation.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "heat3d.yaml")
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    res = run_inverse_heat3d(config, save_artifacts=True)
    print(
        f"Inverse alpha: est={res['alpha_estimated_m2_s']:.4e} vs true={res['alpha_true_m2_s']:.4e} m2/s "
        f"(Rel Err: {res['alpha_rel_error_pct']:.2f}%) | Test Sensor RMSE: {res['test_sensor_metrics']['rmse']:.2f} C"
    )
