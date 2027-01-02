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
    h_init: float = 250.0,
    estimate_h: bool = False,
    warmup_steps: int = 500,
    steps: int = 2500,
    data_weight: float = 25.0,
    lbfgs_max_iter: int = 120,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Estimate unknown alpha (and optionally h_gas) from simulated noisy train-split sensors."""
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

    h_true = float(cfg["physics"]["h_gas_w_m2k"])
    h_root = float(cfg["physics"]["h_root_w_m2k"])
    t0_c = float(cfg["physics"]["t0_c"])
    t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
    t_ramp_s = float(cfg["physics"]["t_ramp_s"])
    t_max_s = float(cfg["physics"]["t_max_s"])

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
    log_h = torch.nn.Parameter(
        torch.tensor(np.log(h_init if estimate_h else h_true), dtype=torch.float32, device=device)
    )

    param_groups = [
        {"params": model.parameters(), "lr": 1e-3},
        {"params": [log_alpha], "lr": 5e-3},
    ]
    if estimate_h:
        param_groups.append({"params": [log_h], "lr": 5e-3})
    optimizer = torch.optim.Adam(param_groups)

    alpha_history: list[float] = []
    h_history: list[float] = []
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
        log_h.requires_grad_(estimate_h and not is_warmup)

        alpha_est = torch.exp(log_alpha)
        fo_est = alpha_est * t_max_s / (l_ref**2)
        h_est = torch.exp(log_h)
        bi_gas_est = h_est * l_ref / k

        _, loss_pde, loss_gas, loss_root = compute_3d_physics_loss(
            model, pts_f, tau_f,
            pts_gas, tau_gas, gas_n_pool[idx_g],
            pts_root, tau_root, root_n_pool[idx_r],
            fo_3d=fo_est, bi_gas=bi_gas_est, bi_root=bi_root, tau_ramp=tau_ramp,
        )
        # During warmup with unknown h_gas, exclude gas BC so network fits sensors + PDE first
        loss_phys = (loss_pde + loss_root) if (is_warmup and estimate_h) else (loss_pde + loss_gas + loss_root)

        theta_pred_tr = model(x_tr, y_tr, z_tr, tau_tr)
        loss_data = torch.mean((theta_pred_tr - theta_tr) ** 2)

        total_loss = loss_phys + data_weight * loss_data
        total_loss.backward()
        optimizer.step()

        alpha_history.append(float(torch.exp(log_alpha).item()))
        h_history.append(float(torch.exp(log_h).item()))
        loss_history.append(float(total_loss.item()))

    # Optional L-BFGS refinement with fixed collocation + train sensor batch
    if lbfgs_max_iter > 0:
        pts_f_lb = int_pool[:3000].clone().detach().requires_grad_(True)
        tau_f_lb = torch.rand(3000, 1, device=device, requires_grad=True)
        pts_g_lb = gas_pool[:800].clone().detach().requires_grad_(True)
        tau_g_lb = torch.rand(800, 1, device=device)
        pts_r_lb = root_pool[:250].clone().detach().requires_grad_(True)
        tau_r_lb = torch.rand(250, 1, device=device)
        log_alpha.requires_grad_(True)
        log_h.requires_grad_(estimate_h)

        lb_params = list(model.parameters()) + [log_alpha] + ([log_h] if estimate_h else [])
        lbfgs = torch.optim.LBFGS(
            lb_params,
            lr=1.0,
            max_iter=lbfgs_max_iter,
            history_size=40,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            alpha_est_lb = torch.exp(log_alpha)
            fo_est_lb = alpha_est_lb * t_max_s / (l_ref**2)
            bi_gas_lb = torch.exp(log_h) * l_ref / k
            loss_phys_lb, _, _, _ = compute_3d_physics_loss(
                model, pts_f_lb, tau_f_lb,
                pts_g_lb, tau_g_lb, gas_n_pool[:800],
                pts_r_lb, tau_r_lb, root_n_pool[:250],
                fo_3d=fo_est_lb, bi_gas=bi_gas_lb, bi_root=bi_root, tau_ramp=tau_ramp,
            )
            loss_data_lb = torch.mean((model(x_tr, y_tr, z_tr, tau_tr) - theta_tr) ** 2)
            tot_lb = loss_phys_lb + data_weight * loss_data_lb
            tot_lb.backward()
            return tot_lb

        final_lb = lbfgs.step(closure)
        alpha_history.append(float(torch.exp(log_alpha).item()))
        h_history.append(float(torch.exp(log_h).item()))
        if final_lb is not None:
            loss_history.append(float(final_lb.item()))

    alpha_final = float(torch.exp(log_alpha).item())
    alpha_rel_err_pct = abs(alpha_final - alpha_true) / alpha_true * 100.0
    h_final = float(torch.exp(log_h).item())
    h_rel_err_pct = abs(h_final - h_true) / h_true * 100.0

    model.eval()
    with torch.no_grad():
        def eval_split(x, y, z, tau, theta_obs):
            pred_c = t0_c + (t_gas_max_c - t0_c) * model(x, y, z, tau).cpu().numpy().squeeze()
            obs_c = t0_c + (t_gas_max_c - t0_c) * theta_obs.cpu().numpy().squeeze()
            return compute_regression_metrics(pred_c, obs_c)

        val_metrics = eval_split(x_va, y_va, z_va, tau_va, theta_va)
        test_metrics = eval_split(x_te, y_te, z_te, tau_te, theta_te)

        # Per-sensor comparison at t = t_max_s for UI diagnostics
        sub_tmax = sensors_df[sensors_df["time_s"] == sensors_df["time_s"].max()].copy()
        sx = torch.tensor(sub_tmax["x_m"].values / l_ref, dtype=torch.float32, device=device).unsqueeze(1)
        sy = torch.tensor(sub_tmax["y_m"].values / l_ref, dtype=torch.float32, device=device).unsqueeze(1)
        sz = torch.tensor(sub_tmax["z_m"].values / l_ref, dtype=torch.float32, device=device).unsqueeze(1)
        stau = torch.full_like(sx, float(sub_tmax["time_s"].iloc[0] / t_max_s))
        spred_c = t0_c + (t_gas_max_c - t0_c) * model(sx, sy, sz, stau).cpu().numpy().squeeze()
        sensor_comparisons = []
        for idx_row, (_, row) in enumerate(sub_tmax.iterrows()):
            obs_val = float(row["temp_C"])
            pred_val = float(spred_c[idx_row])
            sensor_comparisons.append(
                {
                    "sensor_id": str(row["sensor_id"]),
                    "split": str(row["split"]),
                    "z_mm": round(float(row["z_m"]) * 1000.0, 2),
                    "observed_C": round(obs_val, 2),
                    "predicted_C": round(pred_val, 2),
                    "abs_error_C": round(abs(pred_val - obs_val), 2),
                }
            )

    stride = max(len(alpha_history) // 60, 1)
    history_sampled = [
        {
            "step": int(i),
            "alpha_mm2_s": round(alpha_history[i] * 1e6, 4),
            "h_w_m2k": round(h_history[i], 2),
            "loss": round(loss_history[i], 6),
        }
        for i in range(0, len(alpha_history), stride)
    ]

    results = {
        "parameter": "joint_alpha_and_h_gas" if estimate_h else "thermal_diffusivity_m2_s",
        "alpha_true_m2_s": alpha_true,
        "alpha_init_m2_s": alpha_init,
        "alpha_estimated_m2_s": alpha_final,
        "alpha_rel_error_pct": alpha_rel_err_pct,
        "h_true_w_m2k": h_true,
        "h_init_w_m2k": h_init if estimate_h else h_true,
        "h_estimated_w_m2k": h_final,
        "h_rel_error_pct": h_rel_err_pct,
        "val_sensor_metrics": val_metrics,
        "test_sensor_metrics": test_metrics,
        "sensor_comparisons_tmax": sensor_comparisons,
        "convergence_history": history_sampled,
        "is_simulated_sensors": True,
    }

    if save_artifacts:
        ref_dir = ROOT_DIR / "data" / "reference"
        with (ref_dir / "inverse_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.2))
        ax1.plot(np.array(alpha_history) * 1e6, label="Estimated alpha")
        ax1.axhline(alpha_true * 1e6, color="k", linestyle="--", label=f"Truth ({alpha_true * 1e6:.2f} mm²/s)")
        ax1.set_xlabel("Iteration")
        ax1.set_ylabel("Thermal Diffusivity [mm²/s]")
        ax1.set_title(f"Alpha Convergence (Err: {alpha_rel_err_pct:.2f}%)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(h_history, color="#d97706", label="Estimated h_gas")
        ax2.axhline(h_true, color="k", linestyle="--", label=f"Truth ({h_true:.0f} W/m²K)")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("h_gas [W/(m²·K)]")
        ax2.set_title(f"h_gas Convergence (Err: {h_rel_err_pct:.2f}%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3.semilogy(loss_history)
        ax3.set_xlabel("Iteration")
        ax3.set_ylabel("Total Loss (Physics + Data)")
        ax3.set_title("Inverse PINN Training Loss")
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(ref_dir / "inverse_convergence.png", dpi=150)
        plt.close()

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inverse 3D thermal parameter estimation.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "heat3d.yaml")
    parser.add_argument("--joint", action="store_true", help="Jointly estimate alpha and h_gas.")
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    res = run_inverse_heat3d(config, estimate_h=args.joint, save_artifacts=True)
    print(
        f"Inverse alpha: est={res['alpha_estimated_m2_s']:.4e} vs true={res['alpha_true_m2_s']:.4e} m2/s "
        f"(Err: {res['alpha_rel_error_pct']:.2f}%) | "
        f"h_gas: est={res['h_estimated_w_m2k']:.2f} vs true={res['h_true_w_m2k']:.2f} W/m2K "
        f"(Err: {res['h_rel_error_pct']:.2f}%) | Test Sensor RMSE: {res['test_sensor_metrics']['rmse']:.2f} C"
    )
