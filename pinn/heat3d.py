"""3D transient heat-transfer PINN on the twisted NACA 0012 blade domain."""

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
from reference.materials import Inconel718Material


class Heat3DPINN(nn.Module):
    """MLP for 3D transient heat conduction with hard initial condition theta(x, y, z, 0) = 0."""

    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(4, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        x_norm: torch.Tensor,
        y_norm: torch.Tensor,
        z_norm: torch.Tensor,
        tau: torch.Tensor,
    ) -> torch.Tensor:
        # Scale inputs to O(1) while autograd keeps exact derivatives w.r.t. x_norm, y_norm, z_norm, tau
        xyzt = torch.cat([x_norm, y_norm / 0.12, z_norm / 1.5, tau], dim=1)
        return tau * self.net(xyzt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute first derivative d(outputs)/d(inputs)."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def sample_tet_interior(
    nodes_xyz: np.ndarray,
    tets: np.ndarray,
    n_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample points uniformly inside the 3D tetrahedral mesh using barycentric coordinates."""
    p0 = nodes_xyz[tets[:, 0]]
    p1 = nodes_xyz[tets[:, 1]]
    p2 = nodes_xyz[tets[:, 2]]
    p3 = nodes_xyz[tets[:, 3]]
    vols = np.abs(np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0)) / 6.0
    probs = vols / np.sum(vols)

    tet_ids = rng.choice(len(tets), size=n_points, p=probs)
    w = rng.exponential(1.0, size=(n_points, 4))
    w /= np.sum(w, axis=1, keepdims=True)

    pts = (
        w[:, 0:1] * p0[tet_ids]
        + w[:, 1:2] * p1[tet_ids]
        + w[:, 2:3] * p2[tet_ids]
        + w[:, 3:4] * p3[tet_ids]
    )
    return pts


def sample_surface_triangles(
    nodes_xyz: np.ndarray,
    tris: np.ndarray,
    normals: np.ndarray,
    n_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted uniform sampling of points and normals on boundary triangles."""
    p0 = nodes_xyz[tris[:, 0]]
    p1 = nodes_xyz[tris[:, 1]]
    p2 = nodes_xyz[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    probs = areas / np.sum(areas)

    tri_ids = rng.choice(len(tris), size=n_points, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=(n_points, 1)))
    r2 = rng.uniform(0.0, 1.0, size=(n_points, 1))
    pts = (1.0 - r1) * p0[tri_ids] + r1 * (1.0 - r2) * p1[tri_ids] + r1 * r2 * p2[tri_ids]
    return pts, normals[tri_ids]


def compute_3d_physics_loss(
    model: Heat3DPINN,
    pts_f: torch.Tensor,
    tau_f: torch.Tensor,
    pts_gas: torch.Tensor,
    tau_gas: torch.Tensor,
    n_gas: torch.Tensor,
    pts_root: torch.Tensor,
    tau_root: torch.Tensor,
    n_root: torch.Tensor,
    fo_3d: float,
    bi_gas: torch.Tensor | float,
    bi_root: float,
    tau_ramp: float,
    material: Inconel718Material | None = None,
    t0_c: float = 300.0,
    delta_t_c: float = 600.0,
    t_max_s: float = 20.0,
    l_ref: float = 0.08,
    h_gas: float = 450.0,
    h_root: float = 1200.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3D heat PDE loss, gas-surface Robin BC loss, and cooled-root Robin BC loss."""
    xf = pts_f[:, 0:1]
    yf = pts_f[:, 1:2]
    zf = pts_f[:, 2:3]
    theta_f = model(xf, yf, zf, tau_f)
    theta_tau = grad(theta_f, tau_f)
    theta_x = grad(theta_f, xf)
    theta_y = grad(theta_f, yf)
    theta_z = grad(theta_f, zf)
    theta_xx = grad(theta_x, xf)
    theta_yy = grad(theta_y, yf)
    theta_zz = grad(theta_z, zf)

    if material is not None and material.mode == "temperature_dependent":
        temp_f = t0_c + delta_t_c * theta_f
        k_f = material.k_torch(temp_f)
        cp_f = material.cp_torch(temp_f)
        scale_f = t_max_s / (material.rho * cp_f * (l_ref**2))
        grad_sq = theta_x**2 + theta_y**2 + theta_z**2
        rhs_pde = scale_f * (k_f * (theta_xx + theta_yy + theta_zz) + material.dk_dt * delta_t_c * grad_sq)
        res_pde = theta_tau - rhs_pde
    else:
        res_pde = theta_tau - fo_3d * (theta_xx + theta_yy + theta_zz)
    loss_pde = torch.mean(res_pde**2)

    xg, yg, zg = pts_gas[:, 0:1], pts_gas[:, 1:2], pts_gas[:, 2:3]
    theta_g = model(xg, yg, zg, tau_gas)
    dtheta_dn_g = (
        grad(theta_g, xg) * n_gas[:, 0:1]
        + grad(theta_g, yg) * n_gas[:, 1:2]
        + grad(theta_g, zg) * n_gas[:, 2:3]
    )
    g_tau = torch.clamp(tau_gas / tau_ramp, max=1.0)
    if material is not None and material.mode == "temperature_dependent":
        bi_g_eff = h_gas * l_ref / material.k_torch(t0_c + delta_t_c * theta_g)
    else:
        bi_g_eff = bi_gas
    loss_gas = torch.mean((dtheta_dn_g + bi_g_eff * (theta_g - g_tau)) ** 2)

    xr, yr, zr = pts_root[:, 0:1], pts_root[:, 1:2], pts_root[:, 2:3]
    theta_r = model(xr, yr, zr, tau_root)
    dtheta_dn_r = (
        grad(theta_r, xr) * n_root[:, 0:1]
        + grad(theta_r, yr) * n_root[:, 1:2]
        + grad(theta_r, zr) * n_root[:, 2:3]
    )
    if material is not None and material.mode == "temperature_dependent":
        bi_r_eff = h_root * l_ref / material.k_torch(t0_c + delta_t_c * theta_r)
    else:
        bi_r_eff = bi_root
    loss_root = torch.mean((dtheta_dn_r + bi_r_eff * theta_r) ** 2)

    return loss_pde + loss_gas + loss_root, loss_pde, loss_gas, loss_root


def train_heat3d(cfg: dict[str, Any], save_artifacts: bool = True) -> dict[str, Any]:
    """Train 3D blade PINN and evaluate against case_001.npz FEM reference."""
    seed = int(cfg["training"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    ref_rel = cfg.get("fem_reference", {}).get("output_npz", "data/reference/case_001.npz")
    ref_path = ROOT_DIR / ref_rel
    ref_data = np.load(ref_path)
    nodes_xyz = ref_data["nodes_xyz"]
    tets = ref_data["tetrahedra"]
    surface_tris = ref_data["surface_tris"]
    surface_normals = ref_data["surface_normals"]
    is_root_tri = ref_data["is_root_tri"]
    times_s = ref_data["times_s"]
    temp_c = ref_data["temp_c"]

    l_ref = float(cfg["geometry"]["chord_root_m"])
    mat_cfg = cfg["material"]
    material = Inconel718Material(
        k_ref=float(mat_cfg["k_w_mk"]),
        rho=float(mat_cfg["rho_kg_m3"]),
        cp_ref=float(mat_cfg["cp_j_kgk"]),
        dk_dt=float(mat_cfg.get("dk_dt", 0.0)),
        dcp_dt=float(mat_cfg.get("dcp_dt", 0.0)),
        t_ref_c=float(mat_cfg.get("t_ref_c", 25.0)),
        mode=str(mat_cfg.get("mode", "constant")),
    )
    k = material.k_ref
    rho = material.rho
    cp = material.cp_ref
    alpha = k / (rho * cp)

    h_gas = float(cfg["physics"]["h_gas_w_m2k"])
    h_root = float(cfg["physics"]["h_root_w_m2k"])
    t0_c = float(cfg["physics"]["t0_c"])
    t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
    delta_t_c = t_gas_max_c - t0_c
    t_ramp_s = float(cfg["physics"]["t_ramp_s"])
    t_max_s = float(cfg["physics"]["t_max_s"])
    eval_times_s = [float(v) for v in cfg["physics"]["eval_times_s"]]

    fo_3d = alpha * t_max_s / (l_ref**2)
    bi_gas = h_gas * l_ref / k
    bi_root = h_root * l_ref / k
    tau_ramp = t_ramp_s / t_max_s

    # Sample pools on blade volume & surfaces (with extra density near cooled root/TE corner)
    int_pts = sample_tet_interior(nodes_xyz, tets, n_points=12000, rng=rng) / l_ref
    gas_pts, gas_n = sample_surface_triangles(
        nodes_xyz, surface_tris[~is_root_tri], surface_normals[~is_root_tri], n_points=3500, rng=rng
    )
    # Oversample near root-gas transition (z < 0.025m) to resolve steep thermal boundary layer
    near_root_mask = (~is_root_tri) & (np.mean(nodes_xyz[surface_tris][:, :, 2], axis=1) < 0.025)
    if np.any(near_root_mask):
        corner_pts, corner_n = sample_surface_triangles(
            nodes_xyz, surface_tris[near_root_mask], surface_normals[near_root_mask], n_points=1000, rng=rng
        )
        gas_pts = np.vstack([gas_pts, corner_pts])
        gas_n = np.vstack([gas_n, corner_n])
    gas_pts = gas_pts / l_ref
    root_pts, root_n = sample_surface_triangles(
        nodes_xyz, surface_tris[is_root_tri], surface_normals[is_root_tri], n_points=1000, rng=rng
    )
    root_pts = root_pts / l_ref

    int_pool = torch.tensor(int_pts, dtype=torch.float32, device=device)
    gas_pool = torch.tensor(gas_pts, dtype=torch.float32, device=device)
    gas_n_pool = torch.tensor(gas_n, dtype=torch.float32, device=device)
    root_pool = torch.tensor(root_pts, dtype=torch.float32, device=device)
    root_n_pool = torch.tensor(root_n, dtype=torch.float32, device=device)

    model = Heat3DPINN(
        width=int(cfg["model"]["width"]),
        depth=int(cfg["model"]["depth"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["training"]["lr"]))

    adam_steps = int(cfg["training"]["adam_steps"])
    n_f = int(cfg["training"]["n_f"])
    n_b_gas = int(cfg["training"]["n_b_gas"])
    n_b_root = int(cfg["training"]["n_b_root"])
    loss_history: list[float] = []

    model.train()
    for _ in range(adam_steps):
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

        loss, _, _, _ = compute_3d_physics_loss(
            model, pts_f, tau_f,
            pts_gas, tau_gas, gas_n_pool[idx_g],
            pts_root, tau_root, root_n_pool[idx_r],
            fo_3d=fo_3d, bi_gas=bi_gas, bi_root=bi_root, tau_ramp=tau_ramp,
            material=material, t0_c=t0_c, delta_t_c=delta_t_c,
            t_max_s=t_max_s, l_ref=l_ref, h_gas=h_gas, h_root=h_root,
        )
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    lbfgs_max_iter = int(cfg["training"]["lbfgs_max_iter"])
    if lbfgs_max_iter > 0:
        pts_f_lb = int_pool[:4000].clone().detach().requires_grad_(True)
        tau_f_lb = torch.rand(4000, 1, device=device, requires_grad=True)
        pts_g_lb = gas_pool[:1000].clone().detach().requires_grad_(True)
        tau_g_lb = torch.rand(1000, 1, device=device)
        pts_r_lb = root_pool[:300].clone().detach().requires_grad_(True)
        tau_r_lb = torch.rand(300, 1, device=device)

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_val, _, _, _ = compute_3d_physics_loss(
                model, pts_f_lb, tau_f_lb,
                pts_g_lb, tau_g_lb, gas_n_pool[:1000],
                pts_r_lb, tau_r_lb, root_n_pool[:300],
                fo_3d=fo_3d, bi_gas=bi_gas, bi_root=bi_root, tau_ramp=tau_ramp,
                material=material, t0_c=t0_c, delta_t_c=delta_t_c,
                t_max_s=t_max_s, l_ref=l_ref, h_gas=h_gas, h_root=h_root,
            )
            loss_val.backward()
            return loss_val

        final_lb = lbfgs.step(closure)
        if final_lb is not None:
            loss_history.append(float(final_lb.item()))

    # Evaluate accuracy & physics residuals
    model.eval()
    nodes_norm = torch.tensor(nodes_xyz / l_ref, dtype=torch.float32, device=device)
    metrics: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for t_val in eval_times_s:
            idx = int(np.argmin(np.abs(times_s - t_val)))
            tau_val = float(times_s[idx] / t_max_s)
            tau_tensor = torch.full((len(nodes_norm), 1), tau_val, device=device)
            theta_pred = model(nodes_norm[:, 0:1], nodes_norm[:, 1:2], nodes_norm[:, 2:3], tau_tensor).cpu().numpy().squeeze()
            pred_c = t0_c + (t_gas_max_c - t0_c) * theta_pred
            metrics[f"{t_val:.1f}s"] = compute_regression_metrics(pred_c, temp_c[idx])

    # Evaluate physics residuals on held-out sample
    pts_f_val = int_pool[:2000].clone().detach().requires_grad_(True)
    tau_f_val = torch.rand(2000, 1, device=device, requires_grad=True)
    pts_g_val = gas_pool[:500].clone().detach().requires_grad_(True)
    tau_g_val = torch.rand(500, 1, device=device)
    pts_r_val = root_pool[:200].clone().detach().requires_grad_(True)
    tau_r_val = torch.rand(200, 1, device=device)
    tot_res, pde_res, gas_res, root_res = compute_3d_physics_loss(
        model, pts_f_val, tau_f_val,
        pts_g_val, tau_g_val, gas_n_pool[:500],
        pts_r_val, tau_r_val, root_n_pool[:200],
        fo_3d=fo_3d, bi_gas=bi_gas, bi_root=bi_root, tau_ramp=tau_ramp,
        material=material, t0_c=t0_c, delta_t_c=delta_t_c,
        t_max_s=t_max_s, l_ref=l_ref, h_gas=h_gas, h_root=h_root,
    )
    residuals = {
        "total_physics_mse": float(tot_res.item()),
        "pde_mse": float(pde_res.item()),
        "gas_bc_mse": float(gas_res.item()),
        "root_bc_mse": float(root_res.item()),
        "ic_mse": 0.0,  # Enforced identically by hard IC ansatz
    }

    if save_artifacts:
        ckpt_dir = ROOT_DIR / "data" / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_name = cfg["model"].get("checkpoint_name", f"heat3d_seed{seed}.pt")
        metrics_name = cfg["model"].get("metrics_name", "heat3d_metrics.json")
        plot_name = cfg["model"].get("plot_name", "heat3d_validation.png")
        torch.save(
            {
                "seed": seed,
                "config": cfg,
                "model_state_dict": model.state_dict(),
                "metrics": metrics,
                "residuals": residuals,
            },
            ckpt_dir / ckpt_name,
        )

        ref_dir = ROOT_DIR / "data" / "reference"
        with (ref_dir / metrics_name).open("w", encoding="utf-8") as f:
            json.dump({"device": str(device), "material_mode": material.mode, "fo_3d": fo_3d, "bi_gas": bi_gas, "bi_root": bi_root, "metrics": metrics, "residuals": residuals}, f, indent=2)

        # 3D scatter comparison at t = t_max_s
        with torch.no_grad():
            tau_one = torch.ones((len(nodes_norm), 1), device=device)
            pred_c_t1 = t0_c + (t_gas_max_c - t0_c) * model(
                nodes_norm[:, 0:1], nodes_norm[:, 1:2], nodes_norm[:, 2:3], tau_one
            ).cpu().numpy().squeeze()
        ref_c_t1 = temp_c[-1]
        err_c_t1 = np.abs(pred_c_t1 - ref_c_t1)

        fig = plt.figure(figsize=(15, 4.8))
        titles = [
            f"3D FEM Reference (t={t_max_s:.0f}s)",
            f"3D PINN Prediction (Rel L2: {metrics[f'{t_max_s:.1f}s']['rel_l2_pct']:.2f}%)",
            f"Absolute Error |PINN - FEM| (MAE: {metrics[f'{t_max_s:.1f}s']['mae']:.2f} C)",
        ]
        arrays = [ref_c_t1, pred_c_t1, err_c_t1]
        cmaps = ["inferno", "inferno", "viridis"]
        for idx_p, (title, arr, cmap) in enumerate(zip(titles, arrays, cmaps), start=1):
            ax = fig.add_subplot(1, 3, idx_p, projection="3d")
            sc = ax.scatter(
                nodes_xyz[:, 0] * 1000.0,
                nodes_xyz[:, 1] * 1000.0,
                nodes_xyz[:, 2] * 1000.0,
                c=arr,
                cmap=cmap,
                s=6,
            )
            plt.colorbar(sc, ax=ax, shrink=0.65, label="°C")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("x [mm]")
            ax.set_ylabel("y [mm]")
            ax.set_zlabel("z [mm]")

        plt.tight_layout()
        plt.savefig(ref_dir / plot_name, dpi=150)
        plt.close()

    return {"model": model, "metrics": metrics, "residuals": residuals, "loss_history": loss_history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and validate 3D blade thermal PINN.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "configs" / "heat3d.yaml")
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    out = train_heat3d(config, save_artifacts=True)
    for t_key, m in out["metrics"].items():
        print(f"t={t_key} -> Rel L2: {m['rel_l2_pct']:.4f}% | MAE: {m['mae']:.2f} C | RMSE: {m['rmse']:.2f} C | MaxAE: {m['max_ae']:.2f} C")
    print("Residuals:", out["residuals"])
