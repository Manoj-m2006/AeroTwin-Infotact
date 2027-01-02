"""Phase B: 3D forward PINN for transient heat conduction on the twisted NACA 2412 blade."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.sampling import sample_stratified_time
from geometry_3d.blade_simple import compute_boundary_faces_and_normals, untwist_xy
from geometry_3d.sampling_3d import (
    sample_boundary_points_3d,
    sample_near_surface_interior_3d,
    sample_volume_uniform_interior,
)

FO = 0.0163
BI = 2.5
FROZEN_P2_REF = Path("data/reference_3d/spatial_study/p2_cache/fem3d_p2_graded_le005_nt3200.npz")


def g_gas(t: torch.Tensor) -> torch.Tensor:
    """Dimensionless gas temperature ramp g(t) = min(t / 0.1, 1)."""
    return torch.clamp(t / 0.1, max=1.0)


class Blade3DHeatPINN(nn.Module):
    """4x64 Tanh MLP with hard initial condition theta(x, y, z, t) = t * net(x, y, z, t)."""

    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(4, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        xyzt = torch.cat([x, y, z, t], dim=1)
        return t * self.net(xyzt)


def grad(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    """Compute d(outputs)/d(inputs) retaining graph for higher-order derivatives."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
    )[0]


def sample_3d_stratified_spatial(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_interior: int,
    n_boundary: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Sample 3D interior (50% global, 35% near-surface, 15% LE) and boundary (75% global, 25% LE)."""
    rng = np.random.default_rng(seed)

    n_uni = int(round(0.50 * n_interior))
    n_surf = int(round(0.35 * n_interior))
    n_le_int = n_interior - n_uni - n_surf

    pts_uni = sample_volume_uniform_interior(points, tets, n_uni, rng)
    pts_surf = sample_near_surface_interior_3d(points, bnd_faces, bnd_normals, n_surf, rng)

    # Leading-edge interior enrichment (untwisted x <= 0.10)
    le_int_list = []
    rem = n_le_int
    while rem > 0:
        cand = sample_near_surface_interior_3d(
            points, bnd_faces, bnd_normals, max(rem * 4, 128), rng, max_depth=0.03
        )
        xu, _ = untwist_xy(cand[:, 0], cand[:, 1], cand[:, 2])
        valid = cand[xu <= 0.10]
        if len(valid) > 0:
            take = valid[:rem]
            le_int_list.append(take)
            rem -= len(take)
    pts_le_int = np.vstack(le_int_list)

    n_bnd_g = int(round(0.75 * n_boundary))
    n_bnd_le = n_boundary - n_bnd_g
    pts_bnd_g, nrm_bnd_g = sample_boundary_points_3d(points, bnd_faces, bnd_normals, n_bnd_g, rng)

    le_bnd_p, le_bnd_n = [], []
    rem_b = n_bnd_le
    while rem_b > 0:
        bp, bn = sample_boundary_points_3d(
            points, bnd_faces, bnd_normals, max(rem_b * 4, 128), rng
        )
        xu, _ = untwist_xy(bp[:, 0], bp[:, 1], bp[:, 2])
        mask = xu <= 0.10
        if np.any(mask):
            bp_k, bn_k = bp[mask][:rem_b], bn[mask][:rem_b]
            le_bnd_p.append(bp_k)
            le_bnd_n.append(bn_k)
            rem_b -= len(bp_k)

    return {
        "interior": np.vstack([pts_uni, pts_surf, pts_le_int]),
        "boundary": np.vstack([pts_bnd_g, np.vstack(le_bnd_p)]),
        "normals": np.vstack([nrm_bnd_g, np.vstack(le_bnd_n)]),
    }


def make_spacetime_set_3d(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_interior: int,
    n_boundary: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Sample 3D spatial points paired with 50/50 early-time t."""
    sp = sample_3d_stratified_spatial(
        points, tets, bnd_faces, bnd_normals, n_interior, n_boundary, seed
    )
    rng = np.random.default_rng(seed + 500)
    t_int = sample_stratified_time(len(sp["interior"]), rng, early_frac=0.5, t_split=0.2)
    t_bnd = sample_stratified_time(len(sp["boundary"]), rng, early_frac=0.5, t_split=0.2)

    return {
        "x_f": torch.tensor(sp["interior"][:, 0:1], dtype=torch.float32, device=device),
        "y_f": torch.tensor(sp["interior"][:, 1:2], dtype=torch.float32, device=device),
        "z_f": torch.tensor(sp["interior"][:, 2:3], dtype=torch.float32, device=device),
        "t_f": torch.tensor(t_int, dtype=torch.float32, device=device),
        "x_b": torch.tensor(sp["boundary"][:, 0:1], dtype=torch.float32, device=device),
        "y_b": torch.tensor(sp["boundary"][:, 1:2], dtype=torch.float32, device=device),
        "z_b": torch.tensor(sp["boundary"][:, 2:3], dtype=torch.float32, device=device),
        "t_b": torch.tensor(t_bnd, dtype=torch.float32, device=device),
        "nx_b": torch.tensor(sp["normals"][:, 0:1], dtype=torch.float32, device=device),
        "ny_b": torch.tensor(sp["normals"][:, 1:2], dtype=torch.float32, device=device),
        "nz_b": torch.tensor(sp["normals"][:, 2:3], dtype=torch.float32, device=device),
    }


def sample_batch_time_torch(n_samples: int, device: torch.device) -> torch.Tensor:
    """Draw 50% t in [0.0, 0.2] and 50% t in [0.2, 1.0]."""
    n_early = n_samples // 2
    n_late = n_samples - n_early
    t_all = torch.cat(
        [0.2 * torch.rand(n_early, 1, device=device), 0.2 + 0.8 * torch.rand(n_late, 1, device=device)],
        dim=0,
    )
    return t_all[torch.randperm(n_samples, device=device)]


def physics_losses_3d(
    model: Blade3DHeatPINN, pts: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D PDE and Robin boundary MSE losses separately."""
    xf = pts["x_f"].detach().requires_grad_(True)
    yf = pts["y_f"].detach().requires_grad_(True)
    zf = pts["z_f"].detach().requires_grad_(True)
    tf = pts["t_f"].detach().requires_grad_(True)

    theta_f = model(xf, yf, zf, tf)
    theta_t = grad(theta_f, tf)
    theta_x = grad(theta_f, xf)
    theta_y = grad(theta_f, yf)
    theta_z = grad(theta_f, zf)
    theta_xx = grad(theta_x, xf)
    theta_yy = grad(theta_y, yf)
    theta_zz = grad(theta_z, zf)

    res_pde = theta_t - FO * (theta_xx + theta_yy + theta_zz)
    loss_pde = torch.mean(res_pde**2)

    xb = pts["x_b"].detach().requires_grad_(True)
    yb = pts["y_b"].detach().requires_grad_(True)
    zb = pts["z_b"].detach().requires_grad_(True)
    tb = pts["t_b"].detach()

    theta_b = model(xb, yb, zb, tb)
    theta_bx = grad(theta_b, xb)
    theta_by = grad(theta_b, yb)
    theta_bz = grad(theta_b, zb)
    dtheta_dn = theta_bx * pts["nx_b"] + theta_by * pts["ny_b"] + theta_bz * pts["nz_b"]
    res_bc = dtheta_dn + BI * (theta_b - g_gas(tb))
    loss_bc = torch.mean(res_bc**2)

    return loss_pde, loss_bc


def grad_l2_norm(loss: torch.Tensor, model: nn.Module) -> float:
    """Compute L2 norm of parameter gradients for a scalar loss without altering .grad."""
    grads = torch.autograd.grad(loss, list(model.parameters()), retain_graph=True)
    sq = sum(float(torch.sum(g.detach() ** 2).item()) for g in grads)
    return float(np.sqrt(sq))


def run_stage1_checks(model: Blade3DHeatPINN, pts: dict[str, torch.Tensor]) -> None:
    """Verify shapes, derivatives, IC, PDE/BC residuals, and finite gradients."""
    model.eval()
    xf = pts["x_f"][:32].detach().requires_grad_(True)
    yf = pts["y_f"][:32].detach().requires_grad_(True)
    zf = pts["z_f"][:32].detach().requires_grad_(True)
    tf = pts["t_f"][:32].detach().requires_grad_(True)

    theta = model(xf, yf, zf, tf)
    assert theta.shape == (32, 1), f"Unexpected output shape {theta.shape}"

    t0 = torch.zeros_like(tf)
    with torch.no_grad():
        theta_ic = model(xf, yf, zf, t0)
    ic_max = float(torch.max(torch.abs(theta_ic)).item())
    assert ic_max == 0.0, f"Hard IC failed: max |theta(t=0)| = {ic_max}"

    th_t = grad(theta, tf)
    th_x = grad(theta, xf)
    th_y = grad(theta, yf)
    th_z = grad(theta, zf)
    th_xx = grad(th_x, xf)
    th_yy = grad(th_y, yf)
    th_zz = grad(th_z, zf)

    for name, arr in (
        ("theta_t", th_t),
        ("theta_x", th_x),
        ("theta_y", th_y),
        ("theta_z", th_z),
        ("theta_xx", th_xx),
        ("theta_yy", th_yy),
        ("theta_zz", th_zz),
    ):
        assert arr.shape == (32, 1) and torch.all(torch.isfinite(arr)), f"Invalid {name}"

    loss_pde, loss_bc = physics_losses_3d(model, pts)
    assert torch.isfinite(loss_pde) and torch.isfinite(loss_bc)
    gn_pde = grad_l2_norm(loss_pde, model)
    gn_bc = grad_l2_norm(loss_bc, model)
    assert np.isfinite(gn_pde) and np.isfinite(gn_bc)

    print(
        f"[CHECK] Shapes OK {tuple(theta.shape)} | IC max|theta(0)|={ic_max:.1e} | "
        f"Derivatives finite OK | PDE={loss_pde.item():.3e} (|grad|={gn_pde:.3e}) | "
        f"BC={loss_bc.item():.3e} (|grad|={gn_bc:.3e})"
    )


def eval_losses_float(model: Blade3DHeatPINN, pts: dict[str, torch.Tensor]) -> tuple[float, float]:
    model.eval()
    lp, lb = physics_losses_3d(model, pts)
    return float(lp.item()), float(lb.item())


def train_seed(
    seed: int,
    mesh_pts: np.ndarray,
    mesh_tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    val_pts: dict[str, torch.Tensor],
    device: torch.device,
    quick: bool = False,
) -> None:
    t0_wall = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    adam_steps = 100 if quick else 4000
    lbfgs_iters = 20 if quick else 400
    batch_f = 256 if quick else 2000
    batch_b = 64 if quick else 500
    n_pool_f = 1000 if quick else 40000
    n_pool_b = 250 if quick else 8000
    n_lbfgs_f = 500 if quick else 15000
    n_lbfgs_b = 150 if quick else 2500

    adam_pool = sample_3d_stratified_spatial(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, n_pool_f, n_pool_b, seed=1000 + seed
    )
    a_xf = torch.tensor(adam_pool["interior"][:, 0:1], dtype=torch.float32, device=device)
    a_yf = torch.tensor(adam_pool["interior"][:, 1:2], dtype=torch.float32, device=device)
    a_zf = torch.tensor(adam_pool["interior"][:, 2:3], dtype=torch.float32, device=device)
    a_xb = torch.tensor(adam_pool["boundary"][:, 0:1], dtype=torch.float32, device=device)
    a_yb = torch.tensor(adam_pool["boundary"][:, 1:2], dtype=torch.float32, device=device)
    a_zb = torch.tensor(adam_pool["boundary"][:, 2:3], dtype=torch.float32, device=device)
    a_nxb = torch.tensor(adam_pool["normals"][:, 0:1], dtype=torch.float32, device=device)
    a_nyb = torch.tensor(adam_pool["normals"][:, 1:2], dtype=torch.float32, device=device)
    a_nzb = torch.tensor(adam_pool["normals"][:, 2:3], dtype=torch.float32, device=device)

    lbfgs_pts = make_spacetime_set_3d(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, n_lbfgs_f, n_lbfgs_b, seed=2000 + seed, device=device
    )

    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    if quick:
        run_stage1_checks(model, lbfgs_pts)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"\n=== Seed {seed} ({'quick diagnostic' if quick else 'full'}) ===")
    print(f"Adam: {adam_steps} steps (batch {batch_f} PDE, {batch_b} BC) | L-BFGS: {lbfgs_iters} iters ({n_lbfgs_f} PDE, {n_lbfgs_b} BC)")

    model.train()
    print_every = max(1, adam_steps // 4)
    for step in range(1, adam_steps + 1):
        optimizer.zero_grad()
        idx_f = torch.randint(0, len(a_xf), (batch_f,), device=device)
        idx_b = torch.randint(0, len(a_xb), (batch_b,), device=device)
        batch = {
            "x_f": a_xf[idx_f],
            "y_f": a_yf[idx_f],
            "z_f": a_zf[idx_f],
            "t_f": sample_batch_time_torch(batch_f, device),
            "x_b": a_xb[idx_b],
            "y_b": a_yb[idx_b],
            "z_b": a_zb[idx_b],
            "t_b": sample_batch_time_torch(batch_b, device),
            "nx_b": a_nxb[idx_b],
            "ny_b": a_nyb[idx_b],
            "nz_b": a_nzb[idx_b],
        }
        lp, lb = physics_losses_3d(model, batch)
        loss = lp + lb
        loss.backward()
        optimizer.step()

        if step % print_every == 0 or step == 1:
            print(f"  Adam {step:4d}/{adam_steps} | PDE: {lp.item():.3e} | BC: {lb.item():.3e}")

    train_before = eval_losses_float(model, lbfgs_pts)
    val_before = eval_losses_float(model, val_pts)

    ckpt_dir = Path("pinn/checkpoints_day3_diag" if quick else "pinn/checkpoints_day3")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"day3_seed{seed}_adam.pt")

    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=lbfgs_iters, history_size=50, line_search_fn="strong_wolfe"
    )
    model.train()

    def closure() -> torch.Tensor:
        lbfgs.zero_grad()
        lp, lb = physics_losses_3d(model, lbfgs_pts)
        loss = lp + lb
        loss.backward()
        return loss

    lbfgs.step(closure)

    train_after = eval_losses_float(model, lbfgs_pts)
    val_after = eval_losses_float(model, val_pts)
    elapsed = time.perf_counter() - t0_wall

    lbfgs_ckpt = ckpt_dir / f"day3_seed{seed}_lbfgs.pt"
    torch.save(model.state_dict(), lbfgs_ckpt)
    np.savez(
        ckpt_dir / f"day3_seed{seed}_losses.npz",
        train_before=np.array(train_before),
        train_after=np.array(train_after),
        val_before=np.array(val_before),
        val_after=np.array(val_after),
        elapsed_s=np.float64(elapsed),
    )

    # Verify checkpoint reload
    reloaded = Blade3DHeatPINN(width=64, depth=4).to(device)
    reloaded.load_state_dict(torch.load(lbfgs_ckpt, map_location=device, weights_only=True))
    reloaded.eval()

    print(f"  Before L-BFGS -> Train(PDE={train_before[0]:.3e}, BC={train_before[1]:.3e}) | Val(PDE={val_before[0]:.3e}, BC={val_before[1]:.3e})")
    print(f"  After L-BFGS  -> Train(PDE={train_after[0]:.3e}, BC={train_after[1]:.3e}) | Val(PDE={val_after[0]:.3e}, BC={val_after[1]:.3e})")
    print(f"  Seed {seed} finished in {elapsed:.1f}s (saved & verified reload in {ckpt_dir})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 Phase B: 3D forward PINN.")
    parser.add_argument("--quick", action="store_true", help="Small Stage 1 diagnostic run.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    val_pts = make_spacetime_set_3d(
        mesh_pts,
        mesh_tets,
        bnd_faces,
        bnd_normals,
        n_interior=300 if args.quick else 5000,
        n_boundary=100 if args.quick else 1000,
        seed=9000,
        device=device,
    )

    for seed in args.seeds:
        train_seed(seed, mesh_pts, mesh_tets, bnd_faces, bnd_normals, val_pts, device, quick=args.quick)


if __name__ == "__main__":
    main()
