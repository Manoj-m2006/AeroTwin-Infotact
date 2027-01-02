"""Phase 3 V5: 3D forward PINN with explicit g(t) input feature [x, y, z, t, g(t)]."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import compute_boundary_faces_and_normals
from pinn.day3_blade3d import (
    BI,
    FO,
    FROZEN_P2_REF,
    eval_losses_float,
    g_gas,
    grad,
    grad_l2_norm,
    make_spacetime_set_3d,
    physics_losses_3d,
)
from pinn.day3_blade3d_v2 import sample_3d_stratified_spatial_v2
from pinn.day3_blade3d_v3 import make_spacetime_set_3d_v3, sample_batch_time_torch_v3


class Blade3DHeatPINNV5(nn.Module):
    """5x128 Tanh MLP with explicit g(t) input and hard IC theta = t * net(x, y, z, t, g(t))."""

    def __init__(self, width: int = 128, depth: int = 5) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(5, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        g = g_gas(t)
        xyztg = torch.cat([x, y, z, t, g], dim=1)
        return t * self.net(xyztg)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_v5_quick_checks(model: Blade3DHeatPINNV5, pts: dict[str, torch.Tensor]) -> None:
    """Verify V5 input [x,y,z,t,g(t)], autograd through g(t), hard IC, and residuals."""
    n_params = count_trainable_params(model)
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    assert len(linears) == 6, f"Expected 5 hidden + 1 output Linear layers, got {len(linears)}"
    assert linears[0].in_features == 5 and linears[0].out_features == 128
    for i in range(1, 5):
        assert linears[i].in_features == 128 and linears[i].out_features == 128

    model.eval()
    xf = pts["x_f"][:32].detach().requires_grad_(True)
    yf = pts["y_f"][:32].detach().requires_grad_(True)
    zf = pts["z_f"][:32].detach().requires_grad_(True)
    tf = torch.linspace(0.01, 0.20, 32, device=xf.device).unsqueeze(1).requires_grad_(True)

    theta = model(xf, yf, zf, tf)
    assert theta.shape == (32, 1)

    with torch.no_grad():
        ic_max = float(torch.max(torch.abs(model(xf, yf, zf, torch.zeros_like(tf)))).item())
    assert ic_max == 0.0, f"Hard IC failed: {ic_max}"

    th_t = grad(theta, tf)
    th_x = grad(theta, xf)
    th_y = grad(theta, yf)
    th_z = grad(theta, zf)
    th_xx = grad(th_x, xf)
    th_yy = grad(th_y, yf)
    th_zz = grad(th_z, zf)
    for arr in (th_t, th_x, th_y, th_z, th_xx, th_yy, th_zz):
        assert arr.shape == (32, 1) and torch.all(torch.isfinite(arr))

    loss_pde, loss_bc = physics_losses_3d(model, pts)
    assert torch.isfinite(loss_pde) and torch.isfinite(loss_bc)
    gn_pde = grad_l2_norm(loss_pde, model)
    gn_bc = grad_l2_norm(loss_bc, model)

    model.zero_grad()
    (loss_pde + loss_bc).backward()
    total_gnorm = float(np.sqrt(sum(float(torch.sum(p.grad**2).item()) for p in model.parameters() if p.grad is not None)))
    assert np.isfinite(total_gnorm) and total_gnorm > 0.0
    model.zero_grad()

    print(
        f"[V5 QUICK CHECKS] 5x128 Tanh + g(t) | Trainable params={n_params} | "
        f"In=(32,5)->Out={tuple(theta.shape)} | IC max|theta(0)|={ic_max:.1e}"
    )
    print(
        f"  1st/2nd derivatives finite OK | PDE={loss_pde.item():.3e} (|grad|={gn_pde:.3e}) | "
        f"BC={loss_bc.item():.3e} (|grad|={gn_bc:.3e}) | Backprop OK (|grad|={total_gnorm:.3e})"
    )


def train_seed_v5(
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

    adam_pool = sample_3d_stratified_spatial_v2(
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

    lbfgs_pts = make_spacetime_set_3d_v3(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, n_lbfgs_f, n_lbfgs_b, seed=2000 + seed, device=device
    )

    model = Blade3DHeatPINNV5(width=128, depth=5).to(device)
    if quick:
        run_v5_quick_checks(model, lbfgs_pts)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    print(f"\n=== Seed {seed} V5 (5x128 Tanh + g(t), params={count_trainable_params(model)}, {'quick' if quick else 'full'}) ===")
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
            "t_f": sample_batch_time_torch_v3(batch_f, device),
            "x_b": a_xb[idx_b],
            "y_b": a_yb[idx_b],
            "z_b": a_zb[idx_b],
            "t_b": sample_batch_time_torch_v3(batch_b, device),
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

    ckpt_dir = Path("pinn/checkpoints_day3_v5_diag" if quick else "pinn/checkpoints_day3_v5")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"day3_v5_seed{seed}_adam.pt")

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

    lbfgs_ckpt = ckpt_dir / f"day3_v5_seed{seed}_lbfgs.pt"
    torch.save(model.state_dict(), lbfgs_ckpt)
    np.savez(
        ckpt_dir / f"day3_v5_seed{seed}_losses.npz",
        train_before=np.array(train_before),
        train_after=np.array(train_after),
        val_before=np.array(val_before),
        val_after=np.array(val_after),
        elapsed_s=np.float64(elapsed),
    )

    reloaded = Blade3DHeatPINNV5(width=128, depth=5).to(device)
    reloaded.load_state_dict(torch.load(lbfgs_ckpt, map_location=device, weights_only=True))
    reloaded.eval()

    print(f"  Before L-BFGS -> Train(PDE={train_before[0]:.3e}, BC={train_before[1]:.3e}) | Val(PDE={val_before[0]:.3e}, BC={val_before[1]:.3e})")
    print(f"  After L-BFGS  -> Train(PDE={train_after[0]:.3e}, BC={train_after[1]:.3e}) | Val(PDE={val_after[0]:.3e}, BC={val_after[1]:.3e})")
    print(f"  Seed {seed} V5 finished in {elapsed:.1f}s (saved & verified reload in {ckpt_dir})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 Phase 3 V5: 5x128 + g(t) 3D PINN.")
    parser.add_argument("--quick", action="store_true", help="Quick implementation verification.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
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
        train_seed_v5(seed, mesh_pts, mesh_tets, bnd_faces, bnd_normals, val_pts, device, quick=args.quick)


if __name__ == "__main__":
    main()
