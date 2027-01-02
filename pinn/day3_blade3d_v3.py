"""Phase B V3: 3D forward PINN with 40/20/40 temporal stratification (V2 spatial unchanged)."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry_3d.blade_simple import compute_boundary_faces_and_normals
from pinn.day3_blade3d import (
    FROZEN_P2_REF,
    Blade3DHeatPINN,
    eval_losses_float,
    make_spacetime_set_3d,
    physics_losses_3d,
)
from pinn.day3_blade3d_v2 import sample_3d_stratified_spatial_v2


def sample_stratified_time_v3(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Sample t with 40% in [0, 0.1], 20% in (0.1, 0.2], 40% in (0.2, 1.0]."""
    n1 = int(round(0.40 * n_samples))
    n2 = int(round(0.20 * n_samples))
    n3 = n_samples - n1 - n2
    t_all = np.vstack(
        [
            rng.uniform(0.0, 0.1, size=(n1, 1)),
            rng.uniform(0.1, 0.2, size=(n2, 1)),
            rng.uniform(0.2, 1.0, size=(n3, 1)),
        ]
    )
    rng.shuffle(t_all)
    return t_all


def sample_batch_time_torch_v3(n_samples: int, device: torch.device) -> torch.Tensor:
    """Draw 40% in [0, 0.1], 20% in (0.1, 0.2], 40% in (0.2, 1.0] on device."""
    n1 = int(round(0.40 * n_samples))
    n2 = int(round(0.20 * n_samples))
    n3 = n_samples - n1 - n2
    t_all = torch.cat(
        [
            0.1 * torch.rand(n1, 1, device=device),
            0.1 + 0.1 * torch.rand(n2, 1, device=device),
            0.2 + 0.8 * torch.rand(n3, 1, device=device),
        ],
        dim=0,
    )
    return t_all[torch.randperm(n_samples, device=device)]


def make_spacetime_set_3d_v3(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_interior: int,
    n_boundary: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Sample V2 spatial points paired with V3 40/20/40 temporal stratification."""
    sp = sample_3d_stratified_spatial_v2(
        points, tets, bnd_faces, bnd_normals, n_interior, n_boundary, seed
    )
    rng = np.random.default_rng(seed + 500)
    t_int = sample_stratified_time_v3(len(sp["interior"]), rng)
    t_bnd = sample_stratified_time_v3(len(sp["boundary"]), rng)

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


def verify_v3_sampling(
    mesh_pts: np.ndarray,
    mesh_tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
) -> None:
    """Verify V3 40/20/40 temporal counts and V2 spatial preservation."""
    lb = make_spacetime_set_3d_v3(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000, device=torch.device("cpu")
    )
    tf = lb["t_f"].numpy().squeeze()
    tb = lb["t_b"].numpy().squeeze()
    assert int(np.sum(tf <= 0.1)) == 6000
    assert int(np.sum((tf > 0.1) & (tf <= 0.2))) == 3000
    assert int(np.sum(tf > 0.2)) == 6000
    assert int(np.sum(tb <= 0.1)) == 1000
    assert int(np.sum((tb > 0.1) & (tb <= 0.2))) == 500
    assert int(np.sum(tb > 0.2)) == 1000

    torch.manual_seed(0)
    t_bf = sample_batch_time_torch_v3(2000, torch.device("cpu")).numpy().squeeze()
    t_bb = sample_batch_time_torch_v3(500, torch.device("cpu")).numpy().squeeze()
    assert int(np.sum(t_bf <= 0.1)) == 800 and int(np.sum((t_bf > 0.1) & (t_bf <= 0.2))) == 400
    assert int(np.sum(t_bb <= 0.1)) == 200 and int(np.sum((t_bb > 0.1) & (t_bb <= 0.2))) == 100

    print("[VERIFY V3 SAMPLING] ALL CHECKS PASSED:")
    print("  L-BFGS Int (15000): [0,0.1]=6000 (40%) | (0.1,0.2]=3000 (20%) | (0.2,1]=6000 (40%)")
    print("  L-BFGS Bnd (2500) : [0,0.1]=1000 (40%) | (0.1,0.2]= 500 (20%) | (0.2,1]=1000 (40%)")
    print("  Adam Batch (2000/500): [0,0.1]=800/200 | (0.1,0.2]=400/100 | (0.2,1]=800/200")


def train_seed_v3(
    seed: int,
    mesh_pts: np.ndarray,
    mesh_tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    val_pts: dict[str, torch.Tensor],
    device: torch.device,
) -> None:
    t0_wall = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    adam_steps = 4000
    lbfgs_iters = 400
    batch_f, batch_b = 2000, 500

    adam_pool = sample_3d_stratified_spatial_v2(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 40000, 8000, seed=1000 + seed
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
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000 + seed, device=device
    )

    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\n=== Seed {seed} V3 (40/20/40 temporal) ===")
    print(f"Adam: {adam_steps} steps (batch {batch_f} PDE, {batch_b} BC) | L-BFGS: {lbfgs_iters} iters (15000 PDE, 2500 BC)")

    model.train()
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

        if step % 1000 == 0 or step == 1:
            print(f"  Adam {step:4d}/{adam_steps} | PDE: {lp.item():.3e} | BC: {lb.item():.3e}")

    train_before = eval_losses_float(model, lbfgs_pts)
    val_before = eval_losses_float(model, val_pts)

    ckpt_dir = Path("pinn/checkpoints_day3_v3")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"day3_v3_seed{seed}_adam.pt")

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

    torch.save(model.state_dict(), ckpt_dir / f"day3_v3_seed{seed}_lbfgs.pt")
    np.savez(
        ckpt_dir / f"day3_v3_seed{seed}_losses.npz",
        train_before=np.array(train_before),
        train_after=np.array(train_after),
        val_before=np.array(val_before),
        val_after=np.array(val_after),
        elapsed_s=np.float64(elapsed),
    )

    print(f"  Before L-BFGS -> Train(PDE={train_before[0]:.3e}, BC={train_before[1]:.3e}) | Val(PDE={val_before[0]:.3e}, BC={val_before[1]:.3e})")
    print(f"  After L-BFGS  -> Train(PDE={train_after[0]:.3e}, BC={train_after[1]:.3e}) | Val(PDE={val_after[0]:.3e}, BC={val_after[1]:.3e})")
    print(f"  Seed {seed} V3 finished in {elapsed:.1f}s (saved to {ckpt_dir})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 Phase B V3: 40/20/40 temporal 3D PINN.")
    parser.add_argument("--verify-sampling", action="store_true", help="Verify V3 sampling without training.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    if args.verify_sampling:
        verify_v3_sampling(mesh_pts, mesh_tets, bnd_faces, bnd_normals)
        return

    print(f"Using device: {device}")
    # Validation set identical to V1 and V2
    val_pts = make_spacetime_set_3d(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, n_interior=5000, n_boundary=1000, seed=9000, device=device
    )

    for seed in args.seeds:
        train_seed_v3(seed, mesh_pts, mesh_tets, bnd_faces, bnd_normals, val_pts, device)


if __name__ == "__main__":
    main()
