"""Phase B V2: 3D forward PINN with stratified interior/cap sampling (architecture/physics unchanged)."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geometry.sampling import sample_stratified_time
from geometry_3d.blade_simple import SPAN_SCALED, compute_boundary_faces_and_normals, untwist_xy
from geometry_3d.sampling_3d import (
    points_inside_blade_3d,
    sample_boundary_points_3d,
    sample_near_surface_interior_3d,
    sample_volume_uniform_interior,
)
from pinn.day3_blade3d import (
    FROZEN_P2_REF,
    Blade3DHeatPINN,
    eval_losses_float,
    make_spacetime_set_3d,
    physics_losses_3d,
    sample_batch_time_torch,
)


def sample_3d_stratified_spatial_v2(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_interior: int,
    n_boundary: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """V2 spatial sampling:
    Interior: 70% volume-uniform, 20% near-surface, 10% LE (x_untwisted <= 0.10)
    Boundary: 70% global area-uniform, 15% LE, 7.5% root cap (z=0), 7.5% tip cap (z=2)
    """
    rng = np.random.default_rng(seed)

    # Interior counts
    n_uni = int(round(0.70 * n_interior))
    n_surf = int(round(0.20 * n_interior))
    n_le_int = n_interior - n_uni - n_surf

    pts_uni = sample_volume_uniform_interior(points, tets, n_uni, rng)
    pts_surf = sample_near_surface_interior_3d(points, bnd_faces, bnd_normals, n_surf, rng)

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

    # Boundary counts
    n_bnd_g = int(round(0.70 * n_boundary))
    n_bnd_le = int(round(0.15 * n_boundary))
    n_bnd_rem = n_boundary - n_bnd_g - n_bnd_le
    n_bnd_root = (n_bnd_rem + 1) // 2  # 188 for 2500, 600 for 8000
    n_bnd_tip = n_bnd_rem - n_bnd_root  # 187 for 2500, 600 for 8000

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

    # Filter root (z=0, nz ~ -1) and tip (z=2, nz ~ +1) faces for area-uniform cap sampling
    face_centroids = points[bnd_faces].mean(axis=1)
    root_mask = (np.abs(face_centroids[:, 2]) < 1e-6) & (bnd_normals[:, 2] < -0.999)
    tip_mask = (np.abs(face_centroids[:, 2] - SPAN_SCALED) < 1e-6) & (bnd_normals[:, 2] > 0.999)

    pts_root, nrm_root = sample_boundary_points_3d(
        points, bnd_faces[root_mask], bnd_normals[root_mask], n_bnd_root, rng
    )
    pts_tip, nrm_tip = sample_boundary_points_3d(
        points, bnd_faces[tip_mask], bnd_normals[tip_mask], n_bnd_tip, rng
    )

    return {
        "interior": np.vstack([pts_uni, pts_surf, pts_le_int]),
        "interior_uniform": pts_uni,
        "interior_surface": pts_surf,
        "interior_le": pts_le_int,
        "boundary": np.vstack([pts_bnd_g, np.vstack(le_bnd_p), pts_root, pts_tip]),
        "boundary_global": pts_bnd_g,
        "boundary_le": np.vstack(le_bnd_p),
        "boundary_root": pts_root,
        "boundary_tip": pts_tip,
        "normals": np.vstack([nrm_bnd_g, np.vstack(le_bnd_n), nrm_root, nrm_tip]),
        "normals_root": nrm_root,
        "normals_tip": nrm_tip,
    }


def make_spacetime_set_3d_v2(
    points: np.ndarray,
    tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
    n_interior: int,
    n_boundary: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Sample V2 3D spatial points paired with 50/50 early-time t."""
    sp = sample_3d_stratified_spatial_v2(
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


def verify_v2_sampling(
    mesh_pts: np.ndarray,
    mesh_tets: np.ndarray,
    bnd_faces: np.ndarray,
    bnd_normals: np.ndarray,
) -> None:
    """Run all 8 pre-training V2 sampling checks for Seed 0."""
    sp_adam = sample_3d_stratified_spatial_v2(mesh_pts, mesh_tets, bnd_faces, bnd_normals, 40000, 8000, seed=1000)
    sp_lb_a = sample_3d_stratified_spatial_v2(mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000)
    sp_lb_b = sample_3d_stratified_spatial_v2(mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000)

    assert np.array_equal(sp_lb_a["interior"], sp_lb_b["interior"]), "L-BFGS interior not reproducible!"
    assert np.array_equal(sp_lb_a["boundary"], sp_lb_b["boundary"]), "L-BFGS boundary not reproducible!"

    assert len(sp_adam["interior_uniform"]) == 28000
    assert len(sp_adam["interior_surface"]) == 8000
    assert len(sp_adam["interior_le"]) == 4000
    assert len(sp_adam["boundary_global"]) == 5600
    assert len(sp_adam["boundary_le"]) == 1200
    assert len(sp_adam["boundary_root"]) == 600
    assert len(sp_adam["boundary_tip"]) == 600

    assert len(sp_lb_a["interior_uniform"]) == 10500
    assert len(sp_lb_a["interior_surface"]) == 3000
    assert len(sp_lb_a["interior_le"]) == 1500
    assert len(sp_lb_a["boundary_global"]) == 1750
    assert len(sp_lb_a["boundary_le"]) == 375
    assert len(sp_lb_a["boundary_root"]) == 188
    assert len(sp_lb_a["boundary_tip"]) == 187

    assert bool(np.all(points_inside_blade_3d(sp_adam["interior"]))), "Adam interior outside blade!"
    assert bool(np.all(points_inside_blade_3d(sp_lb_a["interior"]))), "L-BFGS interior outside blade!"

    # Cap positions and normals
    np.testing.assert_allclose(sp_lb_a["boundary_root"][:, 2], 0.0, atol=1e-7)
    np.testing.assert_allclose(sp_lb_a["normals_root"], np.tile([0.0, 0.0, -1.0], (188, 1)), atol=1e-12)
    np.testing.assert_allclose(sp_lb_a["boundary_tip"][:, 2], SPAN_SCALED, atol=1e-7)
    np.testing.assert_allclose(sp_lb_a["normals_tip"], np.tile([0.0, 0.0, 1.0], (187, 1)), atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(sp_lb_a["normals"], axis=1), 1.0, atol=1e-12)

    # Time split check
    lb_st = make_spacetime_set_3d_v2(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000, device=torch.device("cpu")
    )
    tf = lb_st["t_f"].numpy().squeeze()
    tb = lb_st["t_b"].numpy().squeeze()
    assert int(np.sum(tf <= 0.2)) == 7500 and int(np.sum(tb <= 0.2)) == 1250

    print("[VERIFY V2 SAMPLING] ALL 8 CHECKS PASSED:")
    print("  Adam pool  : Int=40000 (28000/8000/4000) | Bnd=8000 (5600/1200/600/600)")
    print("  L-BFGS     : Int=15000 (10500/3000/1500) | Bnd=2500 (1750/375/188/187)")
    print("  Inside OK  : True | Cap z & normals OK | Unit normals OK | Early t (50/50) OK | Seed 0 reproducible OK")


def train_seed_v2(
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

    lbfgs_pts = make_spacetime_set_3d_v2(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000 + seed, device=device
    )

    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\n=== Seed {seed} V2 ===")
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

        if step % 1000 == 0 or step == 1:
            print(f"  Adam {step:4d}/{adam_steps} | PDE: {lp.item():.3e} | BC: {lb.item():.3e}")

    train_before = eval_losses_float(model, lbfgs_pts)
    val_before = eval_losses_float(model, val_pts)

    ckpt_dir = Path("pinn/checkpoints_day3_v2")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"day3_v2_seed{seed}_adam.pt")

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

    torch.save(model.state_dict(), ckpt_dir / f"day3_v2_seed{seed}_lbfgs.pt")
    np.savez(
        ckpt_dir / f"day3_v2_seed{seed}_losses.npz",
        train_before=np.array(train_before),
        train_after=np.array(train_after),
        val_before=np.array(val_before),
        val_after=np.array(val_after),
        elapsed_s=np.float64(elapsed),
    )

    print(f"  Before L-BFGS -> Train(PDE={train_before[0]:.3e}, BC={train_before[1]:.3e}) | Val(PDE={val_before[0]:.3e}, BC={val_before[1]:.3e})")
    print(f"  After L-BFGS  -> Train(PDE={train_after[0]:.3e}, BC={train_after[1]:.3e}) | Val(PDE={val_after[0]:.3e}, BC={val_after[1]:.3e})")
    print(f"  Seed {seed} V2 finished in {elapsed:.1f}s (saved to {ckpt_dir})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 Phase B V2: stratified 3D PINN.")
    parser.add_argument("--verify-sampling", action="store_true", help="Verify V2 sampling without training.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    if args.verify_sampling:
        verify_v2_sampling(mesh_pts, mesh_tets, bnd_faces, bnd_normals)
        return

    print(f"Using device: {device}")
    # Validation set identical to V1
    val_pts = make_spacetime_set_3d(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, n_interior=5000, n_boundary=1000, seed=9000, device=device
    )

    for seed in args.seeds:
        train_seed_v2(seed, mesh_pts, mesh_tets, bnd_faces, bnd_normals, val_pts, device)


if __name__ == "__main__":
    main()
