"""Read-only V2 Seed 0 diagnostic: Root vs Tip caps, signed bias, gradients, and worst points."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_metrics import load_or_build_eval_ref
from eval.day3_metrics_v1_vs_v2 import eval_ckpt
from geometry_3d.blade_simple import compute_boundary_faces_and_normals
from pinn.day3_blade3d import FROZEN_P2_REF, Blade3DHeatPINN, grad
from pinn.day3_blade3d_v2 import sample_3d_stratified_spatial_v2
from reference.fem3d import EVAL_TIMES
from reference.fem3d_diagnose_quality import tet_grad_norm


def main() -> None:
    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref_full["points"], ref_full["tets"], ref_full["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    bnd_centroids = mesh_pts[bnd_faces].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    # 1. V2 L-BFGS boundary sample distribution check
    sp_lb = sample_3d_stratified_spatial_v2(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000
    )
    zb = sp_lb["boundary"][:, 2]
    n_root_b = int(np.sum(zb < 1e-4))
    n_tip_b = int(np.sum(zb > 2.0 - 1e-4))
    print("=== 1. V2 L-BFGS Boundary Sample Distribution (Seed 0, N=2500) ===")
    print(f"  Root cap (z=0): {n_root_b} | Tip cap (z=2): {n_tip_b} | Skin: {len(zb) - n_root_b - n_tip_b}")

    # 2. Load V1 & V2 predictions
    p_v1 = eval_ckpt(Path("pinn/checkpoints_day3/day3_seed0_lbfgs.pt"), eval_pts, device)
    p_v2 = eval_ckpt(Path("pinn/checkpoints_day3_v2/day3_v2_seed0_lbfgs.pt"), eval_pts, device)

    regions = [
        ("LE       (x<=0.15)  ", x <= 0.15),
        ("Mid      (0.15..0.85)", (x > 0.15) & (x < 0.85)),
        ("TE       (x>=0.85)  ", x >= 0.85),
        ("Root Cap (z<=0.05)  ", z <= 0.05),
        ("Tip Cap  (z>=1.95)  ", z >= 1.95),
        ("Mid-span            ", (z > 0.05) & (z < 1.95)),
    ]
    depth_bands = [
        ("d <= 0.020          ", depths <= 0.020),
        ("0.020 < d <= 0.045  ", (depths > 0.020) & (depths <= 0.045)),
        ("d > 0.045           ", depths > 0.045),
    ]

    print("\n=== 2. V2 Regional & Depth Errors + Signed Bias at All 4 Times ===")
    for k, t_val in enumerate(EVAL_TIMES):
        rl2, rms, m_err = compute_errors(p_v2[k], theta_ref[k])
        print(f"\n  t = {t_val:.1f} | Global V2: Rel L2={rl2:.2f}%, RMS={rms:.5f}, Max={m_err:.5f}")
        print("    Region / Depth      | n    | V1 L2   | V2 L2   | V2 RMS  | V2 Bias (PINN-FEM)")
        for name, mask in regions + depth_bands:
            l1, _, _ = compute_errors(p_v1[k, mask], theta_ref[k, mask])
            l2, r2, _ = compute_errors(p_v2[k, mask], theta_ref[k, mask])
            bias = float(np.mean(p_v2[k, mask] - theta_ref[k, mask]))
            print(f"    {name} | {int(np.sum(mask)):4d} | {l1:6.2f}% | {l2:6.2f}% | {r2:.5f} | {bias:+.6f}")

    # 3. Top 10 worst-error points at t=0.1 for V2
    abs_err_01 = np.abs(p_v2[0] - theta_ref[0])
    top10 = np.argsort(abs_err_01)[-10:][::-1]
    print("\n=== 3. Top 10 Worst-Error Points for V2 at t=0.1 ===")
    print("  #  | (x, y, z)                 | depth  | FEM     | V2 PINN | Signed Err")
    for rank, idx in enumerate(top10, start=1):
        pt = eval_pts[idx]
        serr = float(p_v2[0, idx] - theta_ref[0, idx])
        print(
            f"  {rank:2d} | ({pt[0]:.4f}, {pt[1]:+.4f}, {pt[2]:.4f}) | {depths[idx]:.4f} | "
            f"{theta_ref[0, idx]:.5f} | {p_v2[0, idx]:.5f} | {serr:+.5f}"
        )

    # 4. FEM vs V2 PINN spatial gradients near Root/Tip caps vs Mid-span at t=0.1
    model_v2 = Blade3DHeatPINN(width=64, depth=4).to(device)
    model_v2.load_state_dict(
        torch.load(Path("pinn/checkpoints_day3_v2/day3_v2_seed0_lbfgs.pt"), map_location=device, weights_only=True)
    )
    model_v2.eval()
    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)
    t_t = torch.full_like(x_t, 0.1)
    pred_t = model_v2(x_t, y_t, z_t, t_t)
    gx = grad(pred_t, x_t).detach().numpy().squeeze()
    gy = grad(pred_t, y_t).detach().numpy().squeeze()
    gz = grad(pred_t, z_t).detach().numpy().squeeze()
    pinn_g = np.sqrt(gx**2 + gy**2 + gz**2)

    _, nearest_tets = cKDTree(mesh_pts[mesh_tets].mean(axis=1)).query(eval_pts)
    fem_g = tet_grad_norm(mesh_pts, mesh_tets, ref_full["theta_eval"][0])[nearest_tets]

    print("\n=== 4. Spatial Gradient Magnitude |grad(theta)| at t=0.1 (FEM vs V2 PINN) ===")
    for name, mask in (
        ("Root Cap (z<=0.05)", z <= 0.05),
        ("Tip Cap  (z>=1.95)", z >= 1.95),
        ("Mid-span          ", (z > 0.05) & (z < 1.95)),
    ):
        print(
            f"  {name} | FEM med={np.median(fem_g[mask]):.3f}, max={fem_g[mask].max():.3f} | "
            f"PINN med={np.median(pinn_g[mask]):.3f}, max={pinn_g[mask].max():.3f}"
        )


if __name__ == "__main__":
    main()
