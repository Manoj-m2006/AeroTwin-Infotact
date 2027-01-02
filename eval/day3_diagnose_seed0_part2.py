"""Read-only Seed 0 Part 2 diagnostic: training point counts, signed bias, and gradients."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day3_metrics import load_or_build_eval_ref
from geometry_3d.blade_simple import compute_boundary_faces_and_normals
from pinn.day3_blade3d import (
    FROZEN_P2_REF,
    Blade3DHeatPINN,
    grad,
    make_spacetime_set_3d,
    sample_3d_stratified_spatial,
)
from reference.fem3d import EVAL_TIMES
from reference.fem3d_diagnose_quality import tet_grad_norm


def report_point_counts(
    label: str,
    xf: np.ndarray,
    yf: np.ndarray,
    zf: np.ndarray,
    tf: np.ndarray,
    xb: np.ndarray,
    yb: np.ndarray,
    zb: np.ndarray,
    tb: np.ndarray,
    tree: cKDTree,
) -> None:
    f_pts = np.column_stack([xf, yf, zf])
    depths, _ = tree.query(f_pts)
    print(f"\n=== Training Point Distribution: {label} (N_int={len(xf)}, N_bnd={len(xb)}) ===")
    print(
        f"  Interior X: LE(<=0.15)={int(np.sum(xf<=0.15))}, "
        f"Mid={int(np.sum((xf>0.15)&(xf<0.85)))}, TE(>=0.85)={int(np.sum(xf>=0.85))}"
    )
    print(
        f"  Interior Depth: d<=0.020={int(np.sum(depths<=0.020))}, "
        f"0.020..0.045={int(np.sum((depths>0.020)&(depths<=0.045)))}, "
        f"d>0.045={int(np.sum(depths>0.045))}"
    )
    print(
        f"  Boundary X: LE(<=0.15)={int(np.sum(xb<=0.15))}, "
        f"Mid={int(np.sum((xb>0.15)&(xb<0.85)))}, TE(>=0.85)={int(np.sum(xb>=0.85))}"
    )
    root_n = int(np.sum(zb < 1e-4))
    tip_n = int(np.sum(zb > 2.0 - 1e-4))
    print(
        f"  Boundary Faces: Root(z=0)={root_n}, Tip(z=2)={tip_n}, Skin={len(xb)-root_n-tip_n}"
    )
    print(
        f"  Time t (Int): [0,0.1]={int(np.sum(tf<=0.1))}, (0.1,0.2]={int(np.sum((tf>0.1)&(tf<=0.2)))}, "
        f"(0.2,1]={int(np.sum(tf>0.2))}"
    )
    print(
        f"  Time t (Bnd): [0,0.1]={int(np.sum(tb<=0.1))}, (0.1,0.2]={int(np.sum((tb>0.1)&(tb<=0.2)))}, "
        f"(0.2,1]={int(np.sum(tb>0.2))}"
    )


def main() -> None:
    device = torch.device("cpu")
    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    bnd_centroids = mesh_pts[bnd_faces].mean(axis=1)
    tree = cKDTree(bnd_centroids)

    # 1. Exact Seed 0 L-BFGS fixed batch (seed=2000) and Adam pool (seed=1000)
    lb = make_spacetime_set_3d(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 15000, 2500, seed=2000, device=device
    )
    report_point_counts(
        "L-BFGS Fixed Batch (Seed 0)",
        lb["x_f"].numpy().squeeze(),
        lb["y_f"].numpy().squeeze(),
        lb["z_f"].numpy().squeeze(),
        lb["t_f"].numpy().squeeze(),
        lb["x_b"].numpy().squeeze(),
        lb["y_b"].numpy().squeeze(),
        lb["z_b"].numpy().squeeze(),
        lb["t_b"].numpy().squeeze(),
        tree,
    )

    adam_pool = sample_3d_stratified_spatial(
        mesh_pts, mesh_tets, bnd_faces, bnd_normals, 40000, 8000, seed=1000
    )
    rng_t = np.random.default_rng(1000)
    t_af = np.where(rng_t.random(40000) < 0.5, rng_t.uniform(0.0, 0.2, 40000), rng_t.uniform(0.2, 1.0, 40000))
    t_ab = np.where(rng_t.random(8000) < 0.5, rng_t.uniform(0.0, 0.2, 8000), rng_t.uniform(0.2, 1.0, 8000))
    report_point_counts(
        "Adam Spatial Pool (Seed 0)",
        adam_pool["interior"][:, 0],
        adam_pool["interior"][:, 1],
        adam_pool["interior"][:, 2],
        t_af,
        adam_pool["boundary"][:, 0],
        adam_pool["boundary"][:, 1],
        adam_pool["boundary"][:, 2],
        t_ab,
        tree,
    )

    # 2. Signed prediction bias (PINN - FEM) & spatial gradients
    eval_pts, theta_ref = load_or_build_eval_ref()
    depths, _ = tree.query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    ckpt = Path("pinn/checkpoints_day3/day3_seed0_lbfgs.pt")
    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)

    masks = [
        ("Global             ", np.ones(len(eval_pts), dtype=bool)),
        ("LE  (x<=0.15)      ", x <= 0.15),
        ("Mid (0.15..0.85)   ", (x > 0.15) & (x < 0.85)),
        ("TE  (x>=0.85)      ", x >= 0.85),
        ("Caps (z<=0.05|>=1.95)", (z <= 0.05) | (z >= 1.95)),
        ("Mid-span           ", (z > 0.05) & (z < 1.95)),
        ("d <= 0.020         ", depths <= 0.020),
        ("0.020 < d <= 0.045 ", (depths > 0.020) & (depths <= 0.045)),
        ("d > 0.045          ", depths > 0.045),
    ]

    print("\n=== Signed Bias mean(PINN - FEM) by Region & Depth ===")
    print("  Region               | t=0.1     | t=0.3     | t=0.6     | t=1.0")
    preds_all = []
    pinn_grads_all = []
    for k, t_val in enumerate(EVAL_TIMES):
        t_t = torch.full_like(x_t, t_val)
        pred_t = model(x_t, y_t, z_t, t_t)
        gx = grad(pred_t, x_t).detach().numpy().squeeze()
        gy = grad(pred_t, y_t).detach().numpy().squeeze()
        gz = grad(pred_t, z_t).detach().numpy().squeeze()
        pinn_grads_all.append(np.sqrt(gx**2 + gy**2 + gz**2))
        preds_all.append(pred_t.detach().numpy().squeeze())

    for name, mask in masks:
        biases = [float(np.mean(preds_all[k][mask] - theta_ref[k][mask])) for k in range(4)]
        print(
            f"  {name} | {biases[0]:+.6f} | {biases[1]:+.6f} | {biases[2]:+.6f} | {biases[3]:+.6f}"
        )

    # 3. Spatial gradient comparison: FEM (vertex P1 tet grad) vs PINN at t=0.1 and t=1.0
    tet_tree = cKDTree(mesh_pts[mesh_tets].mean(axis=1))
    _, nearest_tets = tet_tree.query(eval_pts)
    print("\n=== Spatial Gradient Magnitude |grad(theta)| (FEM vs PINN) ===")
    for k, t_val in [(0, 0.1), (3, 1.0)]:
        fem_g = tet_grad_norm(mesh_pts, mesh_tets, ref["theta_eval"][k])[nearest_tets]
        pinn_g = pinn_grads_all[k]
        print(
            f"  t={t_val:.1f} | FEM median={np.median(fem_g):.3f}, p95={np.percentile(fem_g, 95):.3f}, max={fem_g.max():.3f} | "
            f"PINN median={np.median(pinn_g):.3f}, p95={np.percentile(pinn_g, 95):.3f}, max={pinn_g.max():.3f}"
        )


if __name__ == "__main__":
    main()
