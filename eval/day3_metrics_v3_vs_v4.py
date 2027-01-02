"""Compare Day 3 V3 (4x64) vs V4 (5x128) against frozen P2 FEM on 2,000 common points."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_metrics import load_or_build_eval_ref
from pinn.day3_blade3d import FROZEN_P2_REF, Blade3DHeatPINN, grad
from reference.fem3d import EVAL_TIMES
from reference.fem3d_diagnose_quality import tet_grad_norm


def eval_ckpt_and_grads(
    ckpt_path: Path,
    width: int,
    depth: int,
    eval_pts: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model = Blade3DHeatPINN(width=width, depth=depth).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)

    preds = np.zeros((len(EVAL_TIMES), len(eval_pts)), dtype=np.float64)
    grads = np.zeros((len(EVAL_TIMES), len(eval_pts)), dtype=np.float64)
    for i, t_val in enumerate(EVAL_TIMES):
        pred_t = model(x_t, y_t, z_t, torch.full_like(x_t, t_val))
        gx = grad(pred_t, x_t).detach().numpy().squeeze()
        gy = grad(pred_t, y_t).detach().numpy().squeeze()
        gz = grad(pred_t, z_t).detach().numpy().squeeze()
        preds[i] = pred_t.detach().numpy().squeeze()
        grads[i] = np.sqrt(gx**2 + gy**2 + gz**2)
    return preds, grads


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Day 3 V3 vs V4 against frozen P2 FEM.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref_full["points"], ref_full["tets"], ref_full["bnd_faces"]
    bnd_centroids = mesh_pts[bnd_faces].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    _, nearest_tets = cKDTree(mesh_pts[mesh_tets].mean(axis=1)).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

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

    for seed in args.seeds:
        v3_ckpt = Path(f"pinn/checkpoints_day3_v3/day3_v3_seed{seed}_lbfgs.pt")
        v4_ckpt = Path(f"pinn/checkpoints_day3_v4/day3_v4_seed{seed}_lbfgs.pt")
        p_v4, g_v4 = eval_ckpt_and_grads(v4_ckpt, 128, 5, eval_pts, device)

        if v3_ckpt.exists():
            p_v3, g_v3 = eval_ckpt_and_grads(v3_ckpt, 64, 4, eval_pts, device)
            print(f"\n=== Seed {seed}: V3 (4x64) vs V4 (5x128) on 2,000 Common P2 Points ===")
            print("  t   | V3 Rel L2 | V4 Rel L2 | Delta   | V3 RMS  | V4 RMS  | V3 Max  | V4 Max")
        else:
            p_v3 = g_v3 = None
            print(f"\n=== Seed {seed}: V4 (5x128) Standalone Evaluation on 2,000 Common P2 Points (no V3 seed {seed}) ===")
            print("  t   | V4 Rel L2 | V4 RMS  | V4 Max")

        all_pass_v4 = True
        for i, t_val in enumerate(EVAL_TIMES):
            l4, r4, m4 = compute_errors(p_v4[i], theta_ref[i])
            if l4 >= 5.0:
                all_pass_v4 = False
            if p_v3 is not None:
                l3, r3, m3 = compute_errors(p_v3[i], theta_ref[i])
                print(
                    f"  {t_val:3.1f} | {l3:8.2f}% | {l4:8.2f}% | {l4-l3:+6.2f}% | "
                    f"{r3:.5f} | {r4:.5f} | {m3:.5f} | {m4:.5f}"
                )
            else:
                print(f"  {t_val:3.1f} | {l4:8.2f}% | {r4:.5f} | {m4:.5f}")

        for i, t_val in enumerate(EVAL_TIMES):
            if p_v3 is not None:
                print(f"\n  Regional, Depth & Signed Bias at t={t_val:.1f} (V3 -> V4):")
                print("    Group               | V3 L2   | V4 L2   | Delta   | V3 Bias   | V4 Bias")
                for name, mask in regions + depth_bands:
                    l3, _, _ = compute_errors(p_v3[i, mask], theta_ref[i, mask])
                    l4, _, _ = compute_errors(p_v4[i, mask], theta_ref[i, mask])
                    b3 = float(np.mean(p_v3[i, mask] - theta_ref[i, mask]))
                    b4 = float(np.mean(p_v4[i, mask] - theta_ref[i, mask]))
                    print(
                        f"    {name} | {l3:6.2f}% | {l4:6.2f}% | {l4-l3:+6.2f}% | {b3:+.6f} | {b4:+.6f}"
                    )
            else:
                print(f"\n  Regional, Depth & Signed Bias at t={t_val:.1f} (V4):")
                print("    Group               | V4 L2   | V4 RMS  | V4 Max  | V4 Bias")
                for name, mask in regions + depth_bands:
                    l4, r4, m4 = compute_errors(p_v4[i, mask], theta_ref[i, mask])
                    b4 = float(np.mean(p_v4[i, mask] - theta_ref[i, mask]))
                    print(f"    {name} | {l4:6.2f}% | {r4:.5f} | {m4:.5f} | {b4:+.6f}")

        print("\n  Spatial Gradient |grad(theta)| Comparison:")
        for i, t_val in enumerate(EVAL_TIMES):
            fem_g = tet_grad_norm(mesh_pts, mesh_tets, ref_full["theta_eval"][i])[nearest_tets]
            if g_v3 is not None:
                print(
                    f"    t={t_val:.1f} | FEM (med/p95/max)=({np.median(fem_g):.3f}/{np.percentile(fem_g,95):.3f}/{fem_g.max():.3f}) | "
                    f"V3=({np.median(g_v3[i]):.3f}/{np.percentile(g_v3[i],95):.3f}/{g_v3[i].max():.3f}) | "
                    f"V4=({np.median(g_v4[i]):.3f}/{np.percentile(g_v4[i],95):.3f}/{g_v4[i].max():.3f})"
                )
            else:
                print(
                    f"    t={t_val:.1f} | FEM (med/p95/max)=({np.median(fem_g):.3f}/{np.percentile(fem_g,95):.3f}/{fem_g.max():.3f}) | "
                    f"V4=({np.median(g_v4[i]):.3f}/{np.percentile(g_v4[i],95):.3f}/{g_v4[i].max():.3f})"
                )

        print(f"\n  V4 Seed {seed} Acceptance (< 5% at all 4 times): {'PASS' if all_pass_v4 else 'FAIL'}")


if __name__ == "__main__":
    main()
