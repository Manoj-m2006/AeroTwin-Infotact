"""Evaluate V5 checkpoints (Seeds 0, 1, 2) against frozen P2 FEM + Robin bias check."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_audit_v2_bc_residuals import eval_bc_group
from eval.day3_metrics import load_or_build_eval_ref
from geometry_3d.blade_simple import SPAN_SCALED, compute_boundary_faces_and_normals
from geometry_3d.sampling_3d import sample_boundary_points_3d
from pinn.day3_blade3d import FROZEN_P2_REF
from pinn.day3_blade3d_v5 import Blade3DHeatPINNV5
from reference.fem3d import EVAL_TIMES

T_BIAS = [0.095, 0.1, 0.105]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Day 3 V5 against frozen P2 FEM.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref = np.load(FROZEN_P2_REF)
    mesh_pts, mesh_tets, bnd_faces = ref["points"], ref["tets"], ref["bnd_faces"]
    _, _, bnd_normals = compute_boundary_faces_and_normals(mesh_pts, mesh_tets)

    face_c = mesh_pts[bnd_faces].mean(axis=1)
    root_mask = (np.abs(face_c[:, 2]) < 1e-6) & (bnd_normals[:, 2] < -0.999)
    tip_mask = (np.abs(face_c[:, 2] - SPAN_SCALED) < 1e-6) & (bnd_normals[:, 2] > 0.999)
    skin_mask = ~(root_mask | tip_mask)

    rng = np.random.default_rng(54321)
    p_root, n_root = sample_boundary_points_3d(mesh_pts, bnd_faces[root_mask], bnd_normals[root_mask], 400, rng)
    p_tip, n_tip = sample_boundary_points_3d(mesh_pts, bnd_faces[tip_mask], bnd_normals[tip_mask], 400, rng)
    p_skin, n_skin = sample_boundary_points_3d(mesh_pts, bnd_faces[skin_mask], bnd_normals[skin_mask], 800, rng)

    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32)

    all_l2: dict[float, list[float]] = {t: [] for t in EVAL_TIMES}
    all_pass = True

    for seed in args.seeds:
        ckpt = Path(f"pinn/checkpoints_day3_v5/day3_v5_seed{seed}_lbfgs.pt")
        model = Blade3DHeatPINNV5(width=128, depth=5).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()

        losses = np.load(f"pinn/checkpoints_day3_v5/day3_v5_seed{seed}_losses.npz")
        print(f"\n=== Seed {seed} V5 (runtime={float(losses['elapsed_s']):.1f}s) ===")
        print("  t   | Rel L2 (%) | RMS      | Max Abs")
        with torch.no_grad():
            for i, t_val in enumerate(EVAL_TIMES):
                pred = model(x_t, y_t, z_t, torch.full_like(x_t, t_val)).numpy().squeeze()
                rl2, rms, m_err = compute_errors(pred, theta_ref[i])
                all_l2[t_val].append(rl2)
                if rl2 >= 5.0:
                    all_pass = False
                print(f"  {t_val:3.1f} | {rl2:9.2f}% | {rms:.6f} | {m_err:.6f}")

        print("  Signed Mean Robin Residual (t = 0.095, 0.100, 0.105):")
        for fname, bp, bn in [("Root", p_root, n_root), ("Tip ", p_tip, n_tip), ("Skin", p_skin, n_skin)]:
            vals = [
                float(np.mean(eval_bc_group(model, bp, bn, np.full(len(bp), tv), device)["res"]))
                for tv in T_BIAS
            ]
            print(f"    {fname}: 0.095={vals[0]:+.4f} | 0.100={vals[1]:+.4f} | 0.105={vals[2]:+.4f}")

    if len(args.seeds) > 1:
        print("\n=== V5 Multi-Seed Summary (Rel L2 %) ===")
        for t_val in EVAL_TIMES:
            arr = np.array(all_l2[t_val])
            print(
                f"  t={t_val:.1f} | Mean={arr.mean():.2f}% +/- {arr.std():.2f}% | "
                f"Min={arr.min():.2f}% | Max={arr.max():.2f}%"
            )

    print(f"\nTarget (< 5.00% Rel L2 at all 4 times for all tested seeds): {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
