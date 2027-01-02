"""Read-only collector for V4 3-seed losses, regional errors, and Seed 1 t=0.1 analysis."""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_metrics import load_or_build_eval_ref
from eval.day3_metrics_v3_vs_v4 import eval_ckpt_and_grads
from pinn.day3_blade3d import FROZEN_P2_REF
from reference.fem3d import EVAL_TIMES

SEEDS = [0, 1, 2]


def main() -> None:
    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    mesh_pts, bnd_faces = ref_full["points"], ref_full["bnd_faces"]
    depths, _ = cKDTree(mesh_pts[bnd_faces].mean(axis=1)).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    regions = [
        ("LE       (x<=0.15)  ", x <= 0.15),
        ("Mid      (0.15..0.85)", (x > 0.15) & (x < 0.85)),
        ("TE       (x>=0.85)  ", x >= 0.85),
        ("Root Cap (z<=0.05)  ", z <= 0.05),
        ("Tip Cap  (z>=1.95)  ", z >= 1.95),
        ("Mid-span            ", (z > 0.05) & (z < 1.95)),
        ("d <= 0.020          ", depths <= 0.020),
        ("0.020 < d <= 0.045  ", (depths > 0.020) & (depths <= 0.045)),
        ("d > 0.045           ", depths > 0.045),
    ]

    print("=== 1. Training & Validation Losses Across Seeds 0, 1, 2 (V4) ===")
    for seed in SEEDS:
        l_npz = np.load(f"pinn/checkpoints_day3_v4/day3_v4_seed{seed}_losses.npz")
        tb, ta = l_npz["train_before"], l_npz["train_after"]
        vb, va = l_npz["val_before"], l_npz["val_after"]
        print(
            f"  Seed {seed} ({float(l_npz['elapsed_s']):6.1f}s) | "
            f"Before: Tr({tb[0]:.3e},{tb[1]:.3e}) Va({vb[0]:.3e},{vb[1]:.3e}) | "
            f"After: Tr({ta[0]:.3e},{ta[1]:.3e}) Va({va[0]:.3e},{va[1]:.3e})"
        )

    preds_by_seed = {}
    print("\n=== 2. Global Errors Across Seeds 0, 1, 2 ===")
    for seed in SEEDS:
        p, _ = eval_ckpt_and_grads(
            Path(f"pinn/checkpoints_day3_v4/day3_v4_seed{seed}_lbfgs.pt"), 128, 5, eval_pts, device
        )
        preds_by_seed[seed] = p
        row = " | ".join(
            f"t={EVAL_TIMES[k]:.1f}: {compute_errors(p[k], theta_ref[k])[0]:.2f}%"
            for k in range(4)
        )
        print(f"  Seed {seed}: {row}")

    print("\n=== 3. Regional & Depth Rel L2 (%) at t=0.1 Across Seeds 0, 1, 2 ===")
    print("  Group               | Seed 0  | Seed 1  | Seed 2  | Mean +/- Std")
    for name, mask in regions:
        vals = [compute_errors(preds_by_seed[s][0, mask], theta_ref[0, mask])[0] for s in SEEDS]
        arr = np.array(vals)
        print(
            f"  {name} | {vals[0]:6.2f}% | {vals[1]:6.2f}% | {vals[2]:6.2f}% | "
            f"{arr.mean():5.2f}% +/- {arr.std():4.2f}%"
        )

    # Seed 1 worst points at t=0.1
    err1 = preds_by_seed[1][0] - theta_ref[0]
    top5 = np.argsort(np.abs(err1))[-5:][::-1]
    print("\n=== 4. Seed 1 Top 5 Worst Errors at t=0.1 ===")
    for idx in top5:
        pt = eval_pts[idx]
        print(
            f"  ({pt[0]:.4f}, {pt[1]:+.4f}, {pt[2]:.4f}) depth={depths[idx]:.4f} | "
            f"FEM={theta_ref[0, idx]:.5f}, PINN={preds_by_seed[1][0, idx]:.5f}, err={err1[idx]:+.5f}"
        )


if __name__ == "__main__":
    main()
