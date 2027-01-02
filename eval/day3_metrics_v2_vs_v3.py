"""Compare Day 3 V2 vs V3 against frozen P2 FEM reference on 2,000 common points."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_metrics import load_or_build_eval_ref
from eval.day3_metrics_v1_vs_v2 import eval_ckpt
from pinn.day3_blade3d import FROZEN_P2_REF
from reference.fem3d import EVAL_TIMES


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Day 3 V2 vs V3 against frozen P2 FEM.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    bnd_centroids = ref_full["points"][ref_full["bnd_faces"]].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    for seed in args.seeds:
        p_v2 = eval_ckpt(Path(f"pinn/checkpoints_day3_v2/day3_v2_seed{seed}_lbfgs.pt"), eval_pts, device)
        p_v3 = eval_ckpt(Path(f"pinn/checkpoints_day3_v3/day3_v3_seed{seed}_lbfgs.pt"), eval_pts, device)

        print(f"\n=== Seed {seed}: V2 vs V3 on 2,000 Common P2 Points ===")
        print("  t   | V2 Rel L2 | V3 Rel L2 | Delta   | V2 RMS  | V3 RMS  | V2 Max  | V3 Max")
        for i, t_val in enumerate(EVAL_TIMES):
            l2, r2, m2 = compute_errors(p_v2[i], theta_ref[i])
            l3, r3, m3 = compute_errors(p_v3[i], theta_ref[i])
            print(
                f"  {t_val:3.1f} | {l2:8.2f}% | {l3:8.2f}% | {l3-l2:+6.2f}% | "
                f"{r2:.5f} | {r3:.5f} | {m2:.5f} | {m3:.5f}"
            )

        print("\n  Regional & Depth Rel L2 (%) at t=0.1 (V2 -> V3):")
        for name, mask in (
            ("LE       (x<=0.15)  ", x <= 0.15),
            ("Mid      (0.15..0.85)", (x > 0.15) & (x < 0.85)),
            ("TE       (x>=0.85)  ", x >= 0.85),
            ("Root Cap (z<=0.05)  ", z <= 0.05),
            ("Tip Cap  (z>=1.95)  ", z >= 1.95),
            ("Mid-span            ", (z > 0.05) & (z < 1.95)),
            ("d <= 0.020          ", depths <= 0.020),
            ("0.020 < d <= 0.045  ", (depths > 0.020) & (depths <= 0.045)),
            ("d > 0.045           ", depths > 0.045),
        ):
            l2, _, _ = compute_errors(p_v2[0, mask], theta_ref[0, mask])
            l3, _, _ = compute_errors(p_v3[0, mask], theta_ref[0, mask])
            print(f"    {name} | {l2:6.2f}% -> {l3:6.2f}% ({l3-l2:+6.2f}%)")


if __name__ == "__main__":
    main()
