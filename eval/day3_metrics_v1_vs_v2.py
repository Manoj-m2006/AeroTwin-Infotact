"""Compare Day 3 V1 vs V2 Seed 0 (or multiple seeds) against frozen P2 FEM reference."""

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day3_metrics import load_or_build_eval_ref
from pinn.day3_blade3d import FROZEN_P2_REF, Blade3DHeatPINN
from reference.fem3d import EVAL_TIMES


def eval_ckpt(
    ckpt_path: Path, eval_pts: np.ndarray, device: torch.device
) -> np.ndarray:
    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device)

    preds = np.zeros((len(EVAL_TIMES), len(eval_pts)), dtype=np.float64)
    with torch.no_grad():
        for i, t_val in enumerate(EVAL_TIMES):
            preds[i] = model(x_t, y_t, z_t, torch.full_like(x_t, t_val)).cpu().numpy().squeeze()
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Day 3 V1 vs V2 against frozen P2 FEM.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()
    ref_full = np.load(FROZEN_P2_REF)
    bnd_centroids = ref_full["points"][ref_full["bnd_faces"]].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)
    x, z = eval_pts[:, 0], eval_pts[:, 2]

    for seed in args.seeds:
        p_v1 = eval_ckpt(Path(f"pinn/checkpoints_day3/day3_seed{seed}_lbfgs.pt"), eval_pts, device)
        p_v2 = eval_ckpt(Path(f"pinn/checkpoints_day3_v2/day3_v2_seed{seed}_lbfgs.pt"), eval_pts, device)

        print(f"\n=== Seed {seed}: V1 vs V2 on 2,000 Common P2 Points ===")
        print("  t   | V1 Rel L2 | V2 Rel L2 | Delta   | V1 RMS  | V2 RMS  | V1 Max  | V2 Max")
        for i, t_val in enumerate(EVAL_TIMES):
            l1, r1, m1 = compute_errors(p_v1[i], theta_ref[i])
            l2, r2, m2 = compute_errors(p_v2[i], theta_ref[i])
            print(
                f"  {t_val:3.1f} | {l1:8.2f}% | {l2:8.2f}% | {l2-l1:+6.2f}% | "
                f"{r1:.5f} | {r2:.5f} | {m1:.5f} | {m2:.5f}"
            )

        print("\n  Regional & Depth Rel L2 (%) at t=0.1 (V1 -> V2):")
        for name, mask in (
            ("LE   (x<=0.15)       ", x <= 0.15),
            ("Mid  (0.15..0.85)    ", (x > 0.15) & (x < 0.85)),
            ("TE   (x>=0.85)       ", x >= 0.85),
            ("Caps (z<=0.05|>=1.95)", (z <= 0.05) | (z >= 1.95)),
            ("Mid-span             ", (z > 0.05) & (z < 1.95)),
            ("d <= 0.020           ", depths <= 0.020),
            ("0.020 < d <= 0.045   ", (depths > 0.020) & (depths <= 0.045)),
            ("d > 0.045            ", depths > 0.045),
        ):
            l1, _, _ = compute_errors(p_v1[0, mask], theta_ref[0, mask])
            l2, _, _ = compute_errors(p_v2[0, mask], theta_ref[0, mask])
            print(f"    {name} | {l1:6.2f}% -> {l2:6.2f}% ({l2-l1:+6.2f}%)")


if __name__ == "__main__":
    main()
