"""Read-only Seed 0 error diagnosis: regional, depth-wise, and field stats vs frozen P2 FEM."""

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


def main() -> None:
    device = torch.device("cpu")
    eval_pts, theta_ref = load_or_build_eval_ref()

    ref_full = np.load(FROZEN_P2_REF)
    bnd_centroids = ref_full["points"][ref_full["bnd_faces"]].mean(axis=1)
    depths, _ = cKDTree(bnd_centroids).query(eval_pts)

    ckpt = Path("pinn/checkpoints_day3/day3_seed0_lbfgs.pt")
    model = Blade3DHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device)

    x, z = eval_pts[:, 0], eval_pts[:, 2]
    regions = [
        ("LE   (x<=0.15)       ", x <= 0.15),
        ("Mid  (0.15..0.85)    ", (x > 0.15) & (x < 0.85)),
        ("TE   (x>=0.85)       ", x >= 0.85),
        ("Caps (z<=0.05|>=1.95)", (z <= 0.05) | (z >= 1.95)),
        ("Mid-span             ", (z > 0.05) & (z < 1.95)),
    ]
    depth_bands = [
        ("d <= 0.020           ", depths <= 0.020),
        ("0.020 < d <= 0.045   ", (depths > 0.020) & (depths <= 0.045)),
        ("d > 0.045            ", depths > 0.045),
    ]

    for i, t_val in enumerate(EVAL_TIMES):
        with torch.no_grad():
            pred = model(x_t, y_t, z_t, torch.full_like(x_t, t_val)).cpu().numpy().squeeze()
        ref = theta_ref[i]
        rl2, rms, m_err = compute_errors(pred, ref)

        print(f"\n=== t = {t_val:.1f} | Global: Rel L2={rl2:.2f}%, RMS={rms:.5f}, Max={m_err:.5f} ===")
        print(
            f"  FEM  [min, mean, max] = [{ref.min():+.5f}, {ref.mean():.5f}, {ref.max():.5f}]"
        )
        print(
            f"  PINN [min, mean, max] = [{pred.min():+.5f}, {pred.mean():.5f}, {pred.max():.5f}]"
        )

        print("  By region:")
        for name, mask in regions:
            r_l2, r_rms, r_max = compute_errors(pred[mask], ref[mask])
            print(f"    {name} (n={int(np.sum(mask)):4d}) | Rel L2={r_l2:6.2f}% | RMS={r_rms:.5f} | Max={r_max:.5f}")

        print("  By depth from surface:")
        for name, mask in depth_bands:
            d_l2, d_rms, d_max = compute_errors(pred[mask], ref[mask])
            print(f"    {name} (n={int(np.sum(mask)):4d}) | Rel L2={d_l2:6.2f}% | RMS={d_rms:.5f} | Max={d_max:.5f}")

        if t_val == 0.1:
            abs_err = np.abs(pred - ref)
            top5 = np.argsort(abs_err)[-5:][::-1]
            print("  Top 5 worst points at t=0.1:")
            for idx in top5:
                p = eval_pts[idx]
                print(
                    f"    ({p[0]:.4f}, {p[1]:+.4f}, {p[2]:.4f}) depth={depths[idx]:.4f} | "
                    f"FEM={ref[idx]:.5f}, PINN={pred[idx]:.5f}, |err|={abs_err[idx]:.5f}"
                )


if __name__ == "__main__":
    main()
