"""Phase B: Evaluate 3D forward PINN checkpoints against frozen P2 FEM reference."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from geometry_3d.sampling_3d import points_inside_blade_3d
from pinn.day3_blade3d import FROZEN_P2_REF, Blade3DHeatPINN
from reference.fem3d import EVAL_TIMES
from reference.fem3d_p2 import interp_p2_fast
from reference.fem3d_spatial_convergence import make_common_3d_eval_points

EVAL_CACHE = Path("data/reference_3d/spatial_study/p2_cache/eval2000_graded_le005.npz")


def load_or_build_eval_ref() -> tuple[np.ndarray, np.ndarray]:
    """Load or compute P2 FEM values at 2,000 common interior points."""
    if EVAL_CACHE.exists():
        d = np.load(EVAL_CACHE)
        return d["eval_pts"], d["theta_ref"]

    eval_pts = make_common_3d_eval_points(n_pts=2000, seed=777)
    inside = points_inside_blade_3d(eval_pts)
    assert bool(np.all(inside)), "Evaluation points must all lie inside the 3D blade."

    ref = np.load(FROZEN_P2_REF)
    theta_ref, n_out, max_dist = interp_p2_fast(
        ref["points"], ref["tets"], ref["bnd_faces"], ref["theta_eval"], eval_pts
    )
    print(f"Prepared P2 evaluation set: {len(eval_pts)} points (outside={n_out}, max_dist={max_dist:.2e})")
    EVAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EVAL_CACHE, eval_pts=eval_pts, theta_ref=theta_ref)
    return eval_pts, theta_ref


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Day 3 3D PINN vs frozen P2 FEM.")
    parser.add_argument("--quick", action="store_true", help="Evaluate Stage 1 diagnostic checkpoints.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path("pinn/checkpoints_day3_diag" if args.quick else "pinn/checkpoints_day3")

    eval_pts, theta_ref = load_or_build_eval_ref()
    assert bool(np.all(points_inside_blade_3d(eval_pts))), "Eval points outside blade!"

    x_t = torch.tensor(eval_pts[:, 0:1], dtype=torch.float32, device=device)
    y_t = torch.tensor(eval_pts[:, 1:2], dtype=torch.float32, device=device)
    z_t = torch.tensor(eval_pts[:, 2:3], dtype=torch.float32, device=device)

    all_pass = True
    for seed in args.seeds:
        ckpt = ckpt_dir / f"day3_seed{seed}_lbfgs.pt"
        model = Blade3DHeatPINN(width=64, depth=4).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.eval()

        losses = np.load(ckpt_dir / f"day3_seed{seed}_losses.npz")
        print(f"\n=== Seed {seed} ({ckpt}) | runtime={float(losses['elapsed_s']):.1f}s ===")
        print("  t   | Rel L2 (%) | RMS      | Max Abs")
        with torch.no_grad():
            for i, t_val in enumerate(EVAL_TIMES):
                pred = model(x_t, y_t, z_t, torch.full_like(x_t, t_val)).cpu().numpy().squeeze()
                rl2, rms, m_err = compute_errors(pred, theta_ref[i])
                if rl2 >= 5.0:
                    all_pass = False
                print(f"  {t_val:3.1f} | {rl2:9.2f}% | {rms:.6f} | {m_err:.6f}")

    if not args.quick:
        print(f"\nTarget (< 5.00% Rel L2 at all 4 times): {'PASS' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
