"""Evaluate saved Day 2 PINN checkpoints against the finest FEM reference (lc=0.0025, nt=3200)."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from pinn.day2_airfoil import AirfoilHeatPINN
from reference.fem2d_convergence_refined import interp_with_boundary_fallback

EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]
SEEDS = [0, 1, 2]
FINEST_REF_PATH = Path("data/reference/refined_cache/fem_lc0.0025_nt3200.npz")
ORIG_REF_PATH = Path("data/reference/fem_naca2412.npz")


def predict_at_points(
    ckpt_path: Path,
    points: np.ndarray,
    eval_times: list[float],
    device: torch.device,
) -> dict[float, np.ndarray]:
    """Load saved PINN checkpoint and predict at given spatial points and times."""
    model = AirfoilHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    x_t = torch.tensor(points[:, 0:1], dtype=torch.float32, device=device)
    y_t = torch.tensor(points[:, 1:2], dtype=torch.float32, device=device)

    preds: dict[float, np.ndarray] = {}
    with torch.no_grad():
        for t_val in eval_times:
            t_tensor = torch.full_like(x_t, t_val)
            preds[t_val] = model(x_t, y_t, t_tensor).cpu().numpy().squeeze()
    return preds


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_tag = "cuda" if device.type == "cuda" else "cpu"
    print(f"Using device: {device}")

    fine_ref = np.load(FINEST_REF_PATH)
    pts_fine = fine_ref["points"]
    tris_fine = fine_ref["triangles"]
    theta_fine = fine_ref["theta_eval"]  # (4, N_fine) aligned with EVAL_TIMES
    te_fine = pts_fine[:, 0] >= 0.90

    orig_ref = np.load(ORIG_REF_PATH)
    pts_orig = orig_ref["points"]
    times_orig = orig_ref["times"]
    theta_orig = orig_ref["theta"][
        [int(round(t * (len(times_orig) - 1))) for t in EVAL_TIMES]
    ]

    print(
        f"\nFinest FEM reference: {FINEST_REF_PATH}\n"
        f"  Evaluation points: {len(pts_fine)} nodes ({int(np.sum(te_fine))} in TE x>=0.90)\n"
        f"  Interpolation / boundary projection needed on finest mesh nodes: NONE (0 points)"
    )

    # Interpolate finest FEM onto original 1091 points for reference-difference & Table 2
    theta_fine_on_orig, n_out, max_dist = interp_with_boundary_fallback(
        pts_fine, tris_fine, theta_fine, pts_orig
    )
    print(
        f"\n=== Reference Difference: Old (lc=0.01, nt=400) vs New (lc=0.0025, nt=3200) "
        f"on Original {len(pts_orig)} Points ==="
    )
    print(f"  Projection check: inside={len(pts_orig) - n_out}/{len(pts_orig)}, outside={n_out}, max_dist={max_dist:.3e} chord")
    print("  t   | Rel L2 (%) | RMS Abs Diff | Max Abs Diff")
    for i, t_val in enumerate(EVAL_TIMES):
        rel_l2, rms, max_err = compute_errors(theta_orig[i], theta_fine_on_orig[i])
        print(f"  {t_val:3.1f} | {rel_l2:9.4f}% | {rms:12.6f} | {max_err:12.6f}")

    ckpt_dir = Path("pinn/checkpoints")
    fine_metrics_all: dict[float, list[tuple[float, float, float]]] = {t: [] for t in EVAL_TIMES}
    fine_te_all: dict[float, list[tuple[float, float, float]]] = {t: [] for t in EVAL_TIMES}
    new_on_orig_all: dict[float, list[float]] = {t: [] for t in EVAL_TIMES}
    old_on_orig_all: dict[float, list[float]] = {t: [] for t in EVAL_TIMES}
    seed0_fine_preds: dict[float, np.ndarray] | None = None

    print("\n=== Table 1 (PRIMARY): Saved PINNs vs Finest Reference on Finest Mesh Nodes ===")
    all_pass = True

    for seed in SEEDS:
        ckpt_path = ckpt_dir / f"day2_seed{seed}_lbfgs.pt"
        preds_fine = predict_at_points(ckpt_path, pts_fine, EVAL_TIMES, device)
        preds_orig = predict_at_points(ckpt_path, pts_orig, EVAL_TIMES, device)
        if seed == 0:
            seed0_fine_preds = preds_fine

        print(f"\nSeed {seed}:")
        print("  t   | Rel L2 (%) | RMS      | Max Abs  | TE Rel L2 (%) | TE RMS   | TE Max")
        for i, t_val in enumerate(EVAL_TIMES):
            rel_l2, rms, max_err = compute_errors(preds_fine[t_val], theta_fine[i])
            te_l2, te_rms, te_max = compute_errors(
                preds_fine[t_val][te_fine], theta_fine[i][te_fine]
            )
            if rel_l2 >= 5.0:
                all_pass = False

            fine_metrics_all[t_val].append((rel_l2, rms, max_err))
            fine_te_all[t_val].append((te_l2, te_rms, te_max))

            new_orig_l2, _, _ = compute_errors(preds_orig[t_val], theta_fine_on_orig[i])
            old_orig_l2, _, _ = compute_errors(preds_orig[t_val], theta_orig[i])
            new_on_orig_all[t_val].append(new_orig_l2)
            old_on_orig_all[t_val].append(old_orig_l2)

            print(
                f"  {t_val:3.1f} | {rel_l2:9.2f}% | {rms:.6f} | {max_err:.6f} | "
                f"{te_l2:12.2f}% | {te_rms:.6f} | {te_max:.6f}"
            )

    print("\n=== Summary on Finest Mesh Nodes (Mean +/- Std across Seeds 0, 1, 2) ===")
    print("  t   | Rel L2 (%)          | RMS                 | Max Abs             | TE Rel L2 (%)")
    for t_val in EVAL_TIMES:
        arr = np.array(fine_metrics_all[t_val])
        te_arr = np.array(fine_te_all[t_val])
        print(
            f"  {t_val:3.1f} | {arr[:,0].mean():5.2f}% +/- {arr[:,0].std():5.2f}% | "
            f"{arr[:,1].mean():.5f} +/- {arr[:,1].std():.5f} | "
            f"{arr[:,2].mean():.5f} +/- {arr[:,2].std():.5f} | "
            f"{te_arr[:,0].mean():5.2f}% +/- {te_arr[:,0].std():5.2f}%"
        )

    print(
        f"\nAcceptance Target (< 5.00% Rel L2 at all 4 times for all 3 seeds on finest nodes): "
        f"{'PASS' if all_pass else 'FAIL'}"
    )

    print("\n=== Table 2: Separating Reference Effect vs Point-Set Effect (Mean Rel L2 % across Seeds 0,1,2) ===")
    print("  t   | Old Ref + Old 1091 | New Ref + Old 1091 | New Ref + Finest Nodes")
    for t_val in EVAL_TIMES:
        old_m = float(np.mean(old_on_orig_all[t_val]))
        new_orig_m = float(np.mean(new_on_orig_all[t_val]))
        new_fine_m = float(np.mean([m[0] for m in fine_metrics_all[t_val]]))
        print(f"  {t_val:3.1f} | {old_m:17.2f}% | {new_orig_m:17.2f}% | {new_fine_m:21.2f}%")

    # Save new comparison plot without overwriting eval/day2_comparison_cpu.png
    if seed0_fine_preds is not None:
        triang = mtri.Triangulation(pts_fine[:, 0], pts_fine[:, 1], tris_fine)
        fig, axes = plt.subplots(len(EVAL_TIMES), 3, figsize=(14, 9.5), sharex=True, sharey=True)

        for row, t_val in enumerate(EVAL_TIMES):
            fem_vals = theta_fine[row]
            pinn_vals = seed0_fine_preds[t_val]
            err_vals = np.abs(pinn_vals - fem_vals)

            vmin = float(min(fem_vals.min(), pinn_vals.min()))
            vmax = float(max(fem_vals.max(), pinn_vals.max()))
            levels = np.linspace(vmin, vmax, 32)

            cf_fem = axes[row, 0].tricontourf(triang, fem_vals, levels=levels, cmap="inferno")
            cf_pinn = axes[row, 1].tricontourf(triang, pinn_vals, levels=levels, cmap="inferno")
            cf_err = axes[row, 2].tricontourf(triang, err_vals, levels=32, cmap="viridis")

            fig.colorbar(cf_fem, ax=axes[row, 0], fraction=0.03, pad=0.02)
            fig.colorbar(cf_pinn, ax=axes[row, 1], fraction=0.03, pad=0.02)
            fig.colorbar(cf_err, ax=axes[row, 2], fraction=0.03, pad=0.02)

            axes[row, 0].set_ylabel(f"t={t_val:.1f}\ny / chord")
            if row == 0:
                axes[row, 0].set_title("Finest FEM (lc=0.0025, nt=3200)")
                axes[row, 1].set_title("PINN (Seed 0, After L-BFGS)")
                axes[row, 2].set_title("|PINN - FEM|")

            for col in range(3):
                axes[row, col].set_aspect("equal")

        for col in range(3):
            axes[-1, col].set_xlabel("x / chord (chord = 0.05 m)")

        plt.tight_layout()
        out_plot = Path(f"eval/day2_comparison_refined_{device_tag}.png")
        plt.savefig(out_plot, dpi=150)
        plt.close()
        print(f"\nSaved refined comparison plot to {out_plot}")


if __name__ == "__main__":
    main()
