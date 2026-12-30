"""Evaluate and compare Day 2 V1 vs V2 checkpoints on the finest FEM mesh (lc=0.0025, nt=3200)."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.day2_metrics import compute_errors
from eval.day2_metrics_refined import predict_at_points

EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]
SEEDS = [0, 1, 2]
FINEST_REF_PATH = Path("data/reference/refined_cache/fem_lc0.0025_nt3200.npz")


def evaluate_version(
    label: str,
    ckpt_pattern: str,
    pts_fine: np.ndarray,
    theta_fine: np.ndarray,
    te_mask: np.ndarray,
    device: torch.device,
) -> tuple[dict[int, dict[float, tuple[float, float, float, float]]], dict[int, dict[float, np.ndarray]], bool]:
    """Evaluate all 3 seeds of a version on pts_fine."""
    per_seed_metrics: dict[int, dict[float, tuple[float, float, float, float]]] = {}
    per_seed_preds: dict[int, dict[float, np.ndarray]] = {}
    all_pass = True

    print(f"\n=== {label} (on {len(pts_fine)} finest FEM nodes) ===")
    for seed in SEEDS:
        ckpt_path = Path(ckpt_pattern.format(seed=seed))
        preds = predict_at_points(ckpt_path, pts_fine, EVAL_TIMES, device)
        per_seed_preds[seed] = preds
        per_seed_metrics[seed] = {}

        print(f"\n  Seed {seed} ({ckpt_path}):")
        print("    t   | Rel L2 (%) | RMS      | Max Abs  | TE Rel L2 (%)")
        for i, t_val in enumerate(EVAL_TIMES):
            rel_l2, rms, max_err = compute_errors(preds[t_val], theta_fine[i])
            te_l2, _, _ = compute_errors(preds[t_val][te_mask], theta_fine[i][te_mask])
            if rel_l2 >= 5.0:
                all_pass = False
            per_seed_metrics[seed][t_val] = (rel_l2, rms, max_err, te_l2)
            print(
                f"    {t_val:3.1f} | {rel_l2:9.2f}% | {rms:.6f} | {max_err:.6f} | {te_l2:12.2f}%"
            )

    return per_seed_metrics, per_seed_preds, all_pass


def aggregate_stats(
    per_seed_metrics: dict[int, dict[float, tuple[float, float, float, float]]],
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Return mean and std arrays (4 metrics) across seeds for each time."""
    stats: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for t_val in EVAL_TIMES:
        arr = np.array([per_seed_metrics[s][t_val] for s in SEEDS], dtype=np.float64)
        stats[t_val] = (arr.mean(axis=0), arr.std(axis=0))
    return stats


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_tag = "cuda" if device.type == "cuda" else "cpu"
    print(f"Using device: {device}")

    fine_ref = np.load(FINEST_REF_PATH)
    pts_fine = fine_ref["points"]
    tris_fine = fine_ref["triangles"]
    theta_fine = fine_ref["theta_eval"]
    te_mask = pts_fine[:, 0] >= 0.90
    print(f"Loaded {FINEST_REF_PATH}: {len(pts_fine)} nodes ({int(np.sum(te_mask))} in TE x>=0.90)")

    v1_metrics, v1_preds, v1_pass = evaluate_version(
        "V1 (Uniform Sampling)",
        "pinn/checkpoints/day2_seed{seed}_lbfgs.pt",
        pts_fine,
        theta_fine,
        te_mask,
        device,
    )
    v2_metrics, v2_preds, v2_pass = evaluate_version(
        "V2 (Stratified Sampling)",
        "pinn/checkpoints_v2/day2_v2_seed{seed}_lbfgs.pt",
        pts_fine,
        theta_fine,
        te_mask,
        device,
    )

    v1_stats = aggregate_stats(v1_metrics)
    v2_stats = aggregate_stats(v2_metrics)

    print("\n=== Mean +/- Std Comparison: V1 vs V2 (Seeds 0, 1, 2) ===")
    print(
        "  t   | V1 Rel L2 (%)     | V2 Rel L2 (%)     | Delta L2 | "
        "V1 TE L2 (%)      | V2 TE L2 (%)      | Delta TE"
    )
    for t_val in EVAL_TIMES:
        m1, s1 = v1_stats[t_val]
        m2, s2 = v2_stats[t_val]
        d_l2 = m2[0] - m1[0]
        d_te = m2[3] - m1[3]
        print(
            f"  {t_val:3.1f} | {m1[0]:5.2f}% +/- {s1[0]:4.2f}% | "
            f"{m2[0]:5.2f}% +/- {s2[0]:4.2f}% | {d_l2:+7.2f}% | "
            f"{m1[3]:5.2f}% +/- {s1[3]:4.2f}% | "
            f"{m2[3]:5.2f}% +/- {s2[3]:4.2f}% | {d_te:+7.2f}%"
        )

    print("\n=== RMS & Max Abs Error Comparison (Mean +/- Std) ===")
    print("  t   | V1 RMS            | V2 RMS            | V1 Max Abs        | V2 Max Abs")
    for t_val in EVAL_TIMES:
        m1, s1 = v1_stats[t_val]
        m2, s2 = v2_stats[t_val]
        print(
            f"  {t_val:3.1f} | {m1[1]:.5f} +/- {s1[1]:.5f} | {m2[1]:.5f} +/- {s2[1]:.5f} | "
            f"{m1[2]:.5f} +/- {s1[2]:.5f} | {m2[2]:.5f} +/- {s2[2]:.5f}"
        )

    print(
        f"\nAcceptance Target (< 5.00% Rel L2 at all 4 times for all 3 seeds):\n"
        f"  V1: {'PASS' if v1_pass else 'FAIL'}\n"
        f"  V2: {'PASS' if v2_pass else 'FAIL'}"
    )

    # Plot 1: Error bar comparison (Rel L2 and TE Rel L2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    x_pos = np.arange(len(EVAL_TIMES))
    width = 0.35

    v1_l2_m = [v1_stats[t][0][0] for t in EVAL_TIMES]
    v1_l2_s = [v1_stats[t][1][0] for t in EVAL_TIMES]
    v2_l2_m = [v2_stats[t][0][0] for t in EVAL_TIMES]
    v2_l2_s = [v2_stats[t][1][0] for t in EVAL_TIMES]

    ax1.bar(x_pos - width / 2, v1_l2_m, width, yerr=v1_l2_s, capsize=4, label="V1")
    ax1.bar(x_pos + width / 2, v2_l2_m, width, yerr=v2_l2_s, capsize=4, label="V2")
    ax1.axhline(5.0, color="crimson", ls="--", lw=1.2, label="5% target")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"t={t:.1f}" for t in EVAL_TIMES])
    ax1.set_ylabel("Relative L2 Error (%)")
    ax1.set_title("Global Relative L2 (Mean +/- Std)")
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    v1_te_m = [v1_stats[t][0][3] for t in EVAL_TIMES]
    v1_te_s = [v1_stats[t][1][3] for t in EVAL_TIMES]
    v2_te_m = [v2_stats[t][0][3] for t in EVAL_TIMES]
    v2_te_s = [v2_stats[t][1][3] for t in EVAL_TIMES]

    ax2.bar(x_pos - width / 2, v1_te_m, width, yerr=v1_te_s, capsize=4, label="V1")
    ax2.bar(x_pos + width / 2, v2_te_m, width, yerr=v2_te_s, capsize=4, label="V2")
    ax2.axhline(5.0, color="crimson", ls="--", lw=1.2, label="5% target")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"t={t:.1f}" for t in EVAL_TIMES])
    ax2.set_ylabel("Trailing-Edge Relative L2 Error (%)")
    ax2.set_title("Trailing Edge x >= 0.90 (Mean +/- Std)")
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    err_plot = Path(f"eval/day2_v1_vs_v2_errors_{device_tag}.png")
    plt.savefig(err_plot, dpi=150)
    plt.close()

    # Plot 2: Spatial error maps for Seed 1 (|V1 - FEM| vs |V2 - FEM| with shared color scale)
    triang = mtri.Triangulation(pts_fine[:, 0], pts_fine[:, 1], tris_fine)
    fig, axes = plt.subplots(len(EVAL_TIMES), 3, figsize=(14, 9.5), sharex=True, sharey=True)
    for row, t_val in enumerate(EVAL_TIMES):
        fem_vals = theta_fine[row]
        err_v1 = np.abs(v1_preds[1][t_val] - fem_vals)
        err_v2 = np.abs(v2_preds[1][t_val] - fem_vals)

        emax = float(max(err_v1.max(), err_v2.max()))
        err_levels = np.linspace(0.0, emax, 32)

        cf_fem = axes[row, 0].tricontourf(triang, fem_vals, levels=32, cmap="inferno")
        cf_e1 = axes[row, 1].tricontourf(triang, err_v1, levels=err_levels, cmap="viridis")
        cf_e2 = axes[row, 2].tricontourf(triang, err_v2, levels=err_levels, cmap="viridis")

        fig.colorbar(cf_fem, ax=axes[row, 0], fraction=0.03, pad=0.02)
        fig.colorbar(cf_e1, ax=axes[row, 1], fraction=0.03, pad=0.02)
        fig.colorbar(cf_e2, ax=axes[row, 2], fraction=0.03, pad=0.02)

        axes[row, 0].set_ylabel(f"t={t_val:.1f}\ny / chord")
        if row == 0:
            axes[row, 0].set_title("Finest FEM Reference")
            axes[row, 1].set_title("Seed 1 |V1 - FEM|")
            axes[row, 2].set_title("Seed 1 |V2 - FEM|")
        for col in range(3):
            axes[row, col].set_aspect("equal")

    for col in range(3):
        axes[-1, col].set_xlabel("x / chord (chord = 0.05 m)")

    plt.tight_layout()
    map_plot = Path(f"eval/day2_v1_vs_v2_maps_{device_tag}.png")
    plt.savefig(map_plot, dpi=150)
    plt.close()

    print(f"\nSaved plots to {err_plot} and {map_plot}")


if __name__ == "__main__":
    main()
