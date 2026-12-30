"""Phase 4: Evaluate Day 2 2D airfoil PINN (seeds 0, 1, 2) against FEM reference."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pinn.day2_airfoil import AirfoilHeatPINN

EVAL_TIMES = [0.1, 0.3, 0.6, 1.0]
SEEDS = [0, 1, 2]


def compute_errors(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """Return (relative L2 %, RMS, max abs error)."""
    diff = pred - ref
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref) * 100.0)
    rms = float(np.sqrt(np.mean(diff**2)))
    max_err = float(np.max(np.abs(diff)))
    return rel_l2, rms, max_err


def eval_model_at_times(
    ckpt_path: Path,
    points: np.ndarray,
    times: np.ndarray,
    theta_fem: np.ndarray,
    device: torch.device,
) -> tuple[dict[float, tuple[float, float, float]], dict[float, np.ndarray]]:
    """Load a checkpoint and evaluate against FEM at EVAL_TIMES."""
    model = AirfoilHeatPINN(width=64, depth=4).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    x_t = torch.tensor(points[:, 0:1], dtype=torch.float32, device=device)
    y_t = torch.tensor(points[:, 1:2], dtype=torch.float32, device=device)

    metrics: dict[float, tuple[float, float, float]] = {}
    preds: dict[float, np.ndarray] = {}

    with torch.no_grad():
        for t_val in EVAL_TIMES:
            idx = int(round(t_val * (len(times) - 1)))
            t_tensor = torch.full_like(x_t, t_val)
            pred = model(x_t, y_t, t_tensor).cpu().numpy().squeeze()
            preds[t_val] = pred
            metrics[t_val] = compute_errors(pred, theta_fem[idx])

    return metrics, preds


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_tag = "cuda" if device.type == "cuda" else "cpu"
    print(f"Using device: {device}")

    ref = np.load("data/reference/fem_naca2412.npz")
    points = ref["points"]
    triangles = ref["triangles"]
    times = ref["times"]
    theta_fem = ref["theta"]

    ckpt_dir = Path("pinn/checkpoints")
    all_adam: dict[float, list[tuple[float, float, float]]] = {t: [] for t in EVAL_TIMES}
    all_lbfgs: dict[float, list[tuple[float, float, float]]] = {t: [] for t in EVAL_TIMES}
    seed0_preds: dict[float, np.ndarray] | None = None

    for seed in SEEDS:
        adam_metrics, _ = eval_model_at_times(
            ckpt_dir / f"day2_seed{seed}_adam.pt", points, times, theta_fem, device
        )
        lbfgs_metrics, lbfgs_preds = eval_model_at_times(
            ckpt_dir / f"day2_seed{seed}_lbfgs.pt", points, times, theta_fem, device
        )
        if seed == 0:
            seed0_preds = lbfgs_preds

        losses = np.load(ckpt_dir / f"day2_seed{seed}_losses.npz")
        tb = losses["train_before"]
        ta = losses["train_after"]
        vb = losses["val_before"]
        va = losses["val_after"]

        print(f"\n=== Seed {seed} (train time: {float(losses['elapsed_s']):.1f}s) ===")
        print(
            f"  Train losses | Before L-BFGS: PDE={tb[0]:.3e}, BC={tb[1]:.3e} | "
            f"After L-BFGS: PDE={ta[0]:.3e}, BC={ta[1]:.3e}"
        )
        print(
            f"  Val losses   | Before L-BFGS: PDE={vb[0]:.3e}, BC={vb[1]:.3e} | "
            f"After L-BFGS: PDE={va[0]:.3e}, BC={va[1]:.3e}"
        )
        print("  t   | Before L-BFGS (Rel L2 / RMS / Max)      | After L-BFGS (Rel L2 / RMS / Max)")
        for t_val in EVAL_TIMES:
            a_l2, a_rms, a_max = adam_metrics[t_val]
            l_l2, l_rms, l_max = lbfgs_metrics[t_val]
            all_adam[t_val].append((a_l2, a_rms, a_max))
            all_lbfgs[t_val].append((l_l2, l_rms, l_max))
            print(
                f"  {t_val:3.1f} | {a_l2:6.2f}% / {a_rms:.4f} / {a_max:.4f}       | "
                f"{l_l2:6.2f}% / {l_rms:.4f} / {l_max:.4f}"
            )

    print("\n=== Summary across seeds 0, 1, 2 (Mean +/- Std) ===")
    print("  t   | After L-BFGS Rel L2 (%) | RMS             | Max Error")
    all_pass = True
    for t_val in EVAL_TIMES:
        arr = np.array(all_lbfgs[t_val])
        l2_mean, l2_std = arr[:, 0].mean(), arr[:, 0].std()
        rms_mean, rms_std = arr[:, 1].mean(), arr[:, 1].std()
        max_mean, max_std = arr[:, 2].mean(), arr[:, 2].std()
        if np.any(arr[:, 0] >= 5.0):
            all_pass = False
        print(
            f"  {t_val:3.1f} | {l2_mean:6.2f}% +/- {l2_std:5.2f}%     | "
            f"{rms_mean:.4f} +/- {rms_std:.4f} | {max_mean:.4f} +/- {max_std:.4f}"
        )

    print(f"\nTarget (< 5.00% Rel L2 at all 4 times for all 3 seeds): {'PASS' if all_pass else 'FAIL'}")

    # Side-by-side FEM, PINN (Seed 0), and |PINN - FEM| maps with shared FEM/PINN color scale
    if seed0_preds is not None:
        triang = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
        fig, axes = plt.subplots(len(EVAL_TIMES), 3, figsize=(14, 9.5), sharex=True, sharey=True)

        for row, t_val in enumerate(EVAL_TIMES):
            idx = int(round(t_val * (len(times) - 1)))
            fem_vals = theta_fem[idx]
            pinn_vals = seed0_preds[t_val]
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
                axes[row, 0].set_title("FEM Reference")
                axes[row, 1].set_title("PINN (Seed 0, After L-BFGS)")
                axes[row, 2].set_title("|PINN - FEM|")

            for col in range(3):
                axes[row, col].set_aspect("equal")

        for col in range(3):
            axes[-1, col].set_xlabel("x / chord (chord = 0.05 m)")

        plt.tight_layout()
        out_plot = Path(f"eval/day2_comparison_{device_tag}.png")
        plt.savefig(out_plot, dpi=150)
        plt.close()
        print(f"Saved comparison plot to {out_plot}")


if __name__ == "__main__":
    main()
