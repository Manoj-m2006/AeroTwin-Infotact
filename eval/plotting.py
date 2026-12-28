"""Diagnostic visualization utilities for AeroTwin PINN runs.

``matplotlib`` is imported lazily so core numeric code and headless tests work
even when plotting libraries are not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from eval.metrics import evaluate_model_on_grid, interpolate_fd_at_time
from pinn.config import PhysicsConfig
from pinn.physics import pde_residual
from reference.fd1d import FDSolution

FieldFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _import_pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plotting. Install it with 'pip install matplotlib'."
        ) from exc
    return plt


def plot_profile_comparison(
    model: FieldFn,
    ref: FDSolution,
    out_path: str | Path,
    eval_times: list[float] | None = None,
    title: str = "1D Heat PINN vs FD Reference",
    device: torch.device | None = None,
) -> Path:
    """Plot PINN vs FD temperature profiles across selected time slices."""
    plt = _import_pyplot()
    times = eval_times if eval_times is not None else [0.1, 0.3, 0.6, float(ref.t[-1])]
    pred_slices = evaluate_model_on_grid(model, ref.x, np.array(times), device=device)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, t_val in enumerate(times):
        ref_curve = interpolate_fd_at_time(ref, float(t_val))
        (line,) = ax.plot(ref.x, ref_curve, label=f"t={t_val:.2g} (FD)")
        ax.plot(
            ref.x,
            pred_slices[i],
            "--",
            color=line.get_color(),
            label=f"t={t_val:.2g} (PINN)",
        )

    ax.set_xlabel("x")
    ax.set_ylabel("theta(x, t)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_error_heatmap(
    model: FieldFn,
    ref: FDSolution,
    out_path: str | Path,
    nt_plot: int = 101,
    title: str = "Absolute Error |theta_PINN - theta_FD|",
    device: torch.device | None = None,
) -> Path:
    """Save a 2D space-time heatmap of absolute error against the FD reference."""
    plt = _import_pyplot()
    t_eval = np.linspace(float(ref.t[0]), float(ref.t[-1]), nt_plot)
    pred_grid = evaluate_model_on_grid(model, ref.x, t_eval, device=device)
    ref_grid = np.stack([interpolate_fd_at_time(ref, float(tv)) for tv in t_eval], axis=0)
    abs_err = np.abs(pred_grid - ref_grid)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.pcolormesh(ref.x, t_eval, abs_err, shading="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="Absolute Error")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(title)

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_residual_heatmap(
    model: FieldFn,
    physics: PhysicsConfig,
    out_path: str | Path,
    nx: int = 80,
    nt: int = 80,
    title: str = "PDE Residual |dtheta/dt - Fo * d2theta/dx2|",
    device: torch.device | None = None,
) -> Path:
    """Save a 2D space-time heatmap of absolute PDE residuals."""
    plt = _import_pyplot()
    if device is None:
        if isinstance(model, torch.nn.Module):
            device = next(model.parameters()).device
        else:
            device = torch.device("cpu")

    xs = torch.linspace(physics.x_min, physics.x_max, nx, device=device)
    ts = torch.linspace(0.0, physics.t_max, nt, device=device)
    gt, gx = torch.meshgrid(ts, xs, indexing="ij")

    was_training = model.training if isinstance(model, torch.nn.Module) else False
    if isinstance(model, torch.nn.Module):
        model.eval()
    res = pde_residual(model, gx.reshape(-1, 1), gt.reshape(-1, 1), physics)
    res_grid = res.detach().abs().cpu().numpy().reshape(nt, nx)
    if isinstance(model, torch.nn.Module) and was_training:
        model.train()

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.pcolormesh(xs.cpu().numpy(), ts.cpu().numpy(), res_grid, shading="auto", cmap="inferno")
    fig.colorbar(im, ax=ax, label="|PDE Residual|")
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(title)

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_loss_curves(
    loss_history: list[dict[str, float | int | str]],
    out_path: str | Path,
    val_history: list[dict[str, float | int | str]] | None = None,
    title: str = "Training and Validation Physics Losses",
) -> Path:
    """Plot total and per-component loss convergence on a log scale."""
    plt = _import_pyplot()
    if not loss_history:
        raise ValueError("loss_history must not be empty")

    steps = [int(row["step"]) for row in loss_history]
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for key, label in (
        ("total", "Total"),
        ("pde", "PDE"),
        ("bc0", "Left BC"),
        ("bc1", "Right BC"),
    ):
        vals = [max(float(row[key]), 1e-16) for row in loss_history]
        ax.semilogy(steps, vals, label=f"Train {label}", alpha=0.85 if key == "total" else 0.65)

    if val_history:
        v_steps = [int(row["step"]) for row in val_history]
        v_total = [max(float(row["total"]), 1e-16) for row in val_history]
        ax.semilogy(v_steps, v_total, "ko--", markersize=4, label="Val Total")

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_experiment_comparison(
    runs: list[dict[str, Any]],
    out_path: str | Path,
    metric_key: str = "final_rel_l2_pct",
    ylabel: str = "Final Relative L2 Error (%)",
    title: str = "AeroTwin Experiment Comparison",
) -> Path:
    """Save a bar chart comparing a scalar metric across experiment runs."""
    plt = _import_pyplot()
    if not runs:
        raise ValueError("runs must not be empty")

    names = [str(r.get("name", f"run_{i}")) for i, r in enumerate(runs)]
    values = [float(r[metric_key]) for r in runs]

    fig, ax = plt.subplots(figsize=(max(6.0, 1.5 * len(names)), 4.5))
    bars = ax.bar(names, values)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path
