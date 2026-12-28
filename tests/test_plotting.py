"""Smoke tests for diagnostic plotting utilities."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from eval.plotting import (
    plot_error_heatmap,
    plot_experiment_comparison,
    plot_loss_curves,
    plot_profile_comparison,
    plot_residual_heatmap,
)
from pinn.config import PhysicsConfig
from pinn.model import ConfigurableHeatPINN
from reference import solve_crank_nicolson

HAS_MPL = importlib.util.find_spec("matplotlib") is not None


def test_plotting_raises_helpful_error_when_matplotlib_missing() -> None:
    if HAS_MPL:
        pytest.skip("matplotlib is installed; missing-dependency check not applicable")
    with pytest.raises(ImportError, match="pip install matplotlib"):
        plot_loss_curves([{"step": 1, "total": 1.0, "pde": 0.5, "bc0": 0.3, "bc1": 0.2}], "out.png")


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_all_plots_generate_files(tmp_path: Path) -> None:
    physics = PhysicsConfig()
    ref = solve_crank_nicolson(nx=21, nt=20)
    model = ConfigurableHeatPINN(physics_config=physics)

    p1 = plot_profile_comparison(model, ref, tmp_path / "profiles.png", eval_times=[0.5, 1.0])
    p2 = plot_error_heatmap(model, ref, tmp_path / "error.png", nt_plot=11)
    p3 = plot_residual_heatmap(model, physics, tmp_path / "residual.png", nx=10, nt=10)
    p4 = plot_loss_curves(
        [{"step": 1, "total": 1.0, "pde": 0.5, "bc0": 0.3, "bc1": 0.2}],
        tmp_path / "loss.png",
        val_history=[{"step": 1, "total": 1.1}],
    )
    p5 = plot_experiment_comparison(
        [{"name": "a", "final_rel_l2_pct": 1.2}, {"name": "b", "final_rel_l2_pct": 0.3}],
        tmp_path / "cmp.png",
    )
    for p in (p1, p2, p3, p4, p5):
        assert p.exists() and p.stat().st_size > 0
