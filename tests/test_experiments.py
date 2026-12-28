"""Unit tests for experiment tracking and comparison reporting."""

from __future__ import annotations

import json
from pathlib import Path

from eval.metrics import evaluate_against_reference
from pinn.config import ExperimentConfig, ModelConfig, SamplingConfig, TrainingConfig
from pinn.experiments import (
    ExperimentTracker,
    generate_comparison_report,
    load_experiment_runs,
)
from pinn.trainer import PINNTrainer
from reference import solve_crank_nicolson


def test_experiment_tracker_and_comparison_report(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    tracker = ExperimentTracker(runs_root)
    ref = solve_crank_nicolson(nx=21, nt=20)

    for name, seed, steps in (("run_short", 0, 10), ("run_longer", 1, 25)):
        cfg = ExperimentConfig(
            name=name,
            model=ModelConfig(width=8, depth=1),
            sampling=SamplingConfig(n_f=32, n_b=16, val_nx=6, val_nt=6, val_nb=8),
            training=TrainingConfig(seed=seed, device="cpu", steps=steps, eval_every=10),
        )
        result = PINNTrainer(cfg).fit()
        metrics = evaluate_against_reference(
            result.model, ref, cfg.physics, eval_times=[0.5, 1.0], residual_nx=6, residual_nt=6
        )
        run_dir = tracker.record_run(result, eval_metrics=metrics)
        assert (run_dir / "checkpoint.pt").exists()
        assert (run_dir / "config.json").exists()
        assert (run_dir / "metrics.json").exists()
        assert (run_dir / "loss_history.csv").exists()
        assert (run_dir / "val_history.csv").exists()

    loaded = load_experiment_runs(runs_root)
    assert len(loaded) == 2
    # Should be sorted ascending by final_rel_l2_pct
    assert loaded[0]["final_rel_l2_pct"] <= loaded[1]["final_rel_l2_pct"]

    md_path = tmp_path / "report.md"
    csv_path = tmp_path / "report.csv"
    md = generate_comparison_report(loaded, markdown_path=md_path, csv_path=csv_path)
    assert "Final Rel L2 (%)" in md
    assert md_path.exists() and csv_path.exists()

    # Check JSON readability of saved metrics
    first_metrics = json.loads((runs_root / loaded[0]["run_dir"] / "metrics.json").read_text())
    assert "final_rel_l2_pct" in first_metrics
