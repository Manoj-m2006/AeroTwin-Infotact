"""End-to-end unit tests for the AeroTwinSimulator Python API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from api import AeroTwinSimulator
from pinn.config import ExperimentConfig, ModelConfig, SamplingConfig, TrainingConfig
from reference import solve_crank_nicolson


def test_simulator_end_to_end_train_eval_save_load(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        name="api_smoke",
        model=ModelConfig(width=12, depth=2),
        sampling=SamplingConfig(n_f=64, n_b=16, val_nx=8, val_nt=8, val_nb=12),
        training=TrainingConfig(seed=3, device="cpu", steps=20, eval_every=10),
        eval_times=[0.5, 1.0],
    )
    sim = AeroTwinSimulator(cfg)

    with pytest.raises(RuntimeError, match="No trained or loaded model"):
        sim.predict([0.5], [0.5])

    sim.train()
    ref = solve_crank_nicolson(nx=31, nt=40)
    metrics = sim.evaluate(reference=ref)
    assert "final_rel_l2_pct" in metrics
    assert np.isfinite(metrics["final_rel_l2_pct"])

    x = np.linspace(0.0, 1.0, 11)
    pred = sim.predict(x, 1.0)
    assert pred.shape == (11,)
    assert np.all(np.isfinite(pred))

    ckpt_dir = sim.save(tmp_path / "sim_ckpt")
    restored = AeroTwinSimulator.load(ckpt_dir, device="cpu")
    np.testing.assert_allclose(restored.predict(x, 1.0), pred, atol=1e-7)
    assert restored.last_metrics["final_rel_l2_pct"] == pytest.approx(metrics["final_rel_l2_pct"])


def test_simulator_predict_validation() -> None:
    cfg = ExperimentConfig(
        name="api_val",
        model=ModelConfig(width=8, depth=1),
        sampling=SamplingConfig(n_f=32, n_b=16, val_nx=5, val_nt=5, val_nb=8),
        training=TrainingConfig(seed=0, device="cpu", steps=5),
    )
    sim = AeroTwinSimulator(cfg)
    sim.train()

    with pytest.raises(ValueError, match="not broadcast-compatible"):
        sim.predict([0.1, 0.2], [0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="must not be empty"):
        sim.predict([], [])

    with pytest.raises(ValueError, match="finite"):
        sim.predict([np.nan], [0.5])

    with pytest.raises(ValueError, match="x values must lie within"):
        sim.predict([-0.1], [0.5])

    with pytest.raises(ValueError, match="t values must lie within"):
        sim.predict([0.5], [1.5])

    # Extrapolation allowed when check_bounds=False
    extrap = sim.predict([1.2], [1.2], check_bounds=False)
    assert extrap.shape == (1,)
