"""Unit tests for the modular PINNTrainer pipeline."""

from __future__ import annotations

import math

from pinn.config import ExperimentConfig, ModelConfig, SamplingConfig, TrainingConfig
from pinn.trainer import PINNTrainer


def test_trainer_adam_reduces_loss_and_logs_history() -> None:
    cfg = ExperimentConfig(
        name="test_adam",
        model=ModelConfig(width=16, depth=2),
        sampling=SamplingConfig(strategy="uniform", n_f=128, n_b=32, val_nx=10, val_nt=10, val_nb=20),
        training=TrainingConfig(seed=0, device="cpu", steps=60, lr=5e-3, eval_every=20, log_every=30),
    )
    res = PINNTrainer(cfg).fit()
    assert res.steps_completed == 60
    assert res.early_stopped is False
    assert len(res.loss_history) == 60
    assert len(res.val_history) >= 3
    assert res.duration_sec > 0.0
    assert math.isfinite(res.final_val_losses["total"])
    assert res.loss_history[-1]["total"] < res.loss_history[0]["total"]


def test_trainer_adaptive_rar_with_lbfgs_and_cosine() -> None:
    cfg = ExperimentConfig(
        name="test_rar_lbfgs",
        model=ModelConfig(width=16, depth=2, activation="tanh"),
        sampling=SamplingConfig(
            strategy="adaptive_rar",
            n_f=64,
            n_b=16,
            n_pool=256,
            resample_every=10,
            val_nx=8,
            val_nt=8,
            val_nb=16,
        ),
        training=TrainingConfig(
            seed=1,
            device="cpu",
            optimizer="adamw",
            scheduler="cosine",
            steps=20,
            lr=5e-3,
            use_lbfgs=True,
            lbfgs_max_iter=10,
            lbfgs_n_f=80,
            eval_every=10,
        ),
    )
    res = PINNTrainer(cfg).fit()
    stages = {entry["stage"] for entry in res.loss_history}
    assert "adamw" in stages
    assert "lbfgs" in stages
    assert res.loss_history[19]["lr"] < res.loss_history[0]["lr"]
    assert math.isfinite(res.final_val_losses["total"])


def test_trainer_early_stopping() -> None:
    cfg = ExperimentConfig(
        name="test_early_stop",
        model=ModelConfig(width=8, depth=1),
        sampling=SamplingConfig(n_f=32, n_b=16, val_nx=5, val_nt=5, val_nb=8),
        training=TrainingConfig(seed=0, device="cpu", steps=100, early_stop_loss=1e6),
    )
    res = PINNTrainer(cfg).fit()
    assert res.early_stopped is True
    assert res.steps_completed == 1
