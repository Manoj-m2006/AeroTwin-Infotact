"""Unit tests for safe model checkpoint save and load."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pinn.checkpoints import load_checkpoint, save_checkpoint
from pinn.config import ExperimentConfig, ModelConfig, PhysicsConfig
from pinn.model import ConfigurableHeatPINN


def test_checkpoint_round_trip_preserves_predictions(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = ExperimentConfig(
        name="ckpt_test",
        physics=PhysicsConfig(fo=0.2, bi=1.5),
        model=ModelConfig(width=16, depth=2, activation="tanh", fourier_features=4),
    )
    model = ConfigurableHeatPINN(cfg.model, cfg.physics)
    metrics = {"final_rel_l2_pct": 0.42}

    ckpt_dir = save_checkpoint(
        tmp_path / "run_ckpt",
        model,
        cfg,
        metrics=metrics,
        extra_metadata={"note": "unit-test"},
    )
    loaded = load_checkpoint(ckpt_dir, device="cpu")

    x = torch.linspace(0.0, 1.0, 20).unsqueeze(1)
    t = torch.linspace(0.0, 1.0, 20).unsqueeze(1)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x, t), loaded.model(x, t), atol=0.0)

    assert loaded.config == cfg
    assert loaded.metrics["final_rel_l2_pct"] == pytest.approx(0.42)
    assert loaded.metadata["note"] == "unit-test"
    assert loaded.metadata["format_version"] == 1


def test_load_checkpoint_error_handling(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing")

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    with pytest.raises(FileNotFoundError, match="Missing weights"):
        load_checkpoint(incomplete)

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    ExperimentConfig().to_json(corrupt / "config.json")
    (corrupt / "checkpoint.pt").write_bytes(b"not a valid checkpoint")
    with pytest.raises(ValueError, match="Failed to load checkpoint"):
        load_checkpoint(corrupt)
