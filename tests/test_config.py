"""Unit tests for configuration schemas and reproducibility helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from pinn.config import (
    ExperimentConfig,
    LossWeights,
    ModelConfig,
    PhysicsConfig,
    SamplingConfig,
    TrainingConfig,
)
from pinn.repro import get_environment_info, resolve_device, set_seed


def test_default_config_matches_day1_baseline() -> None:
    cfg = ExperimentConfig()
    assert cfg.physics.fo == 0.1
    assert cfg.physics.bi == 2.5
    assert cfg.physics.ramp_time == 0.1
    assert cfg.physics.right_bc == "neumann"
    assert cfg.model.width == 32
    assert cfg.model.depth == 3
    assert cfg.model.activation == "tanh"
    assert cfg.model.hard_ic is True
    assert cfg.training.steps == 8000
    assert cfg.training.lr == 1e-3
    assert cfg.sampling.n_f == 2000
    assert cfg.sampling.n_b == 256


def test_json_round_trip(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        name="custom_run",
        physics=PhysicsConfig(fo=0.2, bi=1.5, gas_profile="sinusoidal", right_bc="robin", right_bi=0.5),
        model=ModelConfig(width=64, depth=4, activation="gelu", fourier_features=8),
        sampling=SamplingConfig(strategy="adaptive_rar", n_f=500, n_pool=2000),
        training=TrainingConfig(seed=7, optimizer="adamw", scheduler="cosine", use_lbfgs=True),
        eval_times=[0.2, 0.5, 1.0],
    )
    out = cfg.to_json(tmp_path / "cfg.json")
    loaded = ExperimentConfig.from_json(out)
    assert loaded == cfg


def test_invalid_json_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ExperimentConfig.from_json(tmp_path / "does_not_exist.json")

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        ExperimentConfig.from_json(bad_file)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fo": -0.1},
        {"fo": 0.0},
        {"bi": -1.0},
        {"x_min": 1.0, "x_max": 1.0},
        {"x_min": 2.0, "x_max": 1.0},
        {"t_max": 0.0},
        {"gas_profile": "unknown"},
        {"right_bc": "periodic"},
        {"ramp_time": 0.0},
    ],
)
def test_physics_config_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        PhysicsConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"depth": -1},
        {"activation": "relu_invalid"},
        {"fourier_features": -2},
        {"fourier_scale": 0.0},
    ],
)
def test_model_config_validation(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


def test_sampling_weights_training_validation() -> None:
    with pytest.raises(ValueError):
        SamplingConfig(strategy="bogus")
    with pytest.raises(ValueError):
        SamplingConfig(adaptive_fraction=1.5)
    with pytest.raises(ValueError):
        LossWeights(pde=0.0, bc0=0.0, bc1=0.0, ic=0.0)
    with pytest.raises(ValueError):
        LossWeights(pde=-1.0)
    with pytest.raises(ValueError):
        TrainingConfig(optimizer="sgd")
    with pytest.raises(ValueError):
        TrainingConfig(scheduler="exponential")
    with pytest.raises(ValueError):
        ExperimentConfig(eval_times=[1.5])
    with pytest.raises(ValueError):
        ExperimentConfig(name="   ")


def test_preset_configs_load() -> None:
    configs_dir = Path(__file__).resolve().parent.parent / "configs"
    for name in ("baseline_1d.json", "lbfgs_1d.json", "adaptive_1d.json"):
        path = configs_dir / name
        assert path.exists(), f"Missing preset {path}"
        cfg = ExperimentConfig.from_json(path)
        assert isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        assert cfg.name == path.stem


def test_set_seed_reproducibility() -> None:
    set_seed(123)
    py_a = random.random()
    np_a = np.random.rand(4)
    pt_a = torch.rand(4)

    set_seed(123)
    assert random.random() == py_a
    assert np.array_equal(np.random.rand(4), np_a)
    assert torch.equal(torch.rand(4), pt_a)

    with pytest.raises(ValueError):
        set_seed(-5)


def test_resolve_device_and_env_info() -> None:
    cpu = resolve_device("cpu")
    assert cpu.type == "cpu"
    auto = resolve_device("auto")
    assert auto.type in ("cpu", "cuda")
    with pytest.raises(ValueError):
        resolve_device("tpu")

    info = get_environment_info(cpu)
    assert info["device"] == "cpu"
    assert "torch_version" in info
    assert "numpy_version" in info
