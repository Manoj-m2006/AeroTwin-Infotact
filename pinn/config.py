"""Typed configuration schemas and JSON serialization for AeroTwin experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

VALID_GAS_PROFILES = ("ramp", "step", "sinusoidal")
VALID_RIGHT_BCS = ("neumann", "dirichlet", "robin")
VALID_ACTIVATIONS = ("tanh", "gelu", "silu", "sin")
VALID_SAMPLERS = ("uniform", "stratified", "adaptive_rar")
VALID_OPTIMIZERS = ("adam", "adamw")
VALID_SCHEDULERS = ("none", "step", "cosine")


def _require_positive_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _require_non_negative_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _require_positive_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _require_non_negative_int(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


@dataclass
class PhysicsConfig:
    """Nondimensional physical parameters for the 1D transient heat equation."""

    fo: float = 0.1
    bi: float = 2.5
    x_min: float = 0.0
    x_max: float = 1.0
    t_max: float = 1.0
    gas_profile: str = "ramp"
    ramp_time: float = 0.1
    sin_frequency: float = 1.0
    right_bc: str = "neumann"
    right_bc_value: float = 0.0
    right_bi: float = 0.0

    def __post_init__(self) -> None:
        _require_positive_finite(self.fo, "fo")
        _require_non_negative_finite(self.bi, "bi")
        if not (math.isfinite(self.x_min) and math.isfinite(self.x_max)):
            raise ValueError("x_min and x_max must be finite numbers")
        if self.x_max <= self.x_min:
            raise ValueError(
                f"x_max ({self.x_max}) must be greater than x_min ({self.x_min})"
            )
        _require_positive_finite(self.t_max, "t_max")
        if self.gas_profile not in VALID_GAS_PROFILES:
            raise ValueError(
                f"gas_profile must be one of {VALID_GAS_PROFILES}, got {self.gas_profile!r}"
            )
        _require_positive_finite(self.ramp_time, "ramp_time")
        _require_positive_finite(self.sin_frequency, "sin_frequency")
        if self.right_bc not in VALID_RIGHT_BCS:
            raise ValueError(
                f"right_bc must be one of {VALID_RIGHT_BCS}, got {self.right_bc!r}"
            )
        if not math.isfinite(self.right_bc_value):
            raise ValueError(f"right_bc_value must be finite, got {self.right_bc_value!r}")
        _require_non_negative_finite(self.right_bi, "right_bi")


@dataclass
class ModelConfig:
    """Neural network architecture configuration for the heat PINN."""

    width: int = 32
    depth: int = 3
    activation: str = "tanh"
    hard_ic: bool = True
    fourier_features: int = 0
    fourier_scale: float = 1.0

    def __post_init__(self) -> None:
        _require_positive_int(self.width, "width")
        _require_positive_int(self.depth, "depth")
        if self.activation not in VALID_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {VALID_ACTIVATIONS}, got {self.activation!r}"
            )
        if not isinstance(self.hard_ic, bool):
            raise ValueError(f"hard_ic must be a bool, got {type(self.hard_ic).__name__}")
        _require_non_negative_int(self.fourier_features, "fourier_features")
        _require_positive_finite(self.fourier_scale, "fourier_scale")


@dataclass
class SamplingConfig:
    """Collocation and validation sampling configuration."""

    strategy: str = "uniform"
    n_f: int = 2000
    n_b: int = 256
    n_ic: int = 256
    n_pool: int = 8000
    adaptive_fraction: float = 0.5
    resample_every: int = 500
    val_nx: int = 50
    val_nt: int = 50
    val_nb: int = 200

    def __post_init__(self) -> None:
        if self.strategy not in VALID_SAMPLERS:
            raise ValueError(
                f"strategy must be one of {VALID_SAMPLERS}, got {self.strategy!r}"
            )
        _require_positive_int(self.n_f, "n_f")
        _require_positive_int(self.n_b, "n_b")
        _require_positive_int(self.n_ic, "n_ic")
        _require_positive_int(self.n_pool, "n_pool")
        if not (0.0 <= self.adaptive_fraction <= 1.0):
            raise ValueError(
                f"adaptive_fraction must be in [0, 1], got {self.adaptive_fraction!r}"
            )
        _require_positive_int(self.resample_every, "resample_every")
        _require_positive_int(self.val_nx, "val_nx")
        _require_positive_int(self.val_nt, "val_nt")
        _require_positive_int(self.val_nb, "val_nb")


@dataclass
class LossWeights:
    """Weights applied to each physics loss component."""

    pde: float = 1.0
    bc0: float = 1.0
    bc1: float = 1.0
    ic: float = 1.0

    def __post_init__(self) -> None:
        _require_non_negative_finite(self.pde, "weights.pde")
        _require_non_negative_finite(self.bc0, "weights.bc0")
        _require_non_negative_finite(self.bc1, "weights.bc1")
        _require_non_negative_finite(self.ic, "weights.ic")
        if self.pde + self.bc0 + self.bc1 + self.ic == 0.0:
            raise ValueError("At least one loss weight must be strictly positive")


@dataclass
class TrainingConfig:
    """Optimizer, scheduling, refinement, and monitoring configuration."""

    seed: int = 42
    device: str = "auto"
    optimizer: str = "adam"
    steps: int = 8000
    lr: float = 1e-3
    weight_decay: float = 0.0
    scheduler: str = "none"
    scheduler_step_size: int = 2000
    scheduler_gamma: float = 0.5
    use_lbfgs: bool = False
    lbfgs_lr: float = 1.0
    lbfgs_max_iter: int = 500
    lbfgs_history_size: int = 50
    lbfgs_n_f: int | None = None
    log_every: int = 1000
    eval_every: int = 1000
    early_stop_loss: float | None = None
    weights: LossWeights = field(default_factory=LossWeights)

    def __post_init__(self) -> None:
        _require_non_negative_int(self.seed, "seed")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError(
                f"device must be one of ('auto', 'cpu', 'cuda'), got {self.device!r}"
            )
        if self.optimizer not in VALID_OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {VALID_OPTIMIZERS}, got {self.optimizer!r}"
            )
        _require_non_negative_int(self.steps, "steps")
        _require_positive_finite(self.lr, "lr")
        _require_non_negative_finite(self.weight_decay, "weight_decay")
        if self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(
                f"scheduler must be one of {VALID_SCHEDULERS}, got {self.scheduler!r}"
            )
        _require_positive_int(self.scheduler_step_size, "scheduler_step_size")
        if not (0.0 < self.scheduler_gamma <= 1.0):
            raise ValueError(
                f"scheduler_gamma must be in (0, 1], got {self.scheduler_gamma!r}"
            )
        if not isinstance(self.use_lbfgs, bool):
            raise ValueError(f"use_lbfgs must be a bool, got {type(self.use_lbfgs).__name__}")
        _require_positive_finite(self.lbfgs_lr, "lbfgs_lr")
        _require_positive_int(self.lbfgs_max_iter, "lbfgs_max_iter")
        _require_positive_int(self.lbfgs_history_size, "lbfgs_history_size")
        if self.lbfgs_n_f is not None:
            _require_positive_int(self.lbfgs_n_f, "lbfgs_n_f")
        _require_positive_int(self.log_every, "log_every")
        _require_positive_int(self.eval_every, "eval_every")
        if self.early_stop_loss is not None:
            _require_positive_finite(self.early_stop_loss, "early_stop_loss")


@dataclass
class ExperimentConfig:
    """Complete self-contained configuration for an AeroTwin PINN experiment."""

    name: str = "baseline_1d"
    description: str = "1D transient heat equation PINN with Robin and Neumann BCs"
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval_times: list[float] = field(default_factory=lambda: [0.1, 0.3, 0.6, 1.0])

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not self.eval_times:
            raise ValueError("eval_times must contain at least one time value")
        for t_val in self.eval_times:
            if not math.isfinite(t_val) or not (0.0 < t_val <= self.physics.t_max):
                raise ValueError(
                    f"Each eval_time must be in (0, t_max={self.physics.t_max}], got {t_val!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Construct and validate an ExperimentConfig from a dictionary."""
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for ExperimentConfig, got {type(data).__name__}")

        physics_data = data.get("physics", {})
        model_data = data.get("model", {})
        sampling_data = data.get("sampling", {})
        training_data = dict(data.get("training", {}))

        weights_data = training_data.pop("weights", {})
        weights = LossWeights(**weights_data) if isinstance(weights_data, dict) else weights_data

        return cls(
            name=data.get("name", "baseline_1d"),
            description=data.get(
                "description", "1D transient heat equation PINN with Robin and Neumann BCs"
            ),
            physics=PhysicsConfig(**physics_data),
            model=ModelConfig(**model_data),
            sampling=SamplingConfig(**sampling_data),
            training=TrainingConfig(**training_data, weights=weights),
            eval_times=list(data.get("eval_times", [0.1, 0.3, 0.6, 1.0])),
        )

    def to_json(self, path: str | Path) -> Path:
        """Write this configuration to a formatted JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        """Load and validate an ExperimentConfig from a JSON file."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {in_path}")
        try:
            data = json.loads(in_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in configuration file {in_path}: {exc}") from exc
        return cls.from_dict(data)
