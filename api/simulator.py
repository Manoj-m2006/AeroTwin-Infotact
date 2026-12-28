"""High-level validated Python API for training, evaluating, and querying AeroTwin PINNs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from eval.metrics import evaluate_against_reference
from pinn.checkpoints import load_checkpoint, save_checkpoint
from pinn.config import ExperimentConfig
from pinn.model import ConfigurableHeatPINN
from pinn.trainer import PINNTrainer, TrainingResult
from reference.fd1d import FDSolution, solve_reference


class AeroTwinSimulator:
    """User-facing facade combining config, training, validation, and checkpointing."""

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        self.config: ExperimentConfig = config if config is not None else ExperimentConfig()
        self.model: ConfigurableHeatPINN | None = None
        self.device: torch.device = torch.device("cpu")
        self.last_result: TrainingResult | None = None
        self.last_metrics: dict[str, Any] = {}

    def _require_model(self) -> ConfigurableHeatPINN:
        if self.model is None:
            raise RuntimeError("No trained or loaded model available. Call train() or load() first.")
        return self.model

    def train(self, verbose: bool = False) -> TrainingResult:
        """Train a fresh PINN using ``self.config``."""
        trainer = PINNTrainer(self.config)
        result = trainer.fit(verbose=verbose)
        self.model = result.model
        self.device = result.device
        self.last_result = result
        return result

    def predict(
        self,
        x: np.ndarray | list[float] | float,
        t: np.ndarray | list[float] | float,
        check_bounds: bool = True,
    ) -> np.ndarray:
        """Predict dimensionless temperature ``theta(x, t)`` with input validation.

        Supports matching array shapes or broadcasting a scalar time/position against
        an array.
        """
        model = self._require_model()

        x_arr = np.asarray(x, dtype=np.float64)
        t_arr = np.asarray(t, dtype=np.float64)
        try:
            x_b, t_b = np.broadcast_arrays(x_arr, t_arr)
        except ValueError as exc:
            raise ValueError(
                f"x shape {x_arr.shape} and t shape {t_arr.shape} are not broadcast-compatible"
            ) from exc

        if x_b.size == 0:
            raise ValueError("x and t must not be empty")
        if not (np.all(np.isfinite(x_b)) and np.all(np.isfinite(t_b))):
            raise ValueError("x and t must contain only finite values")

        pcfg = self.config.physics
        if check_bounds:
            if np.any((x_b < pcfg.x_min) | (x_b > pcfg.x_max)):
                raise ValueError(
                    f"x values must lie within [{pcfg.x_min}, {pcfg.x_max}] "
                    "(pass check_bounds=False to extrapolate)"
                )
            if np.any((t_b < 0.0) | (t_b > pcfg.t_max)):
                raise ValueError(
                    f"t values must lie within [0.0, {pcfg.t_max}] "
                    "(pass check_bounds=False to extrapolate)"
                )

        x_tensor = torch.tensor(x_b.reshape(-1, 1), dtype=torch.float32, device=self.device)
        t_tensor = torch.tensor(t_b.reshape(-1, 1), dtype=torch.float32, device=self.device)

        model.eval()
        with torch.no_grad():
            pred = model(x_tensor, t_tensor).cpu().numpy().reshape(x_b.shape)
        return pred

    def evaluate(
        self,
        reference: FDSolution | None = None,
        method: str = "crank_nicolson",
        nx: int = 201,
        nt: int | None = None,
        eval_times: list[float] | None = None,
    ) -> dict[str, Any]:
        """Validate the current model against a finite-difference reference solution."""
        model = self._require_model()
        ref = (
            reference
            if reference is not None
            else solve_reference(self.config.physics, method=method, nx=nx, nt=nt)
        )
        metrics = evaluate_against_reference(
            model=model,
            ref=ref,
            physics=self.config.physics,
            eval_times=eval_times if eval_times is not None else self.config.eval_times,
            device=self.device,
        )
        self.last_metrics = metrics
        return metrics

    def save(self, path: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        """Save the current model, config, and latest metrics to a checkpoint directory."""
        model = self._require_model()
        return save_checkpoint(
            path=path,
            model=model,
            config=self.config,
            metrics=self.last_metrics,
            extra_metadata=extra_metadata,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "AeroTwinSimulator":
        """Load a simulator instance from an existing checkpoint directory."""
        loaded = load_checkpoint(path, device=device)
        sim = cls(config=loaded.config)
        sim.model = loaded.model
        sim.device = torch.device(device)
        sim.last_metrics = loaded.metrics
        return sim
