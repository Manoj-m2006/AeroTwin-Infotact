"""Safe model checkpoint save and load management using weights_only=True."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import torch

from pinn.config import ExperimentConfig
from pinn.model import ConfigurableHeatPINN
from pinn.repro import get_environment_info

CHECKPOINT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Model, configuration, metrics, and metadata restored from a checkpoint directory."""

    model: ConfigurableHeatPINN
    config: ExperimentConfig
    metrics: dict[str, Any]
    metadata: dict[str, Any]


def save_checkpoint(
    path: str | Path,
    model: ConfigurableHeatPINN,
    config: ExperimentConfig,
    metrics: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model weights safely alongside JSON config, metrics, and metadata.

    Weights are stored as a pure tensor ``state_dict`` in ``checkpoint.pt`` and
    loaded with ``weights_only=True`` to avoid arbitrary pickle execution.
    """
    ckpt_dir = Path(path)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    weights_path = ckpt_dir / "checkpoint.pt"
    torch.save(model.state_dict(), weights_path)

    config.to_json(ckpt_dir / "config.json")

    metrics_path = ckpt_dir / "metrics.json"
    metrics_payload = metrics if metrics is not None else {}
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    metadata: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameter_count": model.count_parameters(trainable_only=True),
        "environment": get_environment_info(next(model.parameters()).device),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    (ckpt_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return ckpt_dir


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    """Restore a ``ConfigurableHeatPINN`` and its sidecar metadata from a checkpoint."""
    ckpt_dir = Path(path)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")

    weights_path = ckpt_dir / "checkpoint.pt"
    config_path = ckpt_dir / "config.json"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing weights file: {weights_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    config = ExperimentConfig.from_json(config_path)
    target_device = torch.device(device)
    model = ConfigurableHeatPINN(config.model, config.physics).to(target_device)

    try:
        state_dict = torch.load(
            weights_path, map_location=target_device, weights_only=True
        )
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ValueError(f"Failed to load checkpoint weights from {weights_path}: {exc}") from exc

    metrics_path = ckpt_dir / "metrics.json"
    metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    meta_path = ckpt_dir / "metadata.json"
    metadata: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    model.eval()
    return LoadedCheckpoint(model=model, config=config, metrics=metrics, metadata=metadata)
