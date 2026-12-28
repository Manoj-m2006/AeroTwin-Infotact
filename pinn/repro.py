"""Reproducibility and runtime environment helpers for AeroTwin."""

from __future__ import annotations

import platform
import random
import sys
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic_cuda: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve a user device string ('auto', 'cpu', or 'cuda') to a torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
        return torch.device("cuda")
    raise ValueError(f"device must be 'auto', 'cpu', or 'cuda', got {device!r}")


def get_environment_info(device: torch.device | None = None) -> dict[str, Any]:
    """Capture a lightweight snapshot of the execution environment for run logs."""
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device is not None:
        info["device"] = str(device)
        if device.type == "cuda" and torch.cuda.is_available():
            info["cuda_device_name"] = torch.cuda.get_device_name(device.index or 0)
    return info
