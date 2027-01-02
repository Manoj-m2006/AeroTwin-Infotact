"""Model loading, inference, and reference data service for AeroTwin API."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pinn.heat1d import Heat1DPINN
from pinn.heat2d import Heat2DPINN
from pinn.heat3d import Heat3DPINN
from reference.heat1d_fd import solve_heat1d_fd

CHECKPOINT_MAP = {
    "heat1d": ROOT_DIR / "data" / "checkpoints" / "heat1d_seed0.pt",
    "heat2d": ROOT_DIR / "data" / "checkpoints" / "heat2d_seed42.pt",
    "heat3d": ROOT_DIR / "data" / "checkpoints" / "heat3d_seed42.pt",
    "heat3d_case002": ROOT_DIR / "data" / "checkpoints" / "heat3d_case002_seed42.pt",
}

METRICS_MAP = {
    "heat1d": ROOT_DIR / "data" / "reference" / "heat1d_metrics.json",
    "heat2d": ROOT_DIR / "data" / "reference" / "heat2d_metrics.json",
    "heat3d": ROOT_DIR / "data" / "reference" / "heat3d_metrics.json",
    "heat3d_case002": ROOT_DIR / "data" / "reference" / "heat3d_case002_metrics.json",
    "inverse3d": ROOT_DIR / "data" / "reference" / "inverse_metrics.json",
}

CASE_NPZ_MAP = {
    "heat3d": ("heat3d", ROOT_DIR / "data" / "reference" / "case_001.npz"),
    "heat3d_case002": ("heat3d_case002", ROOT_DIR / "data" / "reference" / "case_002.npz"),
}

_MODEL_CACHE: dict[str, tuple[torch.nn.Module, dict[str, Any]]] = {}
_FD1D_CACHE: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_NPZ_CACHE: dict[str, dict[str, np.ndarray]] = {}
_SENSORS_CACHE: pd.DataFrame | None = None


def _get_fd1d() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global _FD1D_CACHE
    if _FD1D_CACHE is None:
        _FD1D_CACHE = solve_heat1d_fd()
    return _FD1D_CACHE


def _get_npz(name: str, path: Path) -> dict[str, np.ndarray]:
    if name not in _NPZ_CACHE:
        if not path.exists():
            raise FileNotFoundError(f"Reference dataset not found: {path}")
        with np.load(path) as data:
            _NPZ_CACHE[name] = {k: data[k].copy() for k in data.files}
    return _NPZ_CACHE[name]


def _get_sensors_df() -> pd.DataFrame:
    global _SENSORS_CACHE
    if _SENSORS_CACHE is None:
        path = ROOT_DIR / "data" / "sensors" / "sensors.csv"
        if not path.exists():
            raise FileNotFoundError(f"Sensors dataset not found: {path}")
        _SENSORS_CACHE = pd.read_csv(path)
    return _SENSORS_CACHE


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_and_config(experiment_id: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Safely load an allowlisted PINN checkpoint."""
    if experiment_id not in CHECKPOINT_MAP:
        raise KeyError(f"Unknown experiment_id: {experiment_id}")
    if experiment_id in _MODEL_CACHE:
        return _MODEL_CACHE[experiment_id]

    ckpt_path = CHECKPOINT_MAP[experiment_id]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for {experiment_id}: {ckpt_path}")

    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    width = int(cfg["model"]["width"])
    depth = int(cfg["model"]["depth"])

    if experiment_id == "heat1d":
        model: torch.nn.Module = Heat1DPINN(width=width, depth=depth)
    elif experiment_id == "heat2d":
        model = Heat2DPINN(width=width, depth=depth)
    elif experiment_id in ("heat3d", "heat3d_case002"):
        model = Heat3DPINN(width=width, depth=depth)
    else:
        raise KeyError(f"Unsupported model type: {experiment_id}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    _MODEL_CACHE[experiment_id] = (model, cfg)
    return model, cfg


def list_experiments() -> list[dict[str, Any]]:
    """Return metadata for all AeroTwin experiments."""
    return [
        {
            "experiment_id": "heat1d",
            "title": "1D Transient Heat Conduction",
            "dimension": "1D",
            "status": "completed",
            "is_simulated": True,
            "description": "Dimensionless 1D slab (Fo=0.1, Bi=2.5) with Robin + Neumann BCs vs FTCS FD solver.",
        },
        {
            "experiment_id": "heat2d",
            "title": "2D NACA 0012 Airfoil Thermal PINN",
            "dimension": "2D",
            "status": "completed",
            "is_simulated": True,
            "description": "2D transient conduction on NACA 0012 airfoil (Inconel 718) vs scikit-fem FEM.",
        },
        {
            "experiment_id": "heat3d",
            "title": "3D Blade Case 001 (Baseline)",
            "dimension": "3D",
            "status": "completed",
            "is_simulated": True,
            "description": "3D transient conduction on twisted NACA 0012 blade (constant k, cp) vs case_001.npz.",
            "material_mode": "constant",
            "h_gas_w_m2k": 450.0,
            "t_gas_max_c": 900.0,
        },
        {
            "experiment_id": "heat3d_case002",
            "title": "3D Blade Case 002 (High-Load k(T), cp(T))",
            "dimension": "3D",
            "status": "completed",
            "is_simulated": True,
            "description": "3D nonlinear conduction with temperature-dependent Inconel 718 k(T), cp(T) vs case_002.npz.",
            "material_mode": "temperature_dependent",
            "h_gas_w_m2k": 650.0,
            "t_gas_max_c": 1050.0,
        },
        {
            "experiment_id": "inverse3d",
            "title": "3D Inverse Thermal Parameter Estimation",
            "dimension": "3D",
            "status": "completed",
            "is_simulated": True,
            "description": "Estimating unknown convective h_gas from noisy synthetic sensors (sensors.csv).",
        },
    ]


def get_experiment_metrics(experiment_id: str) -> dict[str, Any]:
    """Load saved JSON validation metrics for an experiment."""
    if experiment_id not in METRICS_MAP:
        raise KeyError(f"Unknown experiment_id: {experiment_id}")
    path = METRICS_MAP[experiment_id]
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def predict_points(
    experiment_id: str,
    time_s: float,
    points: list[list[float]] | None = None,
) -> tuple[list[float], str]:
    """Run PINN inference on custom points or default domain nodes."""
    model, cfg = load_model_and_config(experiment_id)
    device = get_device()

    if experiment_id == "heat1d":
        if time_s > 1.0:
            raise ValueError("For dimensionless heat1d, time_s must be in [0.0, 1.0].")
        pts = np.linspace(0.0, 1.0, 101)[:, None] if points is None else np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 1 or not np.isfinite(pts).all():
            raise ValueError("heat1d points must have finite shape (N, 1).")
        x_t = torch.tensor(pts, dtype=torch.float32, device=device)
        t_t = torch.full_like(x_t, time_s)
        with torch.no_grad():
            vals = model(x_t, t_t).cpu().numpy().squeeze(-1).tolist()
        return [float(v) for v in vals], "dimensionless_theta"

    if experiment_id == "heat2d":
        chord = float(cfg["geometry"]["chord_m"])
        t0_c = float(cfg["physics"]["t0_c"])
        t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
        t_max_s = float(cfg["physics"]["t_max_s"])
        if points is None:
            ref = _get_npz("heat2d", ROOT_DIR / "data" / "reference" / "heat2d_fem_ref.npz")
            pts = ref["nodes_xyz"] if "nodes_xyz" in ref else ref["nodes_xy"]
        else:
            pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
            raise ValueError("heat2d points must have finite shape (N, 2).")
        x_t = torch.tensor(pts[:, 0:1] / chord, dtype=torch.float32, device=device)
        y_t = torch.tensor(pts[:, 1:2] / chord, dtype=torch.float32, device=device)
        tau_t = torch.full_like(x_t, min(max(time_s / t_max_s, 0.0), 1.0))
        with torch.no_grad():
            theta = model(x_t, y_t, tau_t).cpu().numpy().squeeze(-1)
        temps = (t0_c + (t_gas_max_c - t0_c) * theta).tolist()
        return [float(v) for v in temps], "degC"

    if experiment_id in CASE_NPZ_MAP:
        l_ref = float(cfg["geometry"]["chord_root_m"])
        t0_c = float(cfg["physics"]["t0_c"])
        t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
        t_max_s = float(cfg["physics"]["t_max_s"])
        if points is None:
            cache_name, npz_path = CASE_NPZ_MAP[experiment_id]
            ref = _get_npz(cache_name, npz_path)
            pts = ref["nodes_xyz"]
        else:
            pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
            raise ValueError("heat3d points must have finite shape (N, 3).")
        x_t = torch.tensor(pts[:, 0:1] / l_ref, dtype=torch.float32, device=device)
        y_t = torch.tensor(pts[:, 1:2] / l_ref, dtype=torch.float32, device=device)
        z_t = torch.tensor(pts[:, 2:3] / l_ref, dtype=torch.float32, device=device)
        tau_t = torch.full_like(x_t, min(max(time_s / t_max_s, 0.0), 1.0))
        with torch.no_grad():
            theta = model(x_t, y_t, z_t, tau_t).cpu().numpy().squeeze(-1)
        temps = (t0_c + (t_gas_max_c - t0_c) * theta).tolist()
        return [float(v) for v in temps], "degC"

    raise KeyError(f"Unsupported experiment_id: {experiment_id}")


def get_field_comparison(experiment_id: str, time_s: float) -> dict[str, Any]:
    """Return coordinates, PINN predictions, and numerical reference values at time_s."""
    if experiment_id == "heat1d":
        if time_s > 1.0:
            raise ValueError("For dimensionless heat1d, time_s must be in [0.0, 1.0].")
        x_fd, t_fd, theta_fd = _get_fd1d()
        idx = int(np.argmin(np.abs(t_fd - time_s)))
        coords = [[float(x)] for x in x_fd]
        pinn_vals, unit = predict_points("heat1d", float(t_fd[idx]), coords)
        ref_vals = [float(v) for v in theta_fd[idx]]
        err_vals = [abs(p - r) for p, r in zip(pinn_vals, ref_vals)]
        return {
            "experiment_id": "heat1d",
            "time_s": float(t_fd[idx]),
            "unit": unit,
            "is_simulated": True,
            "coordinates": coords,
            "pinn_values": pinn_vals,
            "reference_values": ref_vals,
            "abs_error": err_vals,
        }

    if experiment_id == "heat2d":
        ref = _get_npz("heat2d", ROOT_DIR / "data" / "reference" / "heat2d_fem_ref.npz")
        times_s = ref["times_s"]
        idx = int(np.argmin(np.abs(times_s - time_s)))
        nodes_xy = ref["nodes_xy"]
        coords = nodes_xy.tolist()
        pinn_vals, unit = predict_points("heat2d", float(times_s[idx]), coords)
        ref_vals = ref["temp_c"][idx].tolist()
        err_vals = [abs(p - r) for p, r in zip(pinn_vals, ref_vals)]
        return {
            "experiment_id": "heat2d",
            "time_s": float(times_s[idx]),
            "unit": unit,
            "is_simulated": True,
            "coordinates": coords,
            "pinn_values": pinn_vals,
            "reference_values": ref_vals,
            "abs_error": err_vals,
            "triangles_2d": ref["triangles"].tolist(),
        }

    if experiment_id in CASE_NPZ_MAP:
        cache_name, npz_path = CASE_NPZ_MAP[experiment_id]
        ref = _get_npz(cache_name, npz_path)
        times_s = ref["times_s"]
        idx = int(np.argmin(np.abs(times_s - time_s)))
        nodes_xyz = ref["nodes_xyz"]
        coords = nodes_xyz.tolist()
        pinn_vals, unit = predict_points(experiment_id, float(times_s[idx]), coords)
        ref_vals = ref["temp_c"][idx].tolist()
        err_vals = [abs(p - r) for p, r in zip(pinn_vals, ref_vals)]

        sensors_sub = None
        if experiment_id == "heat3d":
            sensors_df = _get_sensors_df()
            t_closest = float(sensors_df.iloc[(sensors_df["time_s"] - times_s[idx]).abs().argmin()]["time_s"])
            sensors_sub = sensors_df[sensors_df["time_s"] == t_closest].to_dict(orient="records")

        return {
            "experiment_id": experiment_id,
            "time_s": float(times_s[idx]),
            "unit": unit,
            "is_simulated": True,
            "coordinates": coords,
            "pinn_values": pinn_vals,
            "reference_values": ref_vals,
            "abs_error": err_vals,
            "surface_tris": ref["surface_tris"].tolist(),
            "sensors": sensors_sub,
        }

    raise KeyError(f"Unsupported experiment_id: {experiment_id}")


def get_location_timeseries(experiment_id: str, node_index: int = 0) -> dict[str, Any]:
    """Return PINN and reference temperature vs time at a specific mesh/grid node."""
    model, cfg = load_model_and_config(experiment_id)
    device = get_device()

    if experiment_id == "heat1d":
        x_fd, t_fd, theta_fd = _get_fd1d()
        idx = int(np.clip(node_index, 0, len(x_fd) - 1))
        step_ids = np.linspace(0, len(t_fd) - 1, 21, dtype=int)
        t_sample = t_fd[step_ids]
        x_val = float(x_fd[idx])
        x_t = torch.full((len(t_sample), 1), x_val, dtype=torch.float32, device=device)
        t_t = torch.tensor(t_sample, dtype=torch.float32, device=device).unsqueeze(1)
        with torch.no_grad():
            pinn_vals = model(x_t, t_t).cpu().numpy().squeeze(-1).tolist()
        ref_vals = theta_fd[step_ids, idx].tolist()
        err_vals = [abs(p - r) for p, r in zip(pinn_vals, ref_vals)]
        return {
            "experiment_id": "heat1d",
            "location_label": f"Node {idx} (x*={x_val:.3f})",
            "coordinates": [x_val],
            "unit": "dimensionless_theta",
            "is_simulated": True,
            "times": t_sample.tolist(),
            "pinn_values": [float(v) for v in pinn_vals],
            "reference_values": [float(v) for v in ref_vals],
            "abs_error": [float(v) for v in err_vals],
        }

    if experiment_id == "heat2d":
        ref = _get_npz("heat2d", ROOT_DIR / "data" / "reference" / "heat2d_fem_ref.npz")
        nodes_xy = ref["nodes_xy"]
        times_s = ref["times_s"]
        idx = int(np.clip(node_index, 0, len(nodes_xy) - 1))
        step_ids = np.linspace(0, len(times_s) - 1, 21, dtype=int)
        t_sample = times_s[step_ids]

        chord = float(cfg["geometry"]["chord_m"])
        t0_c = float(cfg["physics"]["t0_c"])
        t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
        t_max_s = float(cfg["physics"]["t_max_s"])

        pt = nodes_xy[idx]
        x_t = torch.full((len(t_sample), 1), float(pt[0] / chord), dtype=torch.float32, device=device)
        y_t = torch.full((len(t_sample), 1), float(pt[1] / chord), dtype=torch.float32, device=device)
        tau_t = torch.tensor(t_sample / t_max_s, dtype=torch.float32, device=device).unsqueeze(1)
        with torch.no_grad():
            theta = model(x_t, y_t, tau_t).cpu().numpy().squeeze(-1)
        pinn_vals = (t0_c + (t_gas_max_c - t0_c) * theta).tolist()
        ref_vals = ref["temp_c"][step_ids, idx].tolist()
        err_vals = [abs(p - r) for p, r in zip(pinn_vals, ref_vals)]
        return {
            "experiment_id": "heat2d",
            "location_label": f"Node {idx} ({pt[0]*1000:.1f}, {pt[1]*1000:.1f}) mm",
            "coordinates": [float(pt[0]), float(pt[1])],
            "unit": "degC",
            "is_simulated": True,
            "times": t_sample.tolist(),
            "pinn_values": [float(v) for v in pinn_vals],
            "reference_values": [float(v) for v in ref_vals],
            "abs_error": [float(v) for v in err_vals],
        }

    if experiment_id in CASE_NPZ_MAP:
        cache_name, npz_path = CASE_NPZ_MAP[experiment_id]
        ref = _get_npz(cache_name, npz_path)
        nodes_xyz = ref["nodes_xyz"]
        times_s = ref["times_s"]
        idx = int(np.clip(node_index, 0, len(nodes_xyz) - 1))
        step_ids = np.linspace(0, len(times_s) - 1, 21, dtype=int)
        t_sample = times_s[step_ids]

        l_ref = float(cfg["geometry"]["chord_root_m"])
        t0_c = float(cfg["physics"]["t0_c"])
        t_gas_max_c = float(cfg["physics"]["t_gas_max_c"])
        t_max_s = float(cfg["physics"]["t_max_s"])

        pt = nodes_xyz[idx]
        x_t = torch.full((len(t_sample), 1), float(pt[0] / l_ref), dtype=torch.float32, device=device)
        y_t = torch.full((len(t_sample), 1), float(pt[1] / l_ref), dtype=torch.float32, device=device)
        z_t = torch.full((len(t_sample), 1), float(pt[2] / l_ref), dtype=torch.float32, device=device)
        tau_t = torch.tensor(t_sample / t_max_s, dtype=torch.float32, device=device).unsqueeze(1)
        with torch.no_grad():
            theta = model(x_t, y_t, z_t, tau_t).cpu().numpy().squeeze(-1)
        pinn_vals = (t0_c + (t_gas_max_c - t0_c) * theta).tolist()
        ref_vals = ref["temp_c"][step_ids, idx].tolist()
        err_vals = [abs(p - r) for p, r in zip(pinn_vals, ref_vals)]
        return {
            "experiment_id": experiment_id,
            "location_label": f"Node {idx} ({pt[0]*1000:.1f}, {pt[1]*1000:.1f}, {pt[2]*1000:.1f}) mm",
            "coordinates": [float(pt[0]), float(pt[1]), float(pt[2])],
            "unit": "degC",
            "is_simulated": True,
            "times": t_sample.tolist(),
            "pinn_values": [float(v) for v in pinn_vals],
            "reference_values": [float(v) for v in ref_vals],
            "abs_error": [float(v) for v in err_vals],
        }

    raise KeyError(f"Unsupported experiment_id: {experiment_id}")
