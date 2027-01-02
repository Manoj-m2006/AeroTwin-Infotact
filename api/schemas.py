"""Pydantic schemas for AeroTwin FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    cuda_available: bool
    device: str
    available_experiments: list[str]


class ExperimentSummary(BaseModel):
    experiment_id: str
    title: str
    dimension: str
    status: str
    is_simulated: bool = True
    description: str
    material_mode: str | None = None
    h_gas_w_m2k: float | None = None
    t_gas_max_c: float | None = None


class PredictRequest(BaseModel):
    experiment_id: Literal["heat1d", "heat2d", "heat3d", "heat3d_case002"]
    time_s: float = Field(..., ge=0.0, le=20.0, description="Physical or dimensionless time.")
    points: list[list[float]] | None = Field(
        default=None,
        description="Optional list of query coordinates ([x] for 1D, [x,y] for 2D, [x,y,z] for 3D).",
    )


class PredictResponse(BaseModel):
    experiment_id: str
    time_s: float
    unit: str
    is_simulated: bool = True
    predictions: list[float]
    count: int


class FieldResponse(BaseModel):
    experiment_id: str
    time_s: float
    unit: str
    is_simulated: bool = True
    coordinates: list[list[float]]
    pinn_values: list[float]
    reference_values: list[float]
    abs_error: list[float]
    surface_tris: list[list[int]] | None = None
    triangles_2d: list[list[int]] | None = None
    sensors: list[dict] | None = None


class TimeSeriesResponse(BaseModel):
    experiment_id: str
    location_label: str
    coordinates: list[float]
    unit: str
    is_simulated: bool = True
    times: list[float]
    pinn_values: list[float]
    reference_values: list[float]
    abs_error: list[float]
