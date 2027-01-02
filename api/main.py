"""FastAPI application for AeroTwin digital-twin predictions and validation metrics."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ExperimentSummary,
    FieldResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    TimeSeriesResponse,
)
from api.service import (
    get_device,
    get_experiment_metrics,
    get_field_comparison,
    get_location_timeseries,
    list_experiments,
    predict_points,
)

app = FastAPI(
    title="AeroTwin PINN API",
    description="Physics-Informed Neural Network API for 1D, 2D, and 3D turbine blade heat prediction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    device = get_device()
    return HealthResponse(
        status="ok",
        cuda_available=device.type == "cuda",
        device=str(device),
        available_experiments=[exp["experiment_id"] for exp in list_experiments()],
    )


@app.get("/experiments", response_model=list[ExperimentSummary])
def experiments() -> list[ExperimentSummary]:
    return [ExperimentSummary(**exp) for exp in list_experiments()]


@app.get("/models/{experiment_id}")
def model_metadata(experiment_id: str) -> dict[str, Any]:
    try:
        return get_experiment_metrics(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/metrics")
def all_metrics() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for exp_id in ["heat1d", "heat2d", "heat3d", "heat3d_case002", "inverse3d"]:
        try:
            out[exp_id] = get_experiment_metrics(exp_id)
        except FileNotFoundError:
            out[exp_id] = {"status": "pending"}
    return out


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        vals, unit = predict_points(req.experiment_id, req.time_s, req.points)
        return PredictResponse(
            experiment_id=req.experiment_id,
            time_s=req.time_s,
            unit=unit,
            is_simulated=True,
            predictions=vals,
            count=len(vals),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/field/{experiment_id}", response_model=FieldResponse)
def field(experiment_id: str, time_s: float = Query(default=20.0, ge=0.0, le=20.0)) -> FieldResponse:
    try:
        data = get_field_comparison(experiment_id, time_s)
        return FieldResponse(**data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/timeseries/{experiment_id}", response_model=TimeSeriesResponse)
def timeseries(experiment_id: str, node_index: int = Query(default=0, ge=0)) -> TimeSeriesResponse:
    try:
        data = get_location_timeseries(experiment_id, node_index=node_index)
        return TimeSeriesResponse(**data)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
