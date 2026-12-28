"""FastAPI unit and integration tests for AeroTwin backend."""

from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "heat1d" in body["available_experiments"]


def test_experiments_endpoint() -> None:
    resp = client.get("/experiments")
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) == 4
    assert all(item["is_simulated"] is True for item in items)


def test_invalid_model_returns_404() -> None:
    resp = client.get("/models/nonexistent")
    assert resp.status_code == 404


def test_predict_heat1d_and_validation() -> None:
    resp = client.post(
        "/predict",
        json={"experiment_id": "heat1d", "time_s": 1.0, "points": [[0.0], [0.5], [1.0]]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert body["unit"] == "dimensionless_theta"

    # Invalid dimension for heat1d
    bad = client.post(
        "/predict",
        json={"experiment_id": "heat1d", "time_s": 1.0, "points": [[0.0, 0.5]]},
    )
    assert bad.status_code == 422


def test_field_heat2d() -> None:
    resp = client.get("/field/heat2d?time_s=20.0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_simulated"] is True
    assert len(body["coordinates"]) == len(body["pinn_values"])
    assert len(body["pinn_values"]) == len(body["reference_values"])
