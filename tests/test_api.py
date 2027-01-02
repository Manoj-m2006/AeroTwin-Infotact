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
    assert len(items) == 5
    assert "heat3d_case002" in [i["experiment_id"] for i in items]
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


def test_field_heat1d_and_heat3d_and_metrics() -> None:
    r1 = client.get("/field/heat1d?time_s=1.0")
    assert r1.status_code == 200
    assert r1.json()["unit"] == "dimensionless_theta"

    r3 = client.get("/field/heat3d?time_s=20.0")
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["is_simulated"] is True
    assert len(b3["surface_tris"]) > 100
    assert len(b3["sensors"]) == 12

    rm = client.get("/metrics")
    assert rm.status_code == 200
    m = rm.json()
    assert set(["heat1d", "heat2d", "heat3d", "inverse3d"]).issubset(m.keys())

    p3 = client.post(
        "/predict",
        json={"experiment_id": "heat3d", "time_s": 20.0, "points": [[0.04, 0.0, 0.06]]},
    )
    assert p3.status_code == 200
    assert 300.0 <= p3.json()["predictions"][0] <= 900.0

    ts3 = client.get("/timeseries/heat3d?node_index=10")
    assert ts3.status_code == 200
    ts_body = ts3.json()
    assert len(ts_body["times"]) == 21
    assert len(ts_body["pinn_values"]) == 21
    assert len(ts_body["reference_values"]) == 21

    ts1 = client.get("/timeseries/heat1d?node_index=50")
    assert ts1.status_code == 200
    assert ts1.json()["unit"] == "dimensionless_theta"

    ts2 = client.get("/timeseries/heat2d?node_index=10")
    assert ts2.status_code == 200
    assert ts2.json()["unit"] == "degC"

    bad_t1 = client.get("/field/heat1d?time_s=5.0")
    assert bad_t1.status_code == 422

    # Multi-case Case 002 checks
    f3_c2 = client.get("/field/heat3d_case002?time_s=20.0")
    assert f3_c2.status_code == 200
    assert f3_c2.json()["experiment_id"] == "heat3d_case002"

    ts3_c2 = client.get("/timeseries/heat3d_case002?node_index=10")
    assert ts3_c2.status_code == 200
    assert len(ts3_c2.json()["times"]) == 21

    p3_c2 = client.post(
        "/predict",
        json={"experiment_id": "heat3d_case002", "time_s": 20.0, "points": [[0.04, 0.0, 0.06]]},
    )
    assert p3_c2.status_code == 200
    assert 350.0 <= p3_c2.json()["predictions"][0] <= 1050.0
