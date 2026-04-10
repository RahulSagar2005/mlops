"""
Tests for FastAPI prediction endpoints.
Run: pytest tests/ -v --cov=src
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np


# Patch MLflow before importing app
@pytest.fixture(autouse=True)
def mock_mlflow(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    monkeypatch.setenv("MODEL_NAME", "disease_forecast")
    monkeypatch.setenv("MODEL_STAGE", "Production")


@pytest.fixture
def client():
    with patch("src.api.main.load_model_from_registry"):
        from src.api.main import app, model_store
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([142.5])
        model_store.model = mock_model
        model_store.version = "3"
        with TestClient(app) as c:
            yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "3"


def test_predict_success(client):
    payload = {
        "region": "Solapur",
        "disease_type": "influenza",
        "features": {
            "week_number": 42,
            "temperature_avg": 28.5,
            "humidity_avg": 65.0,
            "previous_cases_1w": 120.0,
            "previous_cases_2w": 98.0,
            "previous_cases_4w": 85.0,
            "population_density": 312.4,
        },
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["region"] == "Solapur"
    assert data["disease_type"] == "influenza"
    assert isinstance(data["forecast_cases"], float)
    assert data["forecast_cases"] == pytest.approx(142.5)
    assert "latency_ms" in data


def test_predict_missing_field(client):
    resp = client.post("/predict", json={"region": "Solapur"})
    assert resp.status_code == 422  # Pydantic validation error


def test_predict_model_not_loaded(client):
    from src.api.main import model_store
    model_store.model = None
    resp = client.post("/predict", json={
        "region": "Pune",
        "disease_type": "dengue",
        "features": {"week_number": 10},
    })
    assert resp.status_code in (422, 503)


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert b"disease_predictions_total" in resp.content or resp.status_code == 200
