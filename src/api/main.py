"""
Disease Forecast MLOps — FastAPI Backend
Endpoints: /predict, /health, /metrics, /drift-report
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram

from src.api.schemas import PredictRequest, PredictResponse, HealthResponse
from src.monitoring.drift import run_drift_check
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ── Prometheus custom metrics ─────────────────────────────────────────────────
PREDICTION_COUNTER = Counter(
    "disease_predictions_total",
    "Total prediction requests",
    ["region", "disease_type"],
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

# ── Model holder ──────────────────────────────────────────────────────────────
class ModelStore:
    model: Any = None
    version: str = "unknown"

model_store = ModelStore()


def load_model_from_registry() -> None:
    """Load the Production model from MLflow registry."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(tracking_uri)

    model_name = os.getenv("MODEL_NAME", "disease_forecast")
    model_stage = os.getenv("MODEL_STAGE", "Production")

    logger.info(f"Loading model '{model_name}' @ stage='{model_stage}'")
    try:
        model_uri = f"models:/{model_name}/{model_stage}"
        model_store.model = mlflow.pyfunc.load_model(model_uri)
        client = mlflow.tracking.MlflowClient()
        versions = client.get_latest_versions(model_name, stages=[model_stage])
        model_store.version = versions[0].version if versions else "unknown"
        logger.info(f"Model loaded — version {model_store.version}")
    except Exception as exc:
        logger.warning(f"Could not load from registry ({exc}). Using fallback stub.")
        model_store.model = None  # will return stub prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model_from_registry()
    yield
    logger.info("Shutting down — releasing model resources.")


# ── App factory ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Disease Forecast API",
    description="Real-time disease outbreak & hospital demand forecasting",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=model_store.model is not None,
        model_version=model_store.version,
    )


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(req: PredictRequest):
    start = time.perf_counter()

    if model_store.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        import pandas as pd
        df = pd.DataFrame([req.features])
        raw = model_store.model.predict(df)
        forecast = float(raw[0])
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail="Prediction failed")

    latency = time.perf_counter() - start
    PREDICTION_LATENCY.observe(latency)
    PREDICTION_COUNTER.labels(
        region=req.region,
        disease_type=req.disease_type,
    ).inc()

    return PredictResponse(
        region=req.region,
        disease_type=req.disease_type,
        forecast_cases=forecast,
        model_version=model_store.version,
        latency_ms=round(latency * 1000, 2),
    )


@app.get("/drift-report", tags=["monitoring"])
async def drift_report():
    """Trigger an Evidently drift check against current production inputs."""
    try:
        report = run_drift_check()
        return {"status": "ok", "drift_detected": report["drift_detected"], "details": report}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/reload-model", tags=["ops"])
async def reload_model():
    """Hot-reload the model from MLflow registry without restarting."""
    load_model_from_registry()
    return {"status": "reloaded", "model_version": model_store.version}
