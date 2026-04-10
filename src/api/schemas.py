"""Pydantic request/response schemas."""
from pydantic import BaseModel, Field
from typing import Dict, Any


class PredictRequest(BaseModel):
    region: str = Field(..., example="Solapur")
    disease_type: str = Field(..., example="influenza")
    features: Dict[str, Any] = Field(
        ...,
        example={
            "week_number": 42,
            "temperature_avg": 28.5,
            "humidity_avg": 65.0,
            "previous_cases_1w": 120,
            "previous_cases_2w": 98,
            "previous_cases_4w": 85,
            "population_density": 312.4,
        },
    )

    model_config = {"json_schema_extra": {"example": {
        "region": "Solapur",
        "disease_type": "influenza",
        "features": {
            "week_number": 42,
            "temperature_avg": 28.5,
            "humidity_avg": 65.0,
            "previous_cases_1w": 120,
            "previous_cases_2w": 98,
            "previous_cases_4w": 85,
            "population_density": 312.4,
        },
    }}}


class PredictResponse(BaseModel):
    region: str
    disease_type: str
    forecast_cases: float
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
