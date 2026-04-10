"""
Drift detection using Evidently AI.
Compares production input distribution vs training reference distribution.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from src.utils.logger import get_logger

logger = get_logger(__name__)

REFERENCE_PATH = os.getenv("REFERENCE_DATA_PATH", "data/processed/reference.parquet")
PRODUCTION_LOG_PATH = os.getenv("PRODUCTION_LOG_PATH", "data/production_logs/inputs.parquet")
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))  # % features drifted

FEATURE_COLUMNS = [
    "week_number", "temperature_avg", "humidity_avg",
    "previous_cases_1w", "previous_cases_2w", "previous_cases_4w",
    "population_density",
]


def _load_or_generate_reference() -> pd.DataFrame:
    if os.path.exists(REFERENCE_PATH):
        return pd.read_parquet(REFERENCE_PATH)
    rng = np.random.default_rng(42)
    n = 500
    return pd.DataFrame({
        "week_number": rng.integers(1, 53, n),
        "temperature_avg": rng.uniform(15, 40, n),
        "humidity_avg": rng.uniform(30, 95, n),
        "previous_cases_1w": rng.integers(0, 500, n).astype(float),
        "previous_cases_2w": rng.integers(0, 400, n).astype(float),
        "previous_cases_4w": rng.integers(0, 350, n).astype(float),
        "population_density": rng.uniform(100, 1000, n),
    })


def _load_or_generate_production() -> pd.DataFrame:
    if os.path.exists(PRODUCTION_LOG_PATH):
        return pd.read_parquet(PRODUCTION_LOG_PATH).tail(200)
    rng = np.random.default_rng(99)
    n = 200
    # Simulate drift: higher temperatures + shifted case counts
    return pd.DataFrame({
        "week_number": rng.integers(1, 53, n),
        "temperature_avg": rng.uniform(30, 50, n),   # <-- drifted
        "humidity_avg": rng.uniform(30, 95, n),
        "previous_cases_1w": rng.integers(300, 900, n).astype(float),  # <-- drifted
        "previous_cases_2w": rng.integers(250, 800, n).astype(float),
        "previous_cases_4w": rng.integers(200, 750, n).astype(float),
        "population_density": rng.uniform(100, 1000, n),
    })


def run_drift_check() -> Dict[str, Any]:
    """Run Evidently drift report. Returns dict with drift_detected flag."""
    reference = _load_or_generate_reference()[FEATURE_COLUMNS]
    production = _load_or_generate_production()[FEATURE_COLUMNS]

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    report.run(reference_data=reference, current_data=production)

    result_dict = json.loads(report.json())

    # Extract drift summary
    drift_metrics = next(
        (m for m in result_dict.get("metrics", []) if m.get("metric") == "DatasetDriftMetric"),
        {},
    )
    result = drift_metrics.get("result", {})
    n_drifted = result.get("number_of_drifted_columns", 0)
    n_total = result.get("number_of_columns", len(FEATURE_COLUMNS))
    drift_share = n_drifted / max(n_total, 1)

    drift_detected = drift_share >= DRIFT_THRESHOLD

    # Save HTML report
    report_dir = "data/drift_reports"
    os.makedirs(report_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    html_path = f"{report_dir}/drift_{ts}.html"
    report.save_html(html_path)

    logger.info(
        f"Drift check: {n_drifted}/{n_total} features drifted "
        f"(share={drift_share:.2f}, detected={drift_detected})"
    )

    return {
        "drift_detected": drift_detected,
        "drift_share": round(drift_share, 3),
        "n_drifted_features": n_drifted,
        "n_total_features": n_total,
        "threshold": DRIFT_THRESHOLD,
        "report_path": html_path,
        "timestamp": ts,
    }


if __name__ == "__main__":
    result = run_drift_check()
    print(json.dumps(result, indent=2))
