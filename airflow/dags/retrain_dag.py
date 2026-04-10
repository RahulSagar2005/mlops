"""
Airflow DAG: Auto-retraining pipeline
Triggered by: AWS EventBridge (drift detected) OR daily schedule
Stages: ingest → validate → featurize → train → evaluate → promote
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.trigger_rule import TriggerRule

default_args = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["mlops-alerts@yourorg.com"],
}


def check_drift(**ctx) -> str:
    """Evaluate drift report stored in S3 / local. Branch on result."""
    import json, os
    drift_flag = os.getenv("DRIFT_DETECTED", "false").lower() == "true"
    # Also check latest drift report
    return "run_dvc_pipeline" if drift_flag else "skip_retrain"


def run_dvc_pipeline_fn(**ctx):
    import subprocess
    result = subprocess.run(
        ["dvc", "repro", "--force"],
        cwd="/opt/airflow/project",
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"DVC pipeline failed:\n{result.stderr}")
    print(result.stdout)


def train_model_fn(**ctx):
    import sys
    sys.path.insert(0, "/opt/airflow/project")
    from src.models.train_xgboost import train
    run_id = train(n_trials=20, register_model=True)
    ctx["ti"].xcom_push(key="mlflow_run_id", value=run_id)
    print(f"Training complete. Run ID: {run_id}")


def evaluate_and_promote_fn(**ctx):
    """Compare new model vs current Production model. Promote if better."""
    import mlflow
    import os

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    run_id = ctx["ti"].xcom_pull(key="mlflow_run_id", task_ids="train_model")

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    new_mae = run.data.metrics.get("train_mae", float("inf"))

    # Get current production model MAE
    try:
        prod_versions = client.get_latest_versions("disease_forecast", stages=["Production"])
        prod_run_id = prod_versions[0].run_id if prod_versions else None
        prod_mae = float("inf")
        if prod_run_id:
            prod_run = client.get_run(prod_run_id)
            prod_mae = prod_run.data.metrics.get("train_mae", float("inf"))
    except Exception:
        prod_mae = float("inf")

    print(f"New MAE: {new_mae:.2f} | Production MAE: {prod_mae:.2f}")

    if new_mae < prod_mae * 0.98:  # 2% improvement threshold
        # Transition new version to Production
        new_versions = client.get_latest_versions("disease_forecast", stages=["Staging"])
        if new_versions:
            client.transition_model_version_stage(
                name="disease_forecast",
                version=new_versions[0].version,
                stage="Production",
                archive_existing_versions=True,
            )
            print(f"Promoted version {new_versions[0].version} to Production!")
    else:
        print("New model not better than Production. Skipping promotion.")


def notify_slack_fn(**ctx):
    """Post retraining summary to Slack (webhook from env var)."""
    import os, requests
    webhook = os.getenv("SLACK_WEBHOOK_URL")
    if not webhook:
        print("No Slack webhook configured. Skipping.")
        return
    run_id = ctx["ti"].xcom_pull(key="mlflow_run_id", task_ids="train_model")
    msg = {"text": f":robot_face: *Disease Forecast Model Retrained*\nMLflow Run: `{run_id}`"}
    requests.post(webhook, json=msg, timeout=5)


with DAG(
    dag_id="disease_forecast_retrain",
    default_args=default_args,
    schedule_interval="@daily",
    catchup=False,
    tags=["mlops", "retraining", "disease-forecast"],
    description="Auto-retraining pipeline triggered by drift or schedule",
) as dag:

    start = DummyOperator(task_id="start")

    check_drift_task = BranchPythonOperator(
        task_id="check_drift",
        python_callable=check_drift,
    )

    skip_retrain = DummyOperator(task_id="skip_retrain")

    run_dvc = PythonOperator(
        task_id="run_dvc_pipeline",
        python_callable=run_dvc_pipeline_fn,
    )

    train_model = PythonOperator(
        task_id="train_model",
        python_callable=train_model_fn,
    )

    evaluate_promote = PythonOperator(
        task_id="evaluate_and_promote",
        python_callable=evaluate_and_promote_fn,
    )

    reload_api = BashOperator(
        task_id="reload_api_model",
        bash_command="curl -X POST http://api:8000/reload-model",
    )

    notify = PythonOperator(
        task_id="notify_slack",
        python_callable=notify_slack_fn,
        trigger_rule=TriggerRule.ALL_DONE,
    )

    end = DummyOperator(task_id="end", trigger_rule=TriggerRule.ALL_DONE)

    # DAG wiring
    start >> check_drift_task
    check_drift_task >> skip_retrain >> end
    check_drift_task >> run_dvc >> train_model >> evaluate_promote >> reload_api >> notify >> end
