# 🦠 Disease Forecast MLOps Platform

> **Real-Time Disease Outbreak & Hospital Demand Forecasting**  
> End-to-end MLOps pipeline: data ingestion → training → CI/CD → monitoring → auto-retraining

---

## Architecture Overview

```
CDC / WHO APIs → Kafka → S3 (raw)
                          ↓
                    DVC Pipeline
                 (validate → featurize → split)
                          ↓
               MLflow Experiment Tracking
                 XGBoost + LSTM + Optuna
                          ↓
              FastAPI (Docker) → AWS ECR
                          ↓
           GitHub Actions CI/CD → EC2 Auto Scaling
                          ↓
          React Dashboard ← ALB → FastAPI Backend
                          ↓
     Prometheus + Grafana + Evidently (drift monitoring)
                          ↓
           EventBridge → Airflow DAG (auto-retrain)
```

---

## 🚀 Quick Start (Docker)

```bash
# 1. Clone & enter project
git clone https://github.com/yourorg/disease-forecast-mlops
cd disease-forecast-mlops

# 2. Copy env file
cp .env.example .env
# Edit .env with your AWS credentials (or leave defaults for local MinIO)

# 3. Start full local stack
docker-compose up --build

# Services will be available at:
# API:        http://localhost:8000/docs
# MLflow UI:  http://localhost:5000
# Airflow:    http://localhost:8080  (admin/admin)
# Grafana:    http://localhost:3001  (admin/admin)
# MinIO:      http://localhost:9001  (minioadmin/minioadmin)
# Frontend:   http://localhost:3000
```

---

## 📁 Repository Structure

```
disease-forecast-mlops/
├── .github/workflows/
│   └── deploy.yml          # CI/CD: test → build → staging → prod
├── pipeline/
│   ├── dvc.yaml            # DVC pipeline stages
│   ├── params.yaml         # Hyperparams tracked by DVC
│   └── stages/             # ingest.py, validate.py, featurize.py, split.py
├── src/
│   ├── api/
│   │   ├── main.py         # FastAPI app
│   │   └── schemas.py      # Pydantic schemas
│   ├── models/
│   │   └── train_xgboost.py # XGBoost + Optuna + MLflow
│   ├── monitoring/
│   │   └── drift.py        # Evidently AI drift detection
│   └── utils/
│       └── logger.py       # Structured logging
├── frontend/               # React + Vite dashboard
├── infra/
│   ├── terraform/          # VPC, EC2, ALB, S3, ECR
│   └── prometheus.yml      # Prometheus scrape config
├── airflow/dags/
│   └── retrain_dag.py      # Auto-retraining DAG
├── tests/
│   └── test_api.py         # pytest unit + integration tests
├── Dockerfile              # Multi-stage Docker build
├── docker-compose.yml      # Full local dev stack
└── requirements.txt
```

---

## 🔧 Phase Build Order

| Phase | Week | What You Build |
|-------|------|---------------|
| 1 — Foundation | 1-2 | GitHub repo, DVC + S3, data ingestion, Great Expectations |
| 2 — Model Training | 3-4 | MLflow server, XGBoost, LSTM, Optuna HPO, Model Registry |
| 3 — Backend API | 5 | FastAPI /predict, Docker, ECR, pytest 80%+ coverage |
| 4 — Infra + CI/CD | 6-7 | Terraform VPC/EC2/ALB, GitHub Actions, staging env |
| 5 — Frontend | 8 | React dashboard, S3 + CloudFront |
| 6 — Monitoring | 9-10 | Prometheus + Grafana, Evidently, Airflow, EventBridge |

---

## 🐳 Docker Commands

```bash
# Build only the API
docker build -t forecast-api .

# Run API standalone
docker run -p 8000:8000 \
  -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 \
  forecast-api

# Scale API containers
docker-compose up --scale api=3

# View logs
docker-compose logs -f api

# Stop everything
docker-compose down -v
```

---

## 🧪 Running Tests

```bash
# Inside Docker
docker-compose run --rm api pytest tests/ -v --cov=src

# Locally
pip install -r requirements.txt
pytest tests/ -v --cov=src --cov-report=html
```

---

## 📊 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Model load status + version |
| `POST` | `/predict` | Get forecast for region + disease |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/drift-report` | Run Evidently drift check |
| `POST` | `/reload-model` | Hot-reload model from MLflow |
| `GET` | `/docs` | Swagger UI |

---

## 🌍 Datasets

- **CDC FluView** — weekly influenza surveillance (free API)
- **WHO Disease Outbreak News** — international records
- **ICMR / NHP India** — national health data
- **OpenWeatherMap** — temperature + humidity features
- **Synthea** — synthetic patient data for hospital demand

---

## 📝 Key Design Decisions

**DVC over plain S3**: Git-like semantics for data. `dvc checkout` reproduces any historical experiment exactly.

**MLflow over custom logging**: Query 50+ runs by RMSE in a UI. One-API-call model promotion.

**ALB + Auto Scaling over single EC2**: Traffic spikes during flu season are automatic. Zero manual intervention.

**Evidently + EventBridge**: Retraining only triggers when input distribution actually shifts — no wasted compute from arbitrary schedules.

**Multi-stage Docker**: Builder stage installs deps; runtime stage is minimal, non-root, with health checks.
