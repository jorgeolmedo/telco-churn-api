# Telco Customer Churn API (End-to-End MLOps)

![CI](https://github.com/jorgeolmedo/telco-churn-api/actions/workflows/ci.yml/badge.svg)

An end-to-end machine learning engineering project that trains an **XGBoost** churn classifier, tracks experiments and registers models with **MLflow**, serves real-time predictions via **FastAPI** with strict **Pydantic** validation, runs automated tests with **pytest**, and ships inside a **Docker** container verified by **GitHub Actions CI**.

---

## Architecture

```text
Telco Churn CSV (data/)
        │
        ▼
Training Pipeline (src/train.py)
  ├─ ColumnTransformer + OneHotEncoder + XGBClassifier
  ├─ Experiment tracking & Model Registry (MLflow)
  └─ Serialized artifact (models/churn_pipeline.joblib)
        │
        ▼
REST API (src/app.py + src/schema.py)
  ├─ Lifespan model loading via MODEL_PATH
  ├─ GET  /health   → service & model readiness check
  └─ POST /predict  → churn probability, binary prediction & risk tier
        │
        ▼
Quality & Delivery
  ├─ Deterministic API & 422/503 tests (tests/test_api.py via pytest)
  ├─ Containerized with Docker + uv
  └─ CI pipeline on push/PR (GitHub Actions)
```
---

## Project Structure
```telco-churn-api/
├── .github/workflows/
│   └── ci.yml                      # Automated pytest + Docker build checks
├── data/                           # Kaggle CSV goes here (gitignored)
├── models/
│   └── churn_pipeline.joblib       # Trained sklearn + XGBoost pipeline (local/mounted)
├── notebooks/                      # Exploratory analysis scripts/notebooks
├── reports/figures/                # Exported EDA & evaluation figures
├── src/
│   └── telco_churn_api/
│       ├── __init__.py
│       ├── app.py                  # FastAPI lifespan & endpoints (/health, /predict)
│       ├── schema.py               # Pydantic input/output schemas
│       └── train.py                # Training, evaluation & MLflow logging
├── tests/
│   └── test_api.py                 # tmp_path + monkeypatch API & validation tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml                  # Dependencies & build config (source of truth)
├── README.md
└── uv.lock```