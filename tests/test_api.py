import importlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


class DummyChurnPipeline:
    """Picklable stand-in matching the sklearn Pipeline interface."""

    def __init__(self, churn_prob: float = 0.8) -> None:
        self.churn_prob = churn_prob

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        p1 = np.full(len(df), self.churn_prob, dtype=float)
        return np.column_stack([1.0 - p1, p1])


VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 1026.0,
}


def _client_with_model(monkeypatch: pytest.MonkeyPatch, model_path: Path) -> TestClient:
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    import telco_churn_api.app as app_module

    app_module = importlib.reload(app_module)
    return TestClient(app_module.app)


def test_health_and_predict_with_dummy_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    artifact = tmp_path / "churn_pipeline.joblib"
    joblib.dump(DummyChurnPipeline(churn_prob=0.8), artifact)

    with _client_with_model(monkeypatch, artifact) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        response = client.post("/predict", json=VALID_CUSTOMER)
        assert response.status_code == 200
        assert response.json() == {
            "churn_probability": 0.8,
            "churn_prediction": True,
            "risk_tier": "High",
        }


def test_predict_returns_503_when_model_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    missing = tmp_path / "missing.joblib"

    with _client_with_model(monkeypatch, missing) as client:
        assert client.get("/health").json() == {"status": "ok", "model_loaded": False}
        response = client.post("/predict", json=VALID_CUSTOMER)
        assert response.status_code == 503


@pytest.mark.parametrize(
    "field,value",
    [
        ("Contract", "Ten years"),
        ("tenure", -5),
        ("TotalCharges", -1.0),
    ],
)
def test_predict_validation_errors_return_422(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, value
):
    artifact = tmp_path / "churn_pipeline.joblib"
    joblib.dump(DummyChurnPipeline(), artifact)
    bad_payload = {**VALID_CUSTOMER, field: value}

    with _client_with_model(monkeypatch, artifact) as client:
        assert client.post("/predict", json=bad_payload).status_code == 422


def test_predict_missing_field_returns_422(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    artifact = tmp_path / "churn_pipeline.joblib"
    joblib.dump(DummyChurnPipeline(), artifact)
    incomplete = {k: v for k, v in VALID_CUSTOMER.items() if k != "MonthlyCharges"}

    with _client_with_model(monkeypatch, artifact) as client:
        assert client.post("/predict", json=incomplete).status_code == 422