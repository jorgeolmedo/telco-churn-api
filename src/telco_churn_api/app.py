# -*- coding: utf-8 -*-
from contextlib import asynccontextmanager
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from .schema import ChurnPrediction, CustomerFeatures

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_pipeline.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    yield


app = FastAPI(
    title="Telco Customer Churn API",
    description="Predicts customer churn probability and risk tier.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    model = getattr(app.state, "model", None)
    return {
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict", response_model=ChurnPrediction)
def predict_churn(customer: CustomerFeatures):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_df = pd.DataFrame([customer.model_dump()])
    prob = float(model.predict_proba(input_df)[0, 1])

    if prob >= 0.7:
        risk_tier = "High"
    elif prob >= 0.4:
        risk_tier = "Medium"
    else:
        risk_tier = "Low"

    return ChurnPrediction(
        churn_probability=round(prob, 4),
        churn_prediction=prob >= 0.5,
        risk_tier=risk_tier,
    )