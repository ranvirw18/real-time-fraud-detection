"""FastAPI application for real-time fraud scoring."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Query

from src.api.schemas import (
    PredictionResponse,
    TransactionFeatures,
    TransactionRecord,
)
from src.ml.inference import FraudInferenceEngine


app = FastAPI(title="Real-Time Fraud Detection", version="0.2.0")
engine = FraudInferenceEngine()
transaction_history: list[dict[str, Any]] = []


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "XGBoost"}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionFeatures) -> PredictionResponse:
    score, label, top_features = engine.predict(transaction.model_dump())
    timestamp = datetime.now(timezone.utc)
    transaction_history.append(
        {
            "id": len(transaction_history) + 1,
            "score": score,
            "label": label,
            "explanation": top_features,
            "timestamp": timestamp,
        }
    )
    return PredictionResponse(
        score=score,
        label=label,
        top_shap_features=top_features,
    )


@app.get("/transactions", response_model=list[TransactionRecord])
def get_transactions(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[TransactionRecord]:
    page = transaction_history[offset : offset + limit]
    return [TransactionRecord.model_validate(record) for record in page]
