"""FastAPI application for real-time fraud scoring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Query
from fastapi.params import Depends
from sqlalchemy.orm import Session

from src.api.schemas import (
    PredictionResponse,
    TransactionFeatures,
    TransactionRecord,
)
from src.ml.inference import FraudInferenceEngine
from src.database.database import create_database_tables, get_db
from src.database.models import TransactionPrediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_database_tables()
    yield


app = FastAPI(
    title="Real-Time Fraud Detection",
    version="0.2.0",
    lifespan=lifespan,
)
engine = FraudInferenceEngine()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": "XGBoost"}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    transaction: TransactionFeatures,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    score, label, top_features = engine.predict(transaction.model_dump())
    timestamp = datetime.now(timezone.utc)
    record = TransactionPrediction(
        score=score,
        label=label,
        explanation=top_features,
        timestamp=timestamp,
    )
    db.add(record)
    db.commit()
    return PredictionResponse(
        score=score,
        label=label,
        top_shap_features=top_features,
    )


@app.get("/transactions", response_model=list[TransactionRecord])
def get_transactions(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[TransactionRecord]:
    records = (
        db.query(TransactionPrediction)
        .order_by(TransactionPrediction.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [
        TransactionRecord(
            id=record.id,
            score=record.score,
            label=record.label,
            explanation=record.explanation,
            timestamp=record.timestamp,
        )
        for record in records
    ]
