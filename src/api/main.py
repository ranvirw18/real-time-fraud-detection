import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.api.schemas import TransactionFeatures
from src.database.db import get_daily_stats, init_db, log_prediction

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "xgb_model.json"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"

model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

config = json.loads(CONFIG_PATH.read_text())
THRESHOLD = float(config.get("threshold", 0.5))
FEATURES = model.get_booster().feature_names or config.get("features")

if not FEATURES:
    raise RuntimeError("No feature names found in model or model_config.json")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Real-Time Fraud Detection API", lifespan=lifespan)


class Transaction(BaseModel):
    features: TransactionFeatures


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "src" / "api" / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD, "n_features": len(FEATURES)}


@app.post("/predict")
def predict(tx: Transaction):
    features = tx.features.model_dump()
    missing = [f for f in FEATURES if f not in features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")

    start = time.perf_counter()
    row = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(row)[0, 1])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    is_fraud = prob >= THRESHOLD

    logged = True
    try:
        log_prediction(prob, is_fraud, THRESHOLD, latency_ms, features)
    except Exception as e:
        logged = False
        print(f"DB logging failed: {e}")

    return {
        "fraud_probability": round(prob, 6),
        "is_fraud": is_fraud,
        "threshold": THRESHOLD,
        "latency_ms": latency_ms,
        "logged": logged,
    }


@app.get("/stats")
def stats():
    return get_daily_stats()
