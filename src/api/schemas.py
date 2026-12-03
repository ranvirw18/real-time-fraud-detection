"""Pydantic request and response schemas for the fraud API."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.ml.schema import FEATURE_COLUMNS


class TransactionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Time: float = Field(..., ge=0)
    Amount: float = Field(..., ge=0)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @field_validator(*FEATURE_COLUMNS)
    @classmethod
    def validate_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("feature values must be finite")
        return value


class ShapFeature(BaseModel):
    feature: str
    value: float
    shap_value: float


class PredictionResponse(BaseModel):
    score: float = Field(..., ge=0, le=1)
    label: Literal[0, 1]
    top_shap_features: list[ShapFeature]


class TransactionRecord(BaseModel):
    id: int
    score: float
    label: Literal[0, 1]
    explanation: list[ShapFeature]
    timestamp: datetime

