"""Reusable XGBoost fraud inference and SHAP explanations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import shap
from xgboost import XGBClassifier

from src.config import PROJECT_ROOT
from src.ml.schema import FEATURE_COLUMNS


class FraudInferenceEngine:
    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path or PROJECT_ROOT / "models" / "xgb_model.json")
        self.config_path = Path(config_path or PROJECT_ROOT / "models" / "model_config.json")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Model config not found: {self.config_path}")

        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.threshold = float(config["threshold"])
        self.feature_names = list(config.get("feature_names", FEATURE_COLUMNS))
        if set(self.feature_names) != set(FEATURE_COLUMNS):
            raise ValueError("Model config feature_names do not match the dataset schema")

        self.model = XGBClassifier()
        self.model.load_model(str(self.model_path))
        self.explainer = shap.TreeExplainer(self.model)

    def predict(
        self,
        transaction: Mapping[str, float],
    ) -> tuple[float, int, list[dict[str, object]]]:
        values: dict[str, float] = {}
        for feature in self.feature_names:
            if feature not in transaction:
                raise ValueError(f"Missing transaction feature: {feature}")
            value = float(transaction[feature])
            if not math.isfinite(value):
                raise ValueError(f"Feature {feature} must be finite")
            values[feature] = value

        import pandas as pd

        frame = pd.DataFrame([values], columns=self.feature_names)
        score = float(self.model.predict_proba(frame)[0, 1])
        label = int(score >= self.threshold)

        explanation = self.explainer(frame)
        shap_values = np.asarray(explanation.values[0], dtype=float)
        top_indices = np.argsort(np.abs(shap_values))[::-1][:10]
        top_features = [
            {
                "feature": self.feature_names[index],
                "value": values[self.feature_names[index]],
                "shap_value": float(shap_values[index]),
            }
            for index in top_indices
        ]
        return score, label, top_features
