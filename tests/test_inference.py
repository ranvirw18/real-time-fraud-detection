import pytest

from src.ml.inference import FraudInferenceEngine


def test_inference_returns_score_label_and_shap_features() -> None:
    engine = FraudInferenceEngine()
    transaction = {feature: 0.0 for feature in engine.feature_names}
    transaction["Amount"] = 10.0

    score, label, top_features = engine.predict(transaction)

    assert 0.0 <= score <= 1.0
    assert label in (0, 1)
    assert len(top_features) == 10
    assert set(top_features[0]) == {"feature", "value", "shap_value"}


def test_inference_rejects_missing_feature() -> None:
    engine = FraudInferenceEngine()

    with pytest.raises(ValueError, match="Missing transaction feature"):
        engine.predict({"Amount": 10.0})
