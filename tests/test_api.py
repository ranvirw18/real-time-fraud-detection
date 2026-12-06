from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.api import main


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "get_daily_stats", lambda: [])
    monkeypatch.setattr(main, "log_prediction", lambda *args: None)
    with TestClient(main.app) as test_client:
        yield test_client


def transaction_features() -> dict[str, float]:
    return {
        "Time": 0.0,
        "Amount": 10.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
    }


def test_homepage_serves_prediction_form(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "Fraud Detection" in response.text


def test_health_and_prediction(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_predictions = []
    monkeypatch.setattr(
        main,
        "log_prediction",
        lambda *args: saved_predictions.append(args),
    )

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["n_features"] == 30

    prediction = client.post(
        "/predict",
        json={"features": transaction_features()},
    )
    assert prediction.status_code == 200
    body = prediction.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] is (body["fraud_probability"] >= body["threshold"])
    assert body["logged"] is True
    assert len(saved_predictions) == 1


def test_api_rejects_missing_and_extra_features(client: TestClient) -> None:
    features = transaction_features()
    del features["V28"]
    missing = client.post("/predict", json={"features": features})
    assert missing.status_code == 422

    features = transaction_features()
    features["unexpected"] = 1.0
    extra = client.post("/predict", json={"features": features})
    assert extra.status_code == 422


def test_stats_returns_daily_totals(client: TestClient) -> None:
    response = client.get("/stats")

    assert response.status_code == 200
    assert response.json() == []
