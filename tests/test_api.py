from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.main import app
from src.database.database import get_db
from src.database.models import Base


def test_health_and_prediction_with_sqlite(tmp_path) -> None:
    test_engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(bind=test_engine)

    def override_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200

            transaction = {
                "Time": 0.0,
                "Amount": 10.0,
                **{f"V{i}": 0.0 for i in range(1, 29)},
            }
            prediction = client.post("/predict", json=transaction)
            assert prediction.status_code == 200
            body = prediction.json()
            assert 0.0 <= body["score"] <= 1.0
            assert body["label"] in (0, 1)

            history = client.get("/transactions")
            assert history.status_code == 200
            assert len(history.json()) == 1
    finally:
        app.dependency_overrides.clear()


def test_api_rejects_extra_feature() -> None:
    transaction = {
        "Time": 0.0,
        "Amount": 10.0,
        "unexpected": 1.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=transaction)
    assert response.status_code == 422
