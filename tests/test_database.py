from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.database.models import Base, TransactionPrediction


def test_transaction_prediction_persists(tmp_path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'database.db'}")
    Base.metadata.create_all(bind=engine)

    with Session(engine) as session:
        record = TransactionPrediction(
            score=0.75,
            label=1,
            explanation=[{"feature": "V14", "value": -2.0, "shap_value": 1.5}],
        )
        session.add(record)
        session.commit()

        saved = session.query(TransactionPrediction).one()
        assert saved.score == 0.75
        assert saved.label == 1
        assert saved.explanation[0]["feature"] == "V14"
        assert saved.timestamp is not None
