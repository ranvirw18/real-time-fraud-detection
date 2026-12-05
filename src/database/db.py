import json
import os

from sqlalchemy import create_engine, text

DB_URL = os.getenv(
    "FRAUD_DB_URL",
    "mysql+pymysql://fraud_user:ChangeMe123!@127.0.0.1:3307/fraud_db",
)

engine = create_engine(DB_URL, pool_pre_ping=True)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    fraud_probability DOUBLE NOT NULL,
    is_fraud BOOLEAN NOT NULL,
    threshold DOUBLE NOT NULL,
    latency_ms DOUBLE NOT NULL,
    amount DOUBLE NULL,
    features JSON NOT NULL,
    INDEX idx_created_at (created_at),
    INDEX idx_is_fraud (is_fraud)
)
"""


def init_db():
    with engine.begin() as conn:
        conn.execute(text(CREATE_TABLE_SQL))


def log_prediction(fraud_probability, is_fraud, threshold, latency_ms, features):
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """
                INSERT INTO predictions
                (fraud_probability, is_fraud, threshold, latency_ms, amount, features)
                VALUES (:p, :f, :t, :l, :a, :feat)
                """
            ),
            {
                "p": fraud_probability,
                "f": bool(is_fraud),
                "t": threshold,
                "l": latency_ms,
                "a": features.get("Amount"),
                "feat": json.dumps(features),
            },
        )
        return result.lastrowid


def get_daily_stats():
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT DATE(created_at) AS day,
                       COUNT(*) AS total,
                       SUM(is_fraud) AS flagged,
                       ROUND(100 * SUM(is_fraud) / COUNT(*), 2) AS flag_rate_pct,
                       ROUND(AVG(latency_ms), 2) AS avg_latency_ms
                FROM predictions
                GROUP BY DATE(created_at)
                ORDER BY day DESC
                """
            )
        ).mappings().all()
        return [dict(r) for r in rows]
