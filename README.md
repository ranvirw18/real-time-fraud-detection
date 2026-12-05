# Real-Time Credit Card Fraud Detection

## Project overview

This project trains an XGBoost fraud classifier and serves real-time transaction scores through a FastAPI service. It records scored predictions in MySQL for operational monitoring.

## Dataset

The project uses the ULB Credit Card Fraud Detection dataset: 283K deduplicated transactions, with approximately 0.17% fraud cases. The data is highly imbalanced and contains 30 model features: `Time`, `V1` through `V28`, and `Amount`.

## Model and results

The final deployed decision threshold is **0.97**, selected on the validation set.

Final test results from 56,746 unseen transactions, including 95 fraud cases:

| Metric | Result |
|---|---:|
| True negatives | 56,648 |
| False positives | 3 |
| False negatives | 26 |
| True positives | 69 |
| Fraud precision | 95.83% (69/72) |
| Fraud recall | 72.63% (69/95) |
| Fraud F1-score | 82.63% |

Compared with the old 0.5 threshold, raising the threshold to 0.97 cut false positives from 29 to 3. This is a precision-focused trade-off: the model misses more fraud cases, so recall is lower.

## Architecture

```text
client -> FastAPI -> XGBoost -> MySQL
```

The FastAPI service exposes health, prediction, and daily statistics endpoints. Prediction logging is best-effort: if MySQL logging fails, `/predict` still returns the score and sets `logged` to `false`.

## Setup and run

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start MySQL for local development:

```powershell
docker run -d --name fraud-mysql -e MYSQL_ROOT_PASSWORD=rootpass -e MYSQL_DATABASE=fraud_db -e MYSQL_USER=fraud_user -e MYSQL_PASSWORD=ChangeMe123! -p 3307:3306 -v fraud_mysql_data:/var/lib/mysql mysql:8
```

The database connection can be configured with `FRAUD_DB_URL`. The default is `mysql+pymysql://fraud_user:ChangeMe123!@127.0.0.1:3307/fraud_db`.

Start the API:

```powershell
uvicorn src.api.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API documentation.

## API usage

Check service health:

```powershell
curl http://127.0.0.1:8000/health
```

Score a transaction:

```powershell
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"features\":{\"Time\":0,\"V1\":0,\"V2\":0,\"V3\":0,\"V4\":0,\"V5\":0,\"V6\":0,\"V7\":0,\"V8\":0,\"V9\":0,\"V10\":0,\"V11\":0,\"V12\":0,\"V13\":0,\"V14\":0,\"V15\":0,\"V16\":0,\"V17\":0,\"V18\":0,\"V19\":0,\"V20\":0,\"V21\":0,\"V22\":0,\"V23\":0,\"V24\":0,\"V25\":0,\"V26\":0,\"V27\":0,\"V28\":0,\"Amount\":10}}"
```

The prediction response includes `fraud_probability`, `is_fraud`, `threshold`, `latency_ms`, and `logged`.

`GET /stats` returns daily prediction totals, flagged counts, flag rates, and average latency.

## Project structure

```text
.
|-- src/
|   |-- api/
|   |   `-- main.py
|   |-- database/
|   |   `-- db.py
|   `-- ml/
|-- models/
|-- reports/
|-- notebooks/
|-- data/
|-- tests/
|-- requirements.txt
`-- README.md
```

## Limitations

The model flags transactions that resemble labelled fraud; it cannot determine whether a customer authorised a payment. Results come from one dataset and one train/test split.

## Roadmap

- Planned: Docker Compose for the API and MySQL
- Planned: SHAP explanations
- Planned: pytest test suite
