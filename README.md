# Real-Time Credit Card Fraud Detection

An XGBoost model scores credit-card transactions through a FastAPI service. The service logs predictions to MySQL and exposes a small browser demo, interactive API docs, and daily prediction statistics.

## Model results

The deployed decision threshold is **0.97**, selected on the validation set. On 56,746 held-out transactions, including 95 fraud cases:

| Metric | Result |
|---|---:|
| True negatives | 56,648 |
| False positives | 3 |
| False negatives | 26 |
| True positives | 69 |
| Fraud precision | 95.83% (69/72) |
| Fraud recall | 72.63% (69/95) |
| Fraud F1-score | 82.63% |

This threshold favors precision: it reduces false positives, but misses some fraud. Results come from one dataset and one train/test split; the model cannot determine whether a customer authorized a transaction.

## Run with Docker Compose

Requirements: Docker Desktop with Compose enabled.

From the repository root:

```powershell
docker compose up --build
```

Open:

- **http://127.0.0.1:8000/** — transaction scoring demo
- **http://127.0.0.1:8000/docs** — interactive API documentation
- **http://127.0.0.1:8000/health** — service health

Stop the services with **Ctrl+C**. To stop and remove the containers later, run `docker compose down`. The MySQL data volume is retained.

## Run locally on Windows

Create the Python environment and install dependencies once:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the local MySQL container once:

```powershell
docker run -d --name fraud-mysql -e MYSQL_ROOT_PASSWORD=rootpass -e MYSQL_DATABASE=fraud_db -e MYSQL_USER=fraud_user -e MYSQL_PASSWORD=ChangeMe123! -p 3307:3306 -v fraud_mysql_data:/var/lib/mysql mysql:8
```

Each time you run locally, activate Docker Desktop and run:

```powershell
.\run.ps1
```

The script starts the existing MySQL container and launches the API. Keep the terminal open while using the app; stop the API with **Ctrl+C**. To run the commands manually instead:

```powershell
.\.venv\Scripts\Activate.ps1
docker start fraud-mysql
python -m uvicorn src.api.main:app --reload
```

The local API uses `FRAUD_DB_URL`, defaulting to `mysql+pymysql://fraud_user:ChangeMe123!@127.0.0.1:3307/fraud_db`.

## API

`POST /predict` accepts all 30 numeric features: `Time`, `V1` through `V28`, and `Amount`. The response contains the fraud probability, threshold decision, inference latency, and whether the prediction was logged. `GET /stats` returns daily prediction totals and flagged counts.

Example request from PowerShell:

```powershell
$features = @{ Time = 0; Amount = 10 }
1..28 | ForEach-Object { $features["V$_"] = 0 }
$body = @{ features = $features } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

For a real prediction, use the transaction's actual feature values. The all-zero values above are only a smoke test.

## Tests

With the virtual environment active:

```powershell
python -m pytest -q
```

## Project structure

```text
src/
  api/          FastAPI routes, request validation, and browser demo
  database/     MySQL persistence
  ml/           Dataset preparation and inference utilities
models/         Trained model and model configuration
reports/        Evaluation metrics and SHAP artifacts
tests/          Automated tests
notebooks/      Exploration and model training
```
