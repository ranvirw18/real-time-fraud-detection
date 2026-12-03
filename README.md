# Real-Time Credit Card Fraud Detection

End-to-end fraud-scoring project using the ULB credit-card dataset. The system validates transactions, estimates fraud probability with XGBoost, explains scores with SHAP, persists predictions in SQLAlchemy/MySQL, and serves FastAPI endpoints.

> The model flags transactions resembling labelled fraud; it cannot establish whether a customer authorised a payment.

## Architecture

```text
Transaction JSON
      |
      v
FastAPI (/predict, /health, /transactions)
      |
      v
XGBoost model + SHAP explanation
      |
      v
SQLAlchemy -> SQLite (local) or MySQL (Docker)
```

## Repository layout

- `src/ml/prepare_dataset.py`: real Kaggle CSV validation and quality profiling
- `src/ml/inference.py`: reusable model loading, prediction, thresholding, and SHAP output
- `src/api/`: Pydantic schemas and FastAPI endpoints
- `src/database/`: SQLAlchemy models and persistence
- `models/`: saved XGBoost model and model configuration
- `reports/`: measured test metrics and SHAP plots
- `notebooks/`: EDA and model-training experiments
- `tests/`: dataset, inference, API, and database tests

## Dataset

The project uses the [ULB Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

- 284,807 source transactions
- 283,726 rows after exact-deduplicate processing
- 473 fraud cases after deduplication
- 492 fraud cases in the original dataset
- Features: `Time`, `V1`-`V28`, `Amount`
- Target: `Class` (`0` legitimate, `1` potentially fraudulent)

Place `creditcard.csv` at `data/raw/creditcard.csv`. The CSV is not committed because the data has its own terms.

## Measured model results

The test set was not used for threshold selection.

The validation data shortlisted thresholds 0.4 and 0.5:

| Validation threshold | Precision | Recall | F1 | TP | FN | FP |
|---|---:|---:|---:|---:|---:|---:|
| 0.4 | 0.6907 | 0.8816 | 0.7746 | 67 | 9 | 30 |
| 0.5 | 0.7857 | 0.8684 | 0.8250 | 66 | 10 | 18 |

The final deployed threshold is **0.4**. It was selected to be conservative: it catches one additional validation fraud case, accepting 12 additional false alerts.

The locked test result at threshold 0.5 is:

| Metric | Result |
|---|---:|
| Average precision | 0.8229 |
| Precision | 0.7238 |
| Recall | 0.8000 |
| F1 | 0.7600 |
| True negatives | 56,622 |
| False positives | 29 |
| False negatives | 19 |
| True positives | 76 |

These are real notebook outputs. No separate test-set metrics are claimed for threshold 0.4.

## Local setup

Python 3.13 is supported by the current environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Prepare and profile the real dataset:

```powershell
python -m src.ml.prepare_dataset
python -m pytest -q
```

Run the API locally with SQLite:

```powershell
uvicorn src.api.main:app --reload
```

Open `http://localhost:8000/docs`.

Example prediction:

```powershell
$body = @{
  Time = 0
  Amount = 10
} 
for ($i = 1; $i -le 28; $i++) {
  $body["V$i"] = 0
}
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body ($body | ConvertTo-Json)
```

## Docker

Docker Compose starts the API and MySQL:

```powershell
$env:MYSQL_PASSWORD = "change_me"
$env:MYSQL_ROOT_PASSWORD = "change_root_me"
docker compose up --build
```

The API is available at `http://localhost:8000`.

## API endpoints

- `GET /health`: service and model status
- `POST /predict`: score a transaction and return label plus top SHAP features
- `GET /transactions?limit=100&offset=0`: read persisted predictions

## Data and secret handling

- Do not commit `data/raw/creditcard.csv`
- Do not commit `.env`
- Use environment variables for database credentials
- The API persists score, label, explanation, and timestamp
