# Real-Time Credit Card Fraud Detection System

End-to-end machine learning service that scores credit card transactions, estimates fraud **probability**, explains the score with SHAP, and stores results for later review.

This system supports a **simplified bank fraud-monitoring pipeline**. A high score means the transaction looks similar to historically labelled fraud cases. It does **not** prove that a customer failed to authorise a payment.

> **Current status:** Stage 1 — repository structure, environment, and dataset preparation. Training, API, MySQL, Docker, and reported metrics will be added in later stages from real experiments.

## Problem statement

Credit card fraud is rare compared with legitimate spend. Accuracy is a poor objective on this problem because a model that always predicts “legitimate” would still look accurate. The useful questions are:

- How often do we catch labelled fraud (recall)?
- How often are flags actually suspicious (precision)?
- How does the precision-recall trade-off change when we move the decision threshold?
- Can an analyst see **which anonymised features** pushed a score up or down?

## Dataset

[ULB Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle):

- 284,807 transactions and 492 labelled fraud cases in the public dataset description.
- Features: `Time`, `Amount`, `V1`–`V28`, `Class`.
- `Class = 0` legitimate, `Class = 1` potentially fraudulent.
- `V1`–`V28` are PCA components. This project will not invent merchant names, locations, or customer identities.

The CSV is **not** committed to Git. Place it at `data/raw/creditcard.csv` or download it with the Kaggle API. Details: [`data/README.md`](data/README.md).

## Repository layout

```text
real-time-fraud-detection/
├── data/                  # Raw CSV (local), processed outputs, quality reports
├── notebooks/             # EDA notebooks (Stage 2)
├── src/
│   ├── api/               # FastAPI app (later stage)
│   ├── ml/                # Dataset contract, training, inference, SHAP
│   ├── database/          # MySQL access (later stage)
│   └── config.py          # Environment-driven settings
├── models/                # Saved pipelines after training
├── tests/                 # Pytest
├── requirements.txt
├── .env.example           # Credential placeholders only
└── README.md
```

The workspace folder is `real-time-fraud-detection`. Modules still follow the planned `fraud-detection-system` layout (`src/api`, `src/ml`, `src/database`) so the GitHub repository stays flat and easy to clone.

## Environment setup

Python 3.11 or 3.12 is recommended. Python 3.13 is installed on this machine; some native wheels (`shap`, `xgboost`) can lag on brand-new Python versions.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` locally. Do not commit passwords.

## Dataset preparation

After `creditcard.csv` is in `data/raw/`:

```bash
python -m src.ml.prepare_dataset
```

To download via the Kaggle API (requires `kaggle.json` and accepted dataset terms):

```bash
python -m src.ml.prepare_dataset --download
```

The command validates columns against the official schema and writes `data/reports/data_quality.json` from **that file**. It will not generate fake transactions if the CSV is missing.

## Tests (Stage 1)

```bash
python -m pytest
```

Stage 1 tests cover configuration paths, the dataset schema contract, and the profiler using small in-memory fixtures. They do not claim those fixtures are the Kaggle corpus.

## Later stages (not built yet)

- Stage 2: EDA, stratified split, Logistic Regression baseline, XGBoost, class weights vs SMOTE, threshold tuning, SHAP, saved pipeline.
- Stage 3: FastAPI (`/predict`, `/health`, `/transactions`, `/stats`) and MySQL persistence.
- Stage 4: Docker Compose, full API/database tests, GitHub README with **measured** metrics, plots, and screenshots.

## Licence and data terms

Code in this repository is for an internship portfolio. The dataset remains subject to Kaggle and ULB terms. Do not upload `creditcard.csv` or `.env` to GitHub.
