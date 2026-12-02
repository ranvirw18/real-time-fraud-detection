# Dataset

This project uses the **ULB Credit Card Fraud Detection** dataset published on Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Expected file

Place the official CSV at:

```text
data/raw/creditcard.csv
```

The file is not stored in Git because it is large (~150 MB) and redistributing Kaggle datasets without following Kaggle's terms is not appropriate.

## Columns (do not invent extra fields)

| Column | Meaning |
| --- | --- |
| `Time` | Seconds elapsed between this transaction and the first transaction in the dataset |
| `V1`–`V28` | Anonymised PCA components |
| `Amount` | Transaction amount |
| `Class` | `0` = legitimate, `1` = potentially fraudulent |

There are no merchant names, customer identities, or locations in this dataset. Downstream explanations must only refer to these columns.

## How to obtain the file

**Option A — Kaggle website**

1. Create a Kaggle account and accept the dataset terms.
2. Download `creditcard.csv`.
3. Copy it to `data/raw/creditcard.csv`.

**Option B — Kaggle API**

1. Create an API token at https://www.kaggle.com/settings (downloads `kaggle.json`).
2. Place it at `%USERPROFILE%\.kaggle\kaggle.json` (Windows) or `~/.kaggle/kaggle.json` (macOS/Linux).
3. Run:

```bash
python -m src.ml.prepare_dataset --download
```

## Prepared outputs

`python -m src.ml.prepare_dataset` writes a data-quality report to `data/reports/data_quality.json` from the **actual CSV**. It does not fabricate class counts or fill missing files with synthetic transactions.
