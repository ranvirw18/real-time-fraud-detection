"""Load and validate the official ULB credit card fraud CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import get_settings
from src.ml.schema import ALL_COLUMNS, DatasetSchemaError, TARGET_COLUMN, VALID_CLASSES


def load_raw_dataset(path: Path | None = None) -> pd.DataFrame:
    """Read `creditcard.csv` from disk. Does not synthesise rows."""

    csv_path = Path(path) if path is not None else get_settings().raw_dataset_path
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Download the ULB Credit Card Fraud Detection CSV from Kaggle "
            "and place it at data/raw/creditcard.csv, or run "
            "`python -m src.ml.prepare_dataset --download` after configuring "
            "the Kaggle API. See data/README.md."
        )
    frame = pd.read_csv(csv_path)
    validate_dataset(frame, source=str(csv_path))
    return frame


def validate_dataset(frame: pd.DataFrame, source: str = "dataframe") -> None:
    """Fail fast if columns, dtypes, or labels do not match the public dataset."""

    missing = [column for column in ALL_COLUMNS if column not in frame.columns]
    extra = [column for column in frame.columns if column not in ALL_COLUMNS]
    if missing or extra:
        raise DatasetSchemaError(
            f"Unexpected columns in {source}. "
            f"missing={missing or '[]'} extra={extra or '[]'}. "
            "This project only uses Time, V1–V28, Amount, and Class."
        )

    if frame.empty:
        raise DatasetSchemaError(f"{source} contains no rows.")

    if TARGET_COLUMN in frame.columns:
        unique_labels = set(pd.unique(frame[TARGET_COLUMN]))
        invalid = unique_labels - VALID_CLASSES
        if invalid:
            raise DatasetSchemaError(
                f"{source} has invalid Class values {sorted(invalid)}. "
                "Expected only 0 (legitimate) and 1 (potentially fraudulent)."
            )
