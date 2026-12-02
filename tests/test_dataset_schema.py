"""Unit tests for the dataset contract. Fixtures are tiny and labelled as tests."""

from pathlib import Path

import pandas as pd
import pytest

from src.ml.data_loader import load_raw_dataset, validate_dataset
from src.ml.schema import ALL_COLUMNS, DatasetSchemaError, FEATURE_COLUMNS, TARGET_COLUMN


def _valid_frame() -> pd.DataFrame:
    row = {column: 0.0 for column in FEATURE_COLUMNS}
    row[TARGET_COLUMN] = 0
    return pd.DataFrame([row], columns=list(ALL_COLUMNS))


def test_expected_column_count() -> None:
    assert len(FEATURE_COLUMNS) == 30
    assert ALL_COLUMNS[-1] == "Class"
    assert FEATURE_COLUMNS[0] == "Time"
    assert FEATURE_COLUMNS[-1] == "Amount"


def test_validate_dataset_accepts_contract_columns() -> None:
    validate_dataset(_valid_frame(), source="test-fixture")


def test_validate_dataset_rejects_extra_columns() -> None:
    frame = _valid_frame()
    frame["MerchantName"] = "not-in-dataset"
    with pytest.raises(DatasetSchemaError, match="Unexpected columns"):
        validate_dataset(frame, source="test-fixture")


def test_validate_dataset_rejects_invalid_class_labels() -> None:
    frame = _valid_frame()
    frame.loc[0, TARGET_COLUMN] = 2
    with pytest.raises(DatasetSchemaError, match="invalid Class"):
        validate_dataset(frame, source="test-fixture")


def test_load_raw_dataset_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "creditcard.csv"
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_raw_dataset(missing)


def test_load_raw_dataset_reads_valid_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "creditcard.csv"
    _valid_frame().to_csv(csv_path, index=False)
    loaded = load_raw_dataset(csv_path)
    assert list(loaded.columns) == list(ALL_COLUMNS)
    assert len(loaded) == 1
