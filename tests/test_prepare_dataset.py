from pathlib import Path

import pandas as pd
import pytest

from src.ml.prepare_dataset import profile_dataset, write_report
from src.ml.schema import ALL_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN


def test_profile_dataset_uses_actual_counts(tmp_path: Path) -> None:
    rows = []
    for label in (0, 0, 1):
        row = {column: 1.0 for column in FEATURE_COLUMNS}
        row["Amount"] = 10.0 if label == 0 else 250.0
        row[TARGET_COLUMN] = label
        rows.append(row)
    frame = pd.DataFrame(rows, columns=list(ALL_COLUMNS))
    source = tmp_path / "fixture.csv"
    frame.to_csv(source, index=False)

    report = profile_dataset(frame, source)

    assert report["n_rows"] == 3
    assert report["class_counts"]["legitimate_0"] == 2
    assert report["class_counts"]["fraudulent_1"] == 1
    assert report["missing_values_total"] == 0
    assert report["fraud_rate"] == pytest.approx(1 / 3)


def test_write_report_creates_json(tmp_path: Path) -> None:
    output = tmp_path / "reports" / "data_quality.json"
    write_report({"n_rows": 1}, output)
    assert output.is_file()
    assert '"n_rows": 1' in output.read_text(encoding="utf-8")
