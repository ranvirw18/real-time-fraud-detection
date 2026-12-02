"""Download (optional) and profile the official Kaggle CSV.

This script never fabricates transactions. If the CSV is missing and download
is not requested or not authenticated, it exits with instructions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, get_settings
from src.ml.data_loader import load_raw_dataset, validate_dataset
from src.ml.schema import TARGET_COLUMN


KAGGLE_DATASET = "mlg-ulb/creditcardfraud"


def download_from_kaggle(destination: Path) -> Path:
    """Download and unzip the Kaggle dataset into data/raw/."""

    destination.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(destination),
        "--force",
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "The Kaggle CLI is not available. Install project requirements "
            "and place kaggle.json in ~/.kaggle/ (see data/README.md)."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Kaggle download failed. Accept the dataset terms on the Kaggle "
            "website and configure API credentials. See data/README.md."
        ) from exc

    zip_files = list(destination.glob("*.zip"))
    for archive in zip_files:
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(destination)

    csv_path = destination / "creditcard.csv"
    if not csv_path.is_file():
        matches = list(destination.rglob("creditcard.csv"))
        if not matches:
            raise FileNotFoundError(
                f"Download finished but creditcard.csv was not found in {destination}."
            )
        csv_path = matches[0]
        if csv_path != destination / "creditcard.csv":
            csv_path.replace(destination / "creditcard.csv")
            csv_path = destination / "creditcard.csv"
    return csv_path


def profile_dataset(frame: pd.DataFrame, source: Path) -> dict:
    """Compute data-quality statistics from the real file only."""

    missing_by_column = frame.isna().sum()
    duplicate_count = int(frame.duplicated().sum())
    class_counts = frame[TARGET_COLUMN].value_counts().sort_index()
    total = int(len(frame))
    fraud_count = int(class_counts.get(1, 0))
    legitimate_count = int(class_counts.get(0, 0))

    amount = frame["Amount"]
    report = {
        "source_file": str(source.resolve()),
        "n_rows": total,
        "n_columns": int(frame.shape[1]),
        "columns": list(frame.columns),
        "missing_values_total": int(missing_by_column.sum()),
        "missing_values_by_column": {
            column: int(count) for column, count in missing_by_column.items() if count
        },
        "duplicate_row_count": duplicate_count,
        "class_counts": {
            "legitimate_0": legitimate_count,
            "fraudulent_1": fraud_count,
        },
        "fraud_rate": fraud_count / total if total else None,
        "amount": {
            "min": float(amount.min()),
            "max": float(amount.max()),
            "mean": float(amount.mean()),
            "median": float(amount.median()),
        },
        "notes": [
            "Class 1 means the transaction was labelled potentially fraudulent in the dataset.",
            "It does not prove that a customer did not authorise the payment.",
            "V1–V28 are anonymised PCA components; do not map them to merchant or identity fields.",
        ],
    }
    return report


def write_report(report: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the ULB credit card fraud dataset and write a quality report."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download creditcard.csv from Kaggle into data/raw/ (requires API credentials).",
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Optional path to creditcard.csv if it is not in data/raw/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    csv_path = args.csv_path or settings.raw_dataset_path

    if args.download and not csv_path.is_file():
        csv_path = download_from_kaggle(settings.data_raw_dir)
    elif args.download and csv_path.is_file():
        print(f"Dataset already present at {csv_path}; skipping download.")

    frame = load_raw_dataset(csv_path)
    validate_dataset(frame, source=str(csv_path))
    report = profile_dataset(frame, csv_path)
    report_path = settings.data_reports_dir / "data_quality.json"
    write_report(report, report_path)

    print(f"Validated dataset: {csv_path}")
    print(f"Rows: {report['n_rows']:,}")
    print(
        "Class counts: "
        f"legitimate={report['class_counts']['legitimate_0']:,} "
        f"fraudulent={report['class_counts']['fraudulent_1']:,}"
    )
    print(f"Missing values: {report['missing_values_total']:,}")
    print(f"Duplicate rows: {report['duplicate_row_count']:,}")
    print(f"Wrote quality report: {report_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
