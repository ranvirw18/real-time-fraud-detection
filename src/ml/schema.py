"""Canonical feature contract for the ULB credit card fraud dataset.

Training, evaluation, and the future `/predict` API all import this module
so column names and order cannot drift independently.
"""

from __future__ import annotations

PCA_FEATURES: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
FEATURE_COLUMNS: tuple[str, ...] = ("Time", *PCA_FEATURES, "Amount")
TARGET_COLUMN = "Class"
ALL_COLUMNS: tuple[str, ...] = (*FEATURE_COLUMNS, TARGET_COLUMN)

VALID_CLASSES = frozenset({0, 1})


class DatasetSchemaError(ValueError):
    """Raised when a CSV does not match the expected ULB dataset contract."""
