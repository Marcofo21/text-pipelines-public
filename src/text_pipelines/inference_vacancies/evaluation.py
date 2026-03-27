"""Evaluation helpers for vacancy label predictions."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


POSITIVE_VALUES = {"1", "yes", "ja", "true", "offer", "offers", "ask", "asks"}
NEGATIVE_VALUES = {"0", "no", "nein", "false", "not_offer", "not_offers", "not_ask", "not_asks"}


def normalize_binary_label(value: object) -> int | None:
    """Normalize common binary labels to 0/1."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        if value in {0, 1}:
            return value
        return None
    if isinstance(value, float):
        if value in {0.0, 1.0}:
            return int(value)
        return None

    normalized = str(value).strip().lower()
    if normalized in POSITIVE_VALUES:
        return 1
    if normalized in NEGATIVE_VALUES:
        return 0
    return None


def summarize_binary_predictions(
    gold: Iterable[object],
    predicted: Iterable[object],
) -> dict[str, float]:
    """Summarize binary prediction quality."""
    gold_values = pd.Series(gold).map(normalize_binary_label)
    predicted_values = pd.Series(predicted).map(normalize_binary_label)
    valid_rows = gold_values.notna() & predicted_values.notna()

    if not valid_rows.any():
        return {
            "n_scored": 0.0,
            "coverage": 0.0,
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    gold_binary = gold_values.loc[valid_rows].astype(int)
    predicted_binary = predicted_values.loc[valid_rows].astype(int)

    tp = int(((gold_binary == 1) & (predicted_binary == 1)).sum())
    tn = int(((gold_binary == 0) & (predicted_binary == 0)).sum())
    fp = int(((gold_binary == 0) & (predicted_binary == 1)).sum())
    fn = int(((gold_binary == 1) & (predicted_binary == 0)).sum())

    n_scored = len(gold_binary)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / n_scored if n_scored else 0.0

    return {
        "n_scored": float(n_scored),
        "coverage": float(n_scored / len(gold_values)),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def validate_binary_frame(df: pd.DataFrame) -> list[str]:
    """Return validation errors for a frame that should contain only binary values."""
    errors: list[str] = []
    for column in df.columns:
        for index, value in df[column].items():
            normalized = normalize_binary_label(value)
            if normalized is None:
                errors.append(f"Row {index}, column '{column}': invalid binary value {value!r}")
    return errors
