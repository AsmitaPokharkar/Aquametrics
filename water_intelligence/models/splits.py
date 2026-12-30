"""Chronological splitting, context-preserved sequence construction, and train-only scaling.

Guarantees:
1. Splits are strictly chronological per zone (zero random shuffling).
2. Sequence building for validation/test prepends the last ``lookback`` rows from
   the immediately preceding split as historical input context — fixing the
   original notebook bug that dropped the first 7 test days (Mar 22-28).
3. Imputers and scalers fit strictly on training observations only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ChronologicalSplit:
    train_dates: list[str]
    val_dates: list[str]
    test_dates: list[str]


def make_chronological_split_dates(
    sorted_unique_dates: list[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> ChronologicalSplit:
    """Partition sorted unique ISO dates into disjoint chronological train/val/test sets."""
    if sorted_unique_dates != sorted(set(sorted_unique_dates)):
        raise ValueError("Input dates must be strictly sorted and unique.")
    n = len(sorted_unique_dates)
    if n < 10:
        raise ValueError(f"Need at least 10 unique dates to split chronologically, got {n}.")
    if train_ratio <= 0 or val_ratio < 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("Invalid split ratios: require train_ratio > 0, val_ratio >= 0, sum < 1.")

    tr_end = int(n * train_ratio)
    va_end = int(n * (train_ratio + val_ratio))
    return ChronologicalSplit(
        train_dates=sorted_unique_dates[:tr_end],
        val_dates=sorted_unique_dates[tr_end:va_end],
        test_dates=sorted_unique_dates[va_end:],
    )


def build_context_preserved_sequences(
    prior_rows: list[list[float]],
    eval_rows: list[list[float]],
    lookback: int,
    target_col_idx: int = 0,
    eval_dates: list[str] | None = None,
) -> tuple[list[list[list[float]]], list[float], list[str]]:
    """Build supervised sequences for every row in ``eval_rows`` without dropping the first ``lookback`` days.

    Uses ``prior_rows[-lookback:]`` strictly as read-only historical context for the
    earliest evaluation targets. Returns ``(X_seq, y_target, aligned_dates)``.
    """
    if lookback <= 0:
        raise ValueError("lookback must be positive.")
    if len(prior_rows) < lookback:
        raise ValueError(
            f"Need at least {lookback} prior context rows, got {len(prior_rows)}."
        )
    if eval_dates is not None and len(eval_dates) != len(eval_rows):
        raise ValueError("eval_dates length must match eval_rows length.")

    combined = prior_rows[-lookback:] + eval_rows
    X_seq: list[list[list[float]]] = []
    y_target: list[float] = []
    aligned_dates: list[str] = []

    for i in range(lookback, len(combined)):
        X_seq.append(combined[i - lookback : i])
        y_target.append(combined[i][target_col_idx])
        if eval_dates is not None:
            aligned_dates.append(eval_dates[i - lookback])

    return X_seq, y_target, aligned_dates


class TrainOnlyStandardImputerScaler:
    """Leak-free median imputer + z-score standardizer fit strictly on training matrix."""

    def __init__(self) -> None:
        self.medians: list[float] = []
        self.means: list[float] = []
        self.stds: list[float] = []
        self.is_fitted: bool = False

    def fit(self, X_train: list[list[float | None]]) -> "TrainOnlyStandardImputerScaler":
        if not X_train:
            raise ValueError("Cannot fit scaler on empty training matrix.")
        n_cols = len(X_train[0])
        self.medians = []
        self.means = []
        self.stds = []

        for c in range(n_cols):
            col_vals = sorted(float(row[c]) for row in X_train if row[c] is not None)
            if not col_vals:
                med = 0.0
            else:
                mid = len(col_vals) // 2
                med = (
                    col_vals[mid]
                    if len(col_vals) % 2 == 1
                    else 0.5 * (col_vals[mid - 1] + col_vals[mid])
                )
            filled = [med if row[c] is None else float(row[c]) for row in X_train]
            mean = sum(filled) / len(filled)
            var = sum((v - mean) ** 2 for v in filled) / max(1, len(filled))
            std = math.sqrt(var)
            self.medians.append(med)
            self.means.append(mean)
            self.stds.append(std if std > 1e-12 else 1.0)

        self.is_fitted = True
        return self

    def transform(self, X: list[list[float | None]]) -> list[list[float]]:
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fit on training data before transform().")
        out: list[list[float]] = []
        for row in X:
            out.append(
                [
                    ((self.medians[c] if row[c] is None else float(row[c])) - self.means[c])
                    / self.stds[c]
                    for c in range(len(self.medians))
                ]
            )
        return out

    def fit_transform(self, X_train: list[list[float | None]]) -> list[list[float]]:
        return self.fit(X_train).transform(X_train)


def split_records_by_date(
    records: list[dict[str, Any]],
    split: ChronologicalSplit,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_set = set(split.train_dates)
    val_set = set(split.val_dates)
    test_set = set(split.test_dates)
    train = [r for r in records if r["date"] in train_set]
    val = [r for r in records if r["date"] in val_set]
    test = [r for r in records if r["date"] in test_set]
    return train, val, test
