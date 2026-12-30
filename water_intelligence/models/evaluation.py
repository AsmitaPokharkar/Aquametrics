"""Regression metrics and evaluation aggregation helpers (stdlib Python).

Explicitly handles zero or near-zero actual values in MAPE by excluding them
from the denominator and returning ``mape_excluded_count`` so metrics are never
distorted by division-by-zero or exploding percentages.
"""

from __future__ import annotations

import math
from typing import Any

NEAR_ZERO_THRESHOLD = 1e-6


def compute_metrics(
    y_true: list[float],
    y_pred: list[float],
    near_zero_threshold: float = NEAR_ZERO_THRESHOLD,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R², MAPE (with zero exclusion), and sMAPE."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    errors = [a - p for a, p in zip(y_true, y_pred)]
    mae = sum(abs(e) for e in errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)

    mean_y = sum(y_true) / n
    ss_res = sum(e * e for e in errors)
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else None

    valid_mape_terms = [
        abs(a - p) / abs(a) for a, p in zip(y_true, y_pred) if abs(a) > near_zero_threshold
    ]
    excluded = n - len(valid_mape_terms)
    mape = (sum(valid_mape_terms) / len(valid_mape_terms) * 100.0) if valid_mape_terms else None

    smape_terms = []
    for a, p in zip(y_true, y_pred):
        denom = abs(a) + abs(p)
        if denom > near_zero_threshold:
            smape_terms.append(2.0 * abs(a - p) / denom)
    smape = (sum(smape_terms) / len(smape_terms) * 100.0) if smape_terms else None

    return {
        "n": n,
        "actual_mean_liters": round(mean_y, 2),
        "actual_std_liters": round(math.sqrt(ss_tot / n), 2),
        "mae_liters": round(mae, 2),
        "rmse_liters": round(rmse, 2),
        "r2": None if r2 is None else round(r2, 4),
        "mape_percent": None if mape is None else round(mape, 2),
        "mape_excluded_zero_count": excluded,
        "smape_percent": None if smape is None else round(smape, 2),
        "mae_pct_of_mean": round((mae / abs(mean_y)) * 100.0, 2) if abs(mean_y) > near_zero_threshold else None,
    }


def relative_mae_improvement(model_mae: float, baseline_mae: float) -> float | None:
    """Percentage MAE reduction relative to a baseline (>0 means model improved)."""
    if baseline_mae <= NEAR_ZERO_THRESHOLD:
        return None
    return round(((baseline_mae - model_mae) / baseline_mae) * 100.0, 2)
