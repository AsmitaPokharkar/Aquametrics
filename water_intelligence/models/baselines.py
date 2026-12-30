"""Runnable stdlib baseline forecasting models for both protocols.

Protocol A (Rolling one-step-ahead): each target date uses actual observations
strictly prior to that date (t-1 or t-7).
Protocol B (Fixed-origin multi-step): forecasts start at a single origin date
and NEVER read actual future demand values for h >= 1.
"""

from __future__ import annotations

from datetime import date, timedelta


def _lookup_prev_or_fallback(
    history: dict[date, float],
    target_date: date,
    lag_days: int,
    fallback: float,
) -> float:
    return history.get(target_date - timedelta(days=lag_days), fallback)


def rolling_one_step_baseline(
    series_by_date: dict[date, float],
    eval_dates: list[str],
    train_mean: float,
    model_name: str,
) -> list[float]:
    """Generate rolling one-step-ahead predictions strictly from dates < target_date."""
    preds: list[float] = []
    for d_iso in eval_dates:
        d = date.fromisoformat(d_iso)
        if model_name == "train_mean":
            preds.append(train_mean)
        elif model_name == "naive_lag_1":
            preds.append(_lookup_prev_or_fallback(series_by_date, d, 1, train_mean))
        elif model_name == "seasonal_naive_lag_7":
            preds.append(_lookup_prev_or_fallback(series_by_date, d, 7, train_mean))
        else:
            raise ValueError(f"Unknown baseline model: {model_name}")
    return preds


def fixed_origin_baseline(
    observed_until_origin: dict[date, float],
    origin_date: str,
    horizon_days: int,
    train_mean: float,
    model_name: str,
) -> list[tuple[str, float]]:
    """Generate fixed-origin multi-step forecasts strictly without future actuals.

    Filters ``observed_until_origin`` to ``date <= origin_date`` defensively so
    future actual observations can never leak into the forecast.
    """
    origin_dt = date.fromisoformat(origin_date)
    # Hard leakage barrier: copy only dates <= origin_date
    safe_history = {d: float(v) for d, v in observed_until_origin.items() if d <= origin_dt}

    results: list[tuple[str, float]] = []
    for h in range(1, horizon_days + 1):
        target_dt = origin_dt + timedelta(days=h)
        if model_name == "train_mean":
            yhat = train_mean
        elif model_name == "naive_lag_1":
            # Recursive: uses previous day's forecast once h > 1 (flat persistence = origin actual)
            yhat = safe_history.get(target_dt - timedelta(days=1), train_mean)
        elif model_name == "seasonal_naive_lag_7":
            # Uses actual t-7 when t-7 <= origin, else previous predicted weekly value
            yhat = safe_history.get(target_dt - timedelta(days=7), train_mean)
        else:
            raise ValueError(f"Unknown baseline model: {model_name}")
        safe_history[target_dt] = yhat
        results.append((target_dt.isoformat(), yhat))
    return results
