"""Validation-calibrated residual prediction intervals (split-conformal quantile).

Strictly separates:
- **Protocol A — Rolling one-step-ahead** prediction intervals
- **Protocol B — Fixed-origin multi-step (h=1..7)** prediction intervals

Zero test leakage: Half-widths (80% and 95%) are calibrated strictly on
absolute residuals from the **validation split**. Test residuals are used
exclusively to measure empirical coverage and average interval width.

Finite-sample split-conformal validity rule:
    rank = ceil((n_cal + 1) * nominal_coverage)
A finite distribution-free interval exists ONLY when ``rank <= n_cal``:
- For 80% coverage: requires ``n_cal >= 4``.
- For 95% coverage: requires ``n_cal >= 19``.
When ``rank > n_cal`` (e.g. ``n_cal = 15`` at 95% -> ``rank = 16 > 15``),
this module explicitly returns ``INSUFFICIENT_CALIBRATION_SAMPLE`` instead of
silently clamping to the sample maximum.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict
from datetime import date, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Any

from water_intelligence.config import DEFAULT_DB_PATH, PROCESSED_DIR, SYNTHETIC_DIR
from water_intelligence.features.engineering import FeatureConfig, build_features, load_csv_records
from water_intelligence.models.forecasting import FORECAST_HORIZON, fixed_origin_ridge_forecast
from water_intelligence.models.splits import make_chronological_split_dates
from water_intelligence.models.tabular import RidgeLinearModel


def min_required_calibration_n(nominal_coverage: float) -> int:
    """Minimum calibration sample size required for finite split-conformal coverage."""
    if not (0.0 < nominal_coverage < 1.0):
        raise ValueError("nominal_coverage must lie strictly in (0, 1).")
    cov = Fraction(str(nominal_coverage))
    return math.ceil(cov / (1 - cov))


def conformal_half_width(abs_residuals: list[float], nominal_coverage: float) -> float | None:
    """Compute finite-sample split-conformal half-width, or ``None`` if ``rank > n``."""
    if not abs_residuals:
        raise ValueError("Cannot calibrate interval half-width from empty residual list.")
    if not (0.0 < nominal_coverage < 1.0):
        raise ValueError("nominal_coverage must lie strictly in (0, 1).")
    s = sorted(abs(r) for r in abs_residuals)
    n = len(s)
    rank = math.ceil((n + 1) * nominal_coverage)
    if rank > n:
        return None
    return float(s[rank - 1])


def evaluate_interval_coverage(
    y_true: list[float],
    y_pred: list[float],
    half_width: float,
    nominal_coverage: float,
) -> dict[str, Any]:
    """Evaluate empirical coverage and average interval width (lower clipped at 0)."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    covered = 0
    widths: list[float] = []
    for a, p in zip(y_true, y_pred):
        lo = max(0.0, p - half_width)
        hi = p + half_width
        widths.append(hi - lo)
        if lo <= a <= hi:
            covered += 1
    return {
        "status": "VALID_CONFORMAL",
        "nominal_coverage": nominal_coverage,
        "empirical_coverage": round(covered / n, 4),
        "covered_count": covered,
        "n_eval": n,
        "half_width_liters": round(half_width, 2),
        "avg_interval_width_liters": round(sum(widths) / n, 2),
    }


def _insufficient_interval(n_cal: int, nominal_coverage: float) -> dict[str, Any]:
    rank = math.ceil((n_cal + 1) * nominal_coverage)
    min_n = min_required_calibration_n(nominal_coverage)
    return {
        "status": "INSUFFICIENT_CALIBRATION_SAMPLE",
        "nominal_coverage": nominal_coverage,
        "n_calibration": n_cal,
        "computed_rank": rank,
        "required_min_n_cal": min_n,
        "empirical_coverage": None,
        "half_width_liters": None,
        "avg_interval_width_liters": None,
        "reason": (
            f"ceil(({n_cal} + 1) * {nominal_coverage}) = {rank} > n_cal ({n_cal}); "
            f"finite distribution-free split-conformal {int(nominal_coverage * 100)}% "
            f"interval requires n_cal >= {min_n}."
        ),
    }


def _collect_rolling_origin_residuals_by_horizon(
    model: RidgeLinearModel,
    series_by_date: dict[date, float],
    records_by_date: dict[date, dict[str, Any]],
    feature_cols: tuple[str, ...],
    eval_dates: list[str],
    horizon_days: int = FORECAST_HORIZON,
) -> tuple[dict[int, list[float]], dict[int, list[float]], dict[int, list[float]]]:
    """Non-overlapping weekly fixed-origin forecasts returning (y_true, y_pred, abs_resid) per horizon."""
    y_true_h: dict[int, list[float]] = {h: [] for h in range(1, horizon_days + 1)}
    y_pred_h: dict[int, list[float]] = {h: [] for h in range(1, horizon_days + 1)}
    abs_res_h: dict[int, list[float]] = {h: [] for h in range(1, horizon_days + 1)}

    origin_indices = list(range(0, max(0, len(eval_dates) - horizon_days + 1), horizon_days))
    for oi in origin_indices:
        o_dt = date.fromisoformat(eval_dates[oi]) - timedelta(days=1)
        if not all((o_dt + timedelta(days=h)) in series_by_date for h in range(1, horizon_days + 1)):
            continue
        obs_o = {d: v for d, v in series_by_date.items() if d <= o_dt}
        preds = fixed_origin_ridge_forecast(
            model, obs_o, o_dt.isoformat(), horizon_days, records_by_date, feature_cols
        )
        for h_idx, (t_iso, yhat) in enumerate(preds, start=1):
            yt = series_by_date[date.fromisoformat(t_iso)]
            y_true_h[h_idx].append(yt)
            y_pred_h[h_idx].append(yhat)
            abs_res_h[h_idx].append(abs(yt - yhat))
    return y_true_h, y_pred_h, abs_res_h


def run_uncertainty_analysis(
    output_dir: Path = PROCESSED_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    persist_to_sqlite: bool = True,
) -> dict[str, Any]:
    """Calibrate 80%/95% intervals strictly on validation residuals and evaluate out-of-sample."""
    output_dir.mkdir(parents=True, exist_ok=True)
    syn_rows = load_csv_records(SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv")
    by_zone: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in syn_rows:
        by_zone[r["zone_id"]].append(r)

    protocol_a_by_zone: dict[str, Any] = {}
    protocol_b_by_zone: dict[str, Any] = {}
    sql_interval_updates: list[tuple[float, float, int, str]] = []

    for zid in sorted(by_zone.keys()):
        z_sorted = sorted(by_zone[zid], key=lambda r: r["date"])
        dates = [r["date"] for r in z_sorted]
        split = make_chronological_split_dates(dates, train_ratio=0.70, val_ratio=0.15)
        train_set, val_set, test_set = set(split.train_dates), set(split.val_dates), set(split.test_dates)

        series_by_date = {date.fromisoformat(r["date"]): float(r["demand_liters"]) for r in z_sorted}
        records_by_date = {date.fromisoformat(r["date"]): r for r in z_sorted}

        fds = build_features(z_sorted, "synthetic_2y_5zones", FeatureConfig(include_same_day_weather=False))
        fcols = fds.feature_columns

        # Fit Ridge model STRICTLY on training split only
        train_rows = [r for r in fds.rows if r.date in train_set and not r.has_missing_history]
        val_rows = [r for r in fds.rows if r.date in val_set and not r.has_missing_history]
        test_rows = [r for r in fds.rows if r.date in test_set and not r.has_missing_history]

        model = RidgeLinearModel(alpha=5.0).fit(
            [[r.features[c] for c in fcols] for r in train_rows],
            [r.target for r in train_rows],
        )

        # --- Protocol A: Rolling one-step-ahead ---
        val_y_a = [r.target for r in val_rows]
        val_preds_a = model.predict([[r.features[c] for c in fcols] for r in val_rows])
        val_abs_res_a = [abs(a - p) for a, p in zip(val_y_a, val_preds_a)]
        hw80_a = conformal_half_width(val_abs_res_a, 0.80)
        hw95_a = conformal_half_width(val_abs_res_a, 0.95)

        test_y_a = [r.target for r in test_rows]
        test_preds_a = model.predict([[r.features[c] for c in fcols] for r in test_rows])

        i80_a = (
            {
                **evaluate_interval_coverage(test_y_a, test_preds_a, hw80_a, 0.80),
                "validation_empirical_coverage": evaluate_interval_coverage(val_y_a, val_preds_a, hw80_a, 0.80)["empirical_coverage"],
            }
            if hw80_a is not None
            else _insufficient_interval(len(val_abs_res_a), 0.80)
        )
        i95_a = (
            {
                **evaluate_interval_coverage(test_y_a, test_preds_a, hw95_a, 0.95),
                "validation_empirical_coverage": evaluate_interval_coverage(val_y_a, val_preds_a, hw95_a, 0.95)["empirical_coverage"],
            }
            if hw95_a is not None
            else _insufficient_interval(len(val_abs_res_a), 0.95)
        )

        protocol_a_by_zone[zid] = {
            "protocol": "rolling_one_step_ahead",
            "calibration_split": "validation",
            "n_calibration": len(val_abs_res_a),
            "n_test_eval": len(test_y_a),
            "interval_80": i80_a,
            "interval_95": i95_a,
        }

        if hw80_a is not None:
            for r, p in zip(test_rows, test_preds_a):
                lo80 = round(max(0.0, p - hw80_a), 2)
                hi80 = round(p + hw80_a, 2)
                sql_interval_updates.append((lo80, hi80, int(r.date.replace("-", "")), zid))

        # --- Protocol B: Fixed-origin multi-step (h = 1..7) ---
        val_yt_h, val_yp_h, val_res_h = _collect_rolling_origin_residuals_by_horizon(
            model, series_by_date, records_by_date, fcols, split.val_dates, FORECAST_HORIZON
        )
        test_yt_h, test_yp_h, _ = _collect_rolling_origin_residuals_by_horizon(
            model, series_by_date, records_by_date, fcols, split.test_dates, FORECAST_HORIZON
        )

        horizons_out: dict[str, Any] = {}
        for h in range(1, FORECAST_HORIZON + 1):
            n_cal = len(val_res_h[h])
            hw80_h = conformal_half_width(val_res_h[h], 0.80)
            hw95_h = conformal_half_width(val_res_h[h], 0.95)

            i80_h = (
                {
                    **evaluate_interval_coverage(test_yt_h[h], test_yp_h[h], hw80_h, 0.80),
                    "validation_empirical_coverage": evaluate_interval_coverage(val_yt_h[h], val_yp_h[h], hw80_h, 0.80)["empirical_coverage"],
                    "n_calibration": n_cal,
                }
                if hw80_h is not None
                else _insufficient_interval(n_cal, 0.80)
            )
            i95_h = (
                {
                    **evaluate_interval_coverage(test_yt_h[h], test_yp_h[h], hw95_h, 0.95),
                    "validation_empirical_coverage": evaluate_interval_coverage(val_yt_h[h], val_yp_h[h], hw95_h, 0.95)["empirical_coverage"],
                    "n_calibration": n_cal,
                }
                if hw95_h is not None
                else _insufficient_interval(n_cal, 0.95)
            )

            horizons_out[f"h{h}"] = {
                "n_calibration": n_cal,
                "n_test_eval": len(test_yt_h[h]),
                "interval_80": i80_h,
                "interval_95": i95_h,
                "small_sample_warning": n_cal < 30,
            }

        protocol_b_by_zone[zid] = {
            "protocol": "fixed_origin_recursive_multi_step",
            "calibration_split": "validation_non_overlapping_weekly_origins",
            "horizons": horizons_out,
        }

    report = {
        "method": "split_conformal_empirical_residual_quantile",
        "quantile_rank_formula": "rank = ceil((n_cal + 1) * nominal_coverage); finite only when rank <= n_cal",
        "minimum_n_cal_requirements": {
            "80_percent": min_required_calibration_n(0.80),
            "95_percent": min_required_calibration_n(0.95),
        },
        "model_calibrated": "ridge_linear_stdlib",
        "calibration_policy": "Validation residuals ONLY — test residuals are never used to calibrate interval widths.",
        "sqlite_interval_note": "SQLite fact_forecast.lower_80_liters / upper_80_liters store Protocol A (rolling 1-step) 80% validation-calibrated intervals for synthetic_2y_5zones ridge_linear_stdlib only. Protocol B intervals are stored strictly in JSON; original_test_13d rows remain NULL/untouched.",
        "synthetic_2y_5zones": {
            "protocol_a_rolling_one_step": protocol_a_by_zone,
            "protocol_b_fixed_origin_multi_step": protocol_b_by_zone,
            "limitations": [
                "Protocol B uses n_cal = 15 non-overlapping weekly validation origins per zone and horizon. For 95% nominal coverage, ceil((15 + 1) * 0.95) = 16 > 15, so no finite distribution-free split-conformal 95% interval exists; all Protocol B 95% intervals are marked INSUFFICIENT_CALIBRATION_SAMPLE.",
                "Protocol B 80% Calibration Cov (stored under validation_empirical_coverage for schema compatibility) reflects coverage on the 15 calibration observations used to compute the conformal quantile (13/15 = 0.867 by construction). It is NOT an independent estimate of generalisation performance. Use 80% Test Cov (empirical_coverage) as the independent test evaluation, noting the small-sample caveat (n_test = 15).",
                "Protocol B 80% intervals are finite (rank = ceil(16 * 0.80) = 13 <= 15) but flagged small_sample_warning=true (n_cal < 30); empirical test coverage fluctuates noticeably across horizons.",
                "Conformal quantiles assume approximate residual exchangeability; regime shifts or unmodeled leaks can reduce out-of-sample coverage.",
            ],
        },
        "baseline_100d": {
            "status": "INSUFFICIENT_VALIDATION_SAMPLE",
            "reason": "The original 80/20 baseline split has no dedicated held-out validation partition, and calibrating intervals on the 13–20 test observations would leak test data. Reliable 80%/95% coverage estimates require a larger dataset with a separate validation split.",
        },
    }

    (output_dir / "uncertainty_intervals.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if persist_to_sqlite and db_path.exists():
        with sqlite3.connect(db_path) as conn:
            conn.executemany(
                """
                UPDATE fact_forecast
                SET lower_80_liters = ?, upper_80_liters = ?
                WHERE dataset_name = 'synthetic_2y_5zones'
                  AND model_name = 'ridge_linear_stdlib'
                  AND horizon_days = 1
                  AND date_key = ?
                  AND zone_id = ?
                """,
                sql_interval_updates,
            )
            conn.commit()

    return report


if __name__ == "__main__":
    rep = run_uncertainty_analysis()
    print("=== PROTOCOL A (ROLLING 1-STEP, VAL CALIBRATED n_cal=110/zone) ===")
    for zid, z in rep["synthetic_2y_5zones"]["protocol_a_rolling_one_step"].items():
        i80 = z["interval_80"]
        i95 = z["interval_95"]
        print(
            f"  {zid}: 80% val={i80['validation_empirical_coverage']:.3f} test={i80['empirical_coverage']:.3f} (w={i80['avg_interval_width_liters']:,.0f} L) | "
            f"95% val={i95['validation_empirical_coverage']:.3f} test={i95['empirical_coverage']:.3f} (w={i95['avg_interval_width_liters']:,.0f} L)"
        )
    print("\n=== PROTOCOL B (FIXED-ORIGIN MULTI-STEP, ALL ZONES Z1-Z5, h=1..7) ===")
    print("Note: '80% Calibration Cov' measures the 15 calibration observations used to calculate the conformal quantile and is NOT an independent estimate of generalisation performance. Use '80% Test Cov' as the independent test evaluation (small sample: n_cal=15, n_test=15).")
    print("Zone | H  | n_cal | n_test | 80% Calibration Cov | 80% Test Cov | Avg Width (L) | Small Sample | 95% Status")
    for zid, z in rep["synthetic_2y_5zones"]["protocol_b_fixed_origin_multi_step"].items():
        for hk, hinfo in z["horizons"].items():
            i80 = hinfo["interval_80"]
            i95 = hinfo["interval_95"]
            print(
                f"{zid:4s} | {hk:2s} | {hinfo['n_calibration']:5d} | {hinfo['n_test_eval']:6d} | "
                f"{i80['validation_empirical_coverage']:19.3f} | {i80['empirical_coverage']:12.3f} | "
                f"{i80['avg_interval_width_liters']:13,.1f} | {str(hinfo['small_sample_warning']):12s} | {i95['status']}"
            )
    print("\n[baseline_100d]:", rep["baseline_100d"]["status"])
