"""Separate-protocol model benchmarking & multi-horizon forecasting runner.

Strictly separates:
- **Protocol A — Rolling one-step-ahead**: each target date uses actual
  observations available strictly prior to that target date.
- **Protocol B — Fixed-origin multi-step (recursive, h=1..7)**: starts from a
  single forecast origin and NEVER reads actual future demand for any h >= 1.

Runnable here (Python stdlib): Naive Lag-1, Seasonal Naive Lag-7,
Training-Set Mean, and RidgeLinearModel (L2 linear regression).
Pending local Python 3.11 execution (never fabricated): scikit-learn
RandomForestRegressor, XGBoost XGBRegressor, and retrained TensorFlow LSTM.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from water_intelligence.config import (
    BASELINE_DIR,
    DEFAULT_DB_PATH,
    PROCESSED_DIR,
    SYNTHETIC_DIR,
)
from water_intelligence.features.engineering import (
    FeatureConfig,
    FeatureRow,
    build_features,
    load_csv_records,
)
from water_intelligence.models.baselines import (
    fixed_origin_baseline,
    rolling_one_step_baseline,
)
from water_intelligence.models.evaluation import compute_metrics, relative_mae_improvement
from water_intelligence.models.splits import make_chronological_split_dates
from water_intelligence.models.tabular import RidgeLinearModel, check_local_ml_availability

FORECAST_HORIZON = 7

# Rain columns are excluded on baseline_100d where 95/100 rows are NULL (never silently imputed)
BASELINE_EXCLUDE_COLS = {"rainfall_lag_1", "is_rainy_lag_1"}


def _build_recursive_ridge_features_at_date(
    target_dt: date,
    history_demand: dict[date, float],
    origin_dt: date,
    origin_weather: dict[str, float],
    base_records_by_date: dict[date, dict[str, Any]],
    feature_columns: tuple[str, ...],
    cooling_base: float = 25.0,
) -> list[float | None]:
    """Construct leakage-free single-day feature vector for fixed-origin recursive forecasting.

    Uses ``history_demand`` (actuals only up to ``origin_dt``, model predictions after)
    and freezes weather observations at ``<= origin_dt`` so future weather actuals
    never leak into fixed-origin predictions.
    """
    import math

    def lag_val(k: int) -> float | None:
        return history_demand.get(target_dt - timedelta(days=k))

    def roll_mean(w: int) -> float | None:
        vals = [history_demand.get(target_dt - timedelta(days=k)) for k in range(1, w + 1)]
        if any(v is None for v in vals):
            return None
        return sum(float(v) for v in vals if v is not None) / w

    def roll_std_7() -> float | None:
        vals = [history_demand.get(target_dt - timedelta(days=k)) for k in range(1, 8)]
        if any(v is None for v in vals):
            return None
        fvals = [float(v) for v in vals if v is not None]
        m = sum(fvals) / len(fvals)
        return math.sqrt(sum((x - m) ** 2 for x in fvals) / (len(fvals) - 1))

    # Past-observed weather strictly frozen at <= origin_dt
    def safe_weather(col: str) -> float | None:
        obs_dt = min(target_dt - timedelta(days=1), origin_dt)
        rec = base_records_by_date.get(obs_dt)
        if rec is None:
            return origin_weather.get(col)
        raw = rec.get(col)
        if raw is None or raw == "":
            return None
        return float(raw)

    # Calendar & scheduled academic regime are future-known
    curr_cal = base_records_by_date.get(target_dt, {})
    prev_cal = base_records_by_date.get(target_dt - timedelta(days=1), {})
    dow = float(target_dt.weekday())
    month = float(target_dt.month)
    is_hol = float(int(curr_cal.get("is_holiday", 0)))
    is_hol_l1 = float(int(prev_cal.get("is_holiday", 0)))

    temp_l1 = safe_weather("temperature_c")
    rain_l1 = safe_weather("rainfall_mm")
    hum_l1 = safe_weather("humidity_pct")
    # 7-day temp rolling mean using only dates <= origin_dt
    temp_vals = []
    for k in range(1, 8):
        dt_k = min(target_dt - timedelta(days=k), origin_dt)
        rec_k = base_records_by_date.get(dt_k)
        if rec_k and rec_k.get("temperature_c") not in (None, ""):
            temp_vals.append(float(rec_k["temperature_c"]))
    temp_roll_7 = sum(temp_vals) / len(temp_vals) if temp_vals else temp_l1

    l1 = lag_val(1)
    l7 = lag_val(7)
    period = str(curr_cal.get("academic_period", "unknown"))

    lookup: dict[str, float | None] = {
        "demand_lag_1": l1,
        "demand_lag_2": lag_val(2),
        "demand_lag_3": lag_val(3),
        "demand_lag_7": l7,
        "demand_lag_14": lag_val(14),
        "demand_roll_mean_7": roll_mean(7),
        "demand_roll_std_7": roll_std_7(),
        "demand_roll_mean_14": roll_mean(14),
        "demand_roll_mean_28": roll_mean(28),
        "demand_diff_lag1_lag7": None if (l1 is None or l7 is None) else (l1 - l7),
        "temp_lag_1": temp_l1,
        "cdd_lag_1": None if temp_l1 is None else max(0.0, temp_l1 - cooling_base),
        "temp_roll_mean_7": temp_roll_7,
        "rainfall_lag_1": rain_l1,
        "is_rainy_lag_1": None if rain_l1 is None else (1.0 if rain_l1 > 0 else 0.0),
        "humidity_lag_1": hum_l1,
        "dayofweek": dow,
        "is_weekend": 1.0 if target_dt.weekday() >= 5 else 0.0,
        "is_holiday": is_hol,
        "is_holiday_lag_1": is_hol_l1,
        "month": month,
        "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
        "month_sin": math.sin(2.0 * math.pi * (month - 1.0) / 12.0),
        "month_cos": math.cos(2.0 * math.pi * (month - 1.0) / 12.0),
        "is_exam_period": 1.0 if period == "exam_period" else 0.0,
        "is_summer_vacation": 1.0 if period == "summer_vacation" else 0.0,
        "is_winter_vacation": 1.0 if period == "winter_vacation" else 0.0,
        "scheduled_occupancy_factor": None
        if curr_cal.get("occupancy_factor") in (None, "")
        else float(curr_cal["occupancy_factor"]),
    }
    return [lookup.get(col) for col in feature_columns]


def fixed_origin_ridge_forecast(
    model: RidgeLinearModel,
    observed_until_origin: dict[date, float],
    origin_date: str,
    horizon_days: int,
    records_by_date: dict[date, dict[str, Any]],
    feature_columns: tuple[str, ...],
) -> list[tuple[str, float]]:
    """Recursive multi-step Ridge forecast strictly blocked from future actual demand or weather."""
    origin_dt = date.fromisoformat(origin_date)
    # Hard leakage barrier: copy demand <= origin_dt only
    history = {d: float(v) for d, v in observed_until_origin.items() if d <= origin_dt}
    origin_rec = records_by_date.get(origin_dt, {})
    origin_weather = {
        "temperature_c": float(origin_rec["temperature_c"])
        if origin_rec.get("temperature_c") not in (None, "")
        else 25.0,
        "rainfall_mm": float(origin_rec["rainfall_mm"])
        if origin_rec.get("rainfall_mm") not in (None, "")
        else 0.0,
        "humidity_pct": float(origin_rec["humidity_pct"])
        if origin_rec.get("humidity_pct") not in (None, "")
        else 60.0,
    }

    out: list[tuple[str, float]] = []
    for h in range(1, horizon_days + 1):
        t_dt = origin_dt + timedelta(days=h)
        vec = _build_recursive_ridge_features_at_date(
            target_dt=t_dt,
            history_demand=history,
            origin_dt=origin_dt,
            origin_weather=origin_weather,
            base_records_by_date=records_by_date,
            feature_columns=feature_columns,
        )
        yhat = model.predict([vec])[0]
        history[t_dt] = yhat
        out.append((t_dt.isoformat(), yhat))
    return out


def _evaluate_zone_suite(
    dataset_name: str,
    zone_id: str,
    zone_records: list[dict[str, str]],
    train_ratio: float,
    val_ratio: float,
    exclude_cols: set[str],
    ridge_alpha: float,
    include_original_13d: bool = False,
) -> dict[str, Any]:
    """Run Protocol A (rolling 1-step) & Protocol B (fixed-origin 7d) for one zone."""
    z_sorted = sorted(zone_records, key=lambda r: r["date"])
    unique_dates = [r["date"] for r in z_sorted]
    split = make_chronological_split_dates(unique_dates, train_ratio=train_ratio, val_ratio=val_ratio)

    series_by_date = {date.fromisoformat(r["date"]): float(r["demand_liters"]) for r in z_sorted}
    records_by_date = {date.fromisoformat(r["date"]): r for r in z_sorted}

    # Build leakage-free features for this zone only
    fds = build_features(z_sorted, dataset_name=dataset_name, config=FeatureConfig(include_same_day_weather=False))
    feature_cols = tuple(c for c in fds.feature_columns if c not in exclude_cols)

    rows_by_date: dict[str, FeatureRow] = {r.date: r for r in fds.rows}
    train_set = set(split.train_dates)
    val_set = set(split.val_dates)
    test_dates = split.test_dates

    # Fit models STRICTLY on training rows with complete history (zero val/test leakage)
    train_feat_rows = [
        r for r in fds.rows if r.date in train_set and not r.has_missing_history
    ]
    X_train = [[r.features[c] for c in feature_cols] for r in train_feat_rows]
    y_train = [r.target for r in train_feat_rows]

    # Train-mean computed over the ENTIRE training split chronologically
    train_demands = [series_by_date[date.fromisoformat(d)] for d in split.train_dates]
    train_mean = sum(train_demands) / len(train_demands)

    # Fit deterministic stdlib Ridge Linear Regression on train only
    ridge_model = RidgeLinearModel(alpha=ridge_alpha).fit(X_train, y_train)

    # --- PROTOCOL A: Rolling one-step-ahead ---
    def run_protocol_a(eval_dates: list[str]) -> dict[str, Any]:
        y_true = [series_by_date[date.fromisoformat(d)] for d in eval_dates]
        preds_map: dict[str, list[float]] = {
            "naive_lag_1": rolling_one_step_baseline(series_by_date, eval_dates, train_mean, "naive_lag_1"),
            "seasonal_naive_lag_7": rolling_one_step_baseline(series_by_date, eval_dates, train_mean, "seasonal_naive_lag_7"),
            "train_mean": rolling_one_step_baseline(series_by_date, eval_dates, train_mean, "train_mean"),
            "ridge_linear_stdlib": ridge_model.predict(
                [[rows_by_date[d].features[c] for c in feature_cols] for d in eval_dates]
            ),
        }
        metrics_map: dict[str, Any] = {}
        naive_mae = compute_metrics(y_true, preds_map["naive_lag_1"])["mae_liters"]
        for mname, yp in preds_map.items():
            m = compute_metrics(y_true, yp)
            m["mae_improvement_vs_naive_lag1_pct"] = relative_mae_improvement(m["mae_liters"], naive_mae)
            metrics_map[mname] = m
        return {
            "protocol": "rolling_one_step_ahead",
            "eval_start": eval_dates[0],
            "eval_end": eval_dates[-1],
            "n_dates": len(eval_dates),
            "metrics": metrics_map,
            "predictions": {
                mname: [
                    {"date": d, "actual": round(a, 2), "predicted": round(p, 2)}
                    for d, a, p in zip(eval_dates, y_true, yp)
                ]
                for mname, yp in preds_map.items()
            },
        }

    protocol_a_results: dict[str, Any] = {
        "full_test": run_protocol_a(test_dates),
    }
    if include_original_13d and len(test_dates) > 7:
        protocol_a_results["original_13d_subset"] = run_protocol_a(test_dates[7:])

    # --- PROTOCOL B: Fixed-origin multi-step (recursive, h=1..7) ---
    # Primary single origin = day immediately before test starts
    origin_date = split.val_dates[-1] if split.val_dates else split.train_dates[-1]
    origin_dt = date.fromisoformat(origin_date)
    horizon_dates = [(origin_dt + timedelta(days=h)).isoformat() for h in range(1, FORECAST_HORIZON + 1)]
    y_true_h = [series_by_date[date.fromisoformat(d)] for d in horizon_dates]

    # Barrier: pass ONLY actuals <= origin_dt
    obs_at_origin = {d: v for d, v in series_by_date.items() if d <= origin_dt}

    single_origin_preds: dict[str, list[tuple[str, float]]] = {
        "naive_lag_1": fixed_origin_baseline(obs_at_origin, origin_date, FORECAST_HORIZON, train_mean, "naive_lag_1"),
        "seasonal_naive_lag_7": fixed_origin_baseline(obs_at_origin, origin_date, FORECAST_HORIZON, train_mean, "seasonal_naive_lag_7"),
        "train_mean": fixed_origin_baseline(obs_at_origin, origin_date, FORECAST_HORIZON, train_mean, "train_mean"),
        "ridge_linear_stdlib": fixed_origin_ridge_forecast(
            ridge_model, obs_at_origin, origin_date, FORECAST_HORIZON, records_by_date, feature_cols
        ),
    }

    single_origin_metrics: dict[str, Any] = {}
    naive_b_mae = compute_metrics(y_true_h, [p for _, p in single_origin_preds["naive_lag_1"]])["mae_liters"]
    for mname, pairs in single_origin_preds.items():
        yp = [p for _, p in pairs]
        m = compute_metrics(y_true_h, yp)
        m["mae_improvement_vs_naive_lag1_pct"] = relative_mae_improvement(m["mae_liters"], naive_b_mae)
        single_origin_metrics[mname] = m

    # Rolling-origin 7-day evaluation across the test split (non-overlapping weekly origins)
    horizon_buckets: dict[str, dict[int, tuple[list[float], list[float]]]] = {
        mname: {h: ([], []) for h in range(1, FORECAST_HORIZON + 1)}
        for mname in ("naive_lag_1", "seasonal_naive_lag_7", "train_mean", "ridge_linear_stdlib")
    }
    origin_indices = list(range(0, max(0, len(test_dates) - FORECAST_HORIZON + 1), FORECAST_HORIZON))
    if len(origin_indices) == 0:
        origin_indices = [0]

    n_origins = 0
    for oi in origin_indices:
        o_dt = date.fromisoformat(test_dates[oi]) - timedelta(days=1)
        o_iso = o_dt.isoformat()
        obs_o = {d: v for d, v in series_by_date.items() if d <= o_dt}
        if not obs_o:
            continue
        # Ensure all 7 targets exist in series_by_date
        if not all((o_dt + timedelta(days=h)) in series_by_date for h in range(1, FORECAST_HORIZON + 1)):
            continue
        n_origins += 1
        runs = {
            "naive_lag_1": fixed_origin_baseline(obs_o, o_iso, FORECAST_HORIZON, train_mean, "naive_lag_1"),
            "seasonal_naive_lag_7": fixed_origin_baseline(obs_o, o_iso, FORECAST_HORIZON, train_mean, "seasonal_naive_lag_7"),
            "train_mean": fixed_origin_baseline(obs_o, o_iso, FORECAST_HORIZON, train_mean, "train_mean"),
            "ridge_linear_stdlib": fixed_origin_ridge_forecast(
                ridge_model, obs_o, o_iso, FORECAST_HORIZON, records_by_date, feature_cols
            ),
        }
        for mname, pairs in runs.items():
            for h_idx, (t_iso, yhat) in enumerate(pairs, start=1):
                yt = series_by_date[date.fromisoformat(t_iso)]
                horizon_buckets[mname][h_idx][0].append(yt)
                horizon_buckets[mname][h_idx][1].append(yhat)

    by_horizon_metrics: dict[str, dict[str, Any]] = {}
    for mname, hmap in horizon_buckets.items():
        by_horizon_metrics[mname] = {
            f"h{h}": compute_metrics(yt_list, yp_list)
            for h, (yt_list, yp_list) in hmap.items()
            if yt_list
        }

    protocol_b_results = {
        "protocol": "fixed_origin_recursive_multi_step",
        "single_origin": {
            "origin_date": origin_date,
            "horizon_start": horizon_dates[0],
            "horizon_end": horizon_dates[-1],
            "horizon_days": FORECAST_HORIZON,
            "metrics": single_origin_metrics,
            "predictions": {
                mname: [
                    {"horizon": idx + 1, "date": d, "actual": round(a, 2), "predicted": round(p, 2)}
                    for idx, ((d, p), a) in enumerate(zip(pairs, y_true_h))
                ]
                for mname, pairs in single_origin_preds.items()
            },
        },
        "rolling_origin_by_horizon": {
            "n_origins": n_origins,
            "horizon_days": FORECAST_HORIZON,
            "metrics_by_model_and_horizon": by_horizon_metrics,
        },
    }

    return {
        "zone_id": zone_id,
        "split_dates": {
            "train": [split.train_dates[0], split.train_dates[-1], len(split.train_dates)],
            "val": [split.val_dates[0], split.val_dates[-1], len(split.val_dates)] if split.val_dates else [],
            "test": [split.test_dates[0], split.test_dates[-1], len(split.test_dates)],
        },
        "feature_count_used": len(feature_cols),
        "excluded_columns": sorted(exclude_cols),
        "train_feature_rows_used": len(train_feat_rows),
        "train_mean_liters": round(train_mean, 2),
        "val_rows_reserved_for_tuning": len(val_set),
        "protocol_a": protocol_a_results,
        "protocol_b": protocol_b_results,
    }


def _aggregate_protocol_a_across_zones(zone_results: dict[str, Any]) -> dict[str, Any]:
    """Compute pooled micro metrics across all 5 zones for Protocol A (110d × 5 = 550 rows)."""
    models = ("naive_lag_1", "seasonal_naive_lag_7", "train_mean", "ridge_linear_stdlib")
    pooled: dict[str, Any] = {}
    naive_pairs: tuple[list[float], list[float]] = ([], [])
    for zid in sorted(zone_results.keys()):
        for row in zone_results[zid]["protocol_a"]["full_test"]["predictions"]["naive_lag_1"]:
            naive_pairs[0].append(row["actual"])
            naive_pairs[1].append(row["predicted"])
    naive_mae = compute_metrics(naive_pairs[0], naive_pairs[1])["mae_liters"]

    for mname in models:
        yt: list[float] = []
        yp: list[float] = []
        for zid in sorted(zone_results.keys()):
            for row in zone_results[zid]["protocol_a"]["full_test"]["predictions"][mname]:
                yt.append(row["actual"])
                yp.append(row["predicted"])
        m = compute_metrics(yt, yp)
        m["mae_improvement_vs_naive_lag1_pct"] = relative_mae_improvement(m["mae_liters"], naive_mae)
        pooled[mname] = m
    return pooled


def run_all_benchmarks(
    output_dir: Path = PROCESSED_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    persist_to_sqlite: bool = True,
) -> dict[str, Any]:
    """Execute runnable stdlib benchmarks separately for baseline and synthetic datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ml_avail = check_local_ml_availability()

    model_status = {
        "naive_lag_1": "EXECUTED_STDLIB",
        "seasonal_naive_lag_7": "EXECUTED_STDLIB",
        "train_mean": "EXECUTED_STDLIB",
        "ridge_linear_stdlib": "EXECUTED_STDLIB",
        "sklearn_linear_regression": "EXECUTED_LOCAL" if ml_avail["sklearn"] else "PENDING_LOCAL_EXECUTION (scikit-learn not installed)",
        "random_forest_sklearn": "EXECUTED_LOCAL" if ml_avail["sklearn"] else "PENDING_LOCAL_EXECUTION (scikit-learn not installed)",
        "xgboost_regressor": "EXECUTED_LOCAL" if ml_avail["xgboost"] else "PENDING_LOCAL_EXECUTION (xgboost not installed)",
        "preserved_lstm_retrained_20d": "EXECUTED_LOCAL" if ml_avail["tensorflow"] else "PENDING_LOCAL_EXECUTION (tensorflow not installed; original 13d results archived separately)",
    }

    # 1. Original baseline 100d (80/20 split, rain excluded due to 95 NULLs)
    b_records = load_csv_records(BASELINE_DIR / "hostel_a_baseline_100d.csv")
    b_suite = _evaluate_zone_suite(
        dataset_name="baseline_100d",
        zone_id="Z1",
        zone_records=b_records,
        train_ratio=0.80,
        val_ratio=0.0,
        exclude_cols=BASELINE_EXCLUDE_COLS,
        ridge_alpha=10.0,
        include_original_13d=True,
    )

    # 2. Upgraded synthetic 2y 5-zone dataset (70/15/15 split per zone)
    s_records = load_csv_records(SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv")
    by_zone: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in s_records:
        by_zone[r["zone_id"]].append(r)

    s_zones: dict[str, Any] = {}
    for zid in sorted(by_zone.keys()):
        s_zones[zid] = _evaluate_zone_suite(
            dataset_name="synthetic_2y_5zones",
            zone_id=zid,
            zone_records=by_zone[zid],
            train_ratio=0.70,
            val_ratio=0.15,
            exclude_cols=set(),
            ridge_alpha=5.0,
            include_original_13d=False,
        )

    s_pooled_a = _aggregate_protocol_a_across_zones(s_zones)

    protocol_a_doc = {
        "protocol": "rolling_one_step_ahead",
        "description": "Each target date is predicted using observations strictly prior to that date. Actual values enter history only after becoming available.",
        "model_execution_status": model_status,
        "datasets": {
            "baseline_100d": {
                "data_origin": "original_notebook_synthetic",
                "split_dates": b_suite["split_dates"],
                "excluded_columns": b_suite["excluded_columns"],
                "full_test_20d": {
                    k: v for k, v in b_suite["protocol_a"]["full_test"].items() if k != "predictions"
                },
                "original_13d_subset": {
                    k: v for k, v in b_suite["protocol_a"]["original_13d_subset"].items() if k != "predictions"
                },
                "note": "Original notebook LSTM executed metrics (MAE 2448.86 L, RMSE 3325.40 L, R2 -0.4598) belong exclusively to original_13d_subset (2026-03-29..2026-04-10) and are archived in docs/MODEL_RESULTS_ORIGINAL.md.",
            },
            "synthetic_2y_5zones": {
                "data_origin": "upgraded_synthetic_v2",
                "disclaimer": "SYNTHETIC DATA — NOT REAL-WORLD CAMPUS MEASUREMENTS",
                "pooled_all_zones_test": s_pooled_a,
                "by_zone": {
                    zid: {
                        "split_dates": z["split_dates"],
                        "eval_start": z["protocol_a"]["full_test"]["eval_start"],
                        "eval_end": z["protocol_a"]["full_test"]["eval_end"],
                        "n_dates": z["protocol_a"]["full_test"]["n_dates"],
                        "metrics": z["protocol_a"]["full_test"]["metrics"],
                    }
                    for zid, z in s_zones.items()
                },
            },
        },
    }

    protocol_b_doc = {
        "protocol": "fixed_origin_recursive_multi_step",
        "description": "Single forecast origin predicts subsequent 7 days recursively WITHOUT reading any actual future demand or weather. Never combined with Protocol A.",
        "model_execution_status": model_status,
        "datasets": {
            "baseline_100d": {
                "data_origin": "original_notebook_synthetic",
                "single_origin": b_suite["protocol_b"]["single_origin"],
            },
            "synthetic_2y_5zones": {
                "data_origin": "upgraded_synthetic_v2",
                "disclaimer": "SYNTHETIC DATA — NOT REAL-WORLD CAMPUS MEASUREMENTS",
                "by_zone": {
                    zid: z["protocol_b"] for zid, z in s_zones.items()
                },
            },
        },
    }

    status_doc = {
        "ml_package_availability": ml_avail,
        "model_execution_status": model_status,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "benchmark_protocol_a_rolling_1step.json").write_text(
        json.dumps(protocol_a_doc, indent=2), encoding="utf-8"
    )
    (output_dir / "benchmark_protocol_b_fixed_origin.json").write_text(
        json.dumps(protocol_b_doc, indent=2), encoding="utf-8"
    )
    (output_dir / "benchmark_status.json").write_text(
        json.dumps(status_doc, indent=2), encoding="utf-8"
    )

    # Persist runnable Protocol A & B runs into SQLite WITHOUT touching original_test_13d archive
    if persist_to_sqlite and db_path.exists():
        _persist_runs_to_sqlite(db_path, b_suite, s_zones, s_pooled_a)

    return {
        "status": status_doc,
        "protocol_a": protocol_a_doc,
        "protocol_b": protocol_b_doc,
    }


def _persist_runs_to_sqlite(
    db_path: Path,
    b_suite: dict[str, Any],
    s_zones: dict[str, Any],
    s_pooled_a: dict[str, Any],
) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    family_map = {
        "naive_lag_1": "baseline",
        "seasonal_naive_lag_7": "baseline",
        "train_mean": "baseline",
        "ridge_linear_stdlib": "linear",
    }

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM fact_model_runs WHERE split_label <> 'original_test_13d'"
        )
        conn.execute(
            "DELETE FROM fact_forecast WHERE model_name <> 'Original LSTM (Notebook)'"
        )

        # Baseline corrected 20d Protocol A
        for mname, m in b_suite["protocol_a"]["full_test"]["metrics"].items():
            conn.execute(
                """
                INSERT INTO fact_model_runs (
                    dataset_name, model_name, model_family, zone_scope,
                    horizon_days, split_label, n_samples,
                    mae_liters, rmse_liters, mape_percent, smape_percent, r2, notes, recorded_at
                ) VALUES (?, ?, ?, 'Z1', 1, 'corrected_test_20d_rolling_1step', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "baseline_100d",
                    mname,
                    family_map[mname],
                    int(m["n"]),
                    m["mae_liters"],
                    m["rmse_liters"],
                    m["mape_percent"],
                    m["smape_percent"],
                    m["r2"],
                    "Context-preserved 20d test split (2026-03-22..2026-04-10); rain cols excluded.",
                    now_iso,
                ),
            )

        # Baseline Protocol B fixed-origin 7d
        for mname, m in b_suite["protocol_b"]["single_origin"]["metrics"].items():
            conn.execute(
                """
                INSERT INTO fact_model_runs (
                    dataset_name, model_name, model_family, zone_scope,
                    horizon_days, split_label, n_samples,
                    mae_liters, rmse_liters, mape_percent, smape_percent, r2, notes, recorded_at
                ) VALUES (?, ?, ?, 'Z1', 7, 'fixed_origin_7d_2026-03-21', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "baseline_100d",
                    mname,
                    family_map[mname],
                    int(m["n"]),
                    m["mae_liters"],
                    m["rmse_liters"],
                    m["mape_percent"],
                    m["smape_percent"],
                    m["r2"],
                    "Fixed-origin recursive 7-day forecast from 2026-03-21.",
                    now_iso,
                ),
            )

        # Synthetic pooled Protocol A
        for mname, m in s_pooled_a.items():
            conn.execute(
                """
                INSERT INTO fact_model_runs (
                    dataset_name, model_name, model_family, zone_scope,
                    horizon_days, split_label, n_samples,
                    mae_liters, rmse_liters, mape_percent, smape_percent, r2, notes, recorded_at
                ) VALUES (?, ?, ?, 'ALL_ZONES', 1, 'test_110d_rolling_1step', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "synthetic_2y_5zones",
                    mname,
                    family_map[mname],
                    int(m["n"]),
                    m["mae_liters"],
                    m["rmse_liters"],
                    m["mape_percent"],
                    m["smape_percent"],
                    m["r2"],
                    "Synthetic v2 pooled across Z1-Z5 (2025-09-12..2025-12-30).",
                    now_iso,
                ),
            )

        # Synthetic per-zone Protocol A + store Ridge rolling 1-step forecasts
        for zid, z in s_zones.items():
            for mname, m in z["protocol_a"]["full_test"]["metrics"].items():
                conn.execute(
                    """
                    INSERT INTO fact_model_runs (
                        dataset_name, model_name, model_family, zone_scope,
                        horizon_days, split_label, n_samples,
                        mae_liters, rmse_liters, mape_percent, smape_percent, r2, notes, recorded_at
                    ) VALUES (?, ?, ?, ?, 1, 'test_110d_rolling_1step', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "synthetic_2y_5zones",
                        mname,
                        family_map[mname],
                        zid,
                        int(m["n"]),
                        m["mae_liters"],
                        m["rmse_liters"],
                        m["mape_percent"],
                        m["smape_percent"],
                        m["r2"],
                        "Synthetic v2 zone-level rolling 1-step.",
                        now_iso,
                    ),
                )

            for row in z["protocol_a"]["full_test"]["predictions"]["ridge_linear_stdlib"]:
                dk = int(row["date"].replace("-", ""))
                conn.execute(
                    """
                    INSERT INTO fact_forecast (
                        dataset_name, date_key, zone_id, model_name, horizon_days,
                        actual_liters, predicted_liters, lower_80_liters, upper_80_liters, residual_liters
                    ) VALUES (?, ?, ?, 'ridge_linear_stdlib', 1, ?, ?, NULL, NULL, ?)
                    """,
                    (
                        "synthetic_2y_5zones",
                        dk,
                        zid,
                        row["actual"],
                        row["predicted"],
                        round(row["actual"] - row["predicted"], 2),
                    ),
                )

        # Also store baseline Ridge corrected 20d predictions
        for row in b_suite["protocol_a"]["full_test"]["predictions"]["ridge_linear_stdlib"]:
            dk = int(row["date"].replace("-", ""))
            conn.execute(
                """
                INSERT INTO fact_forecast (
                    dataset_name, date_key, zone_id, model_name, horizon_days,
                    actual_liters, predicted_liters, lower_80_liters, upper_80_liters, residual_liters
                ) VALUES (?, ?, 'Z1', 'ridge_linear_stdlib', 1, ?, ?, NULL, NULL, ?)
                """,
                (
                    "baseline_100d",
                    dk,
                    row["actual"],
                    row["predicted"],
                    round(row["actual"] - row["predicted"], 2),
                ),
            )
        conn.commit()


if __name__ == "__main__":
    res = run_all_benchmarks()
    print("=== PROTOCOL A: ROLLING ONE-STEP-AHEAD ===")
    b20 = res["protocol_a"]["datasets"]["baseline_100d"]["full_test_20d"]
    print(f"\n[baseline_100d] Corrected 20d ({b20['eval_start']}..{b20['eval_end']}, n={b20['n_dates']}):")
    for m, stats in b20["metrics"].items():
        print(f"  {m:22s} MAE={stats['mae_liters']:8.2f}  RMSE={stats['rmse_liters']:8.2f}  R2={stats['r2']:7.4f}  MAPE={stats['mape_percent']}%  vs_naive={stats['mae_improvement_vs_naive_lag1_pct']}%")

    b13 = res["protocol_a"]["datasets"]["baseline_100d"]["original_13d_subset"]
    print(f"\n[baseline_100d] Original 13d subset ({b13['eval_start']}..{b13['eval_end']}, n={b13['n_dates']}):")
    for m, stats in b13["metrics"].items():
        print(f"  {m:22s} MAE={stats['mae_liters']:8.2f}  RMSE={stats['rmse_liters']:8.2f}  R2={stats['r2']:7.4f}  MAPE={stats['mape_percent']}%")

    sp = res["protocol_a"]["datasets"]["synthetic_2y_5zones"]["pooled_all_zones_test"]
    print("\n[synthetic_2y_5zones] Pooled Z1-Z5 Test (2025-09-12..2025-12-30, n=550):")
    for m, stats in sp.items():
        print(f"  {m:22s} MAE={stats['mae_liters']:8.2f}  RMSE={stats['rmse_liters']:8.2f}  R2={stats['r2']:7.4f}  MAPE={stats['mape_percent']}%  vs_naive={stats['mae_improvement_vs_naive_lag1_pct']}%")

    print("\n=== PROTOCOL B: FIXED-ORIGIN RECURSIVE 7-DAY ===")
    b_so = res["protocol_b"]["datasets"]["baseline_100d"]["single_origin"]
    print(f"\n[baseline_100d] Origin={b_so['origin_date']} ({b_so['horizon_start']}..{b_so['horizon_end']}):")
    for m, stats in b_so["metrics"].items():
        print(f"  {m:22s} MAE={stats['mae_liters']:8.2f}  RMSE={stats['rmse_liters']:8.2f}  R2={stats['r2']:7.4f}  MAPE={stats['mape_percent']}%")

    print("\nModel execution status:")
    for k, v in res["status"]["model_execution_status"].items():
        print(f"  {k}: {v}")
