"""Leakage-free, calendar-aware feature engineering (stdlib core + optional Pandas adapter).

Design guarantees:
1. Observations are grouped by ``zone_id`` and sorted strictly by calendar date.
2. Every lag and rolling statistic uses **exact calendar-date lookups**
   (``target_date - timedelta(days=k)``), never blind row-index shifting. If an
   intervening day is missing, affected lags/windows evaluate to ``None`` and
   ``date_gap_detected`` / ``has_missing_history`` flags are set explicitly.
3. Rolling statistics use past windows ``[t - w, ..., t - 1]`` only — target
   ``y[t]`` is strictly excluded.
4. Ground-truth anomaly fields (``is_injected_anomaly``, ``anomaly_type``,
   ``anomaly_label``, ``is_anomaly``) and target/prediction columns are hard-blocked
   from predictive feature lists.
5. Historical lagged weather (available at prediction time) is strictly separated
   from optional ``same_day_*`` weather variables (oracle / NWP-forecast proxy),
   which are OFF by default (``include_same_day_weather=False``).
6. Future-known calendar features (weekday, month, cyclical sin/cos, official
   public holidays, scheduled academic period) are included because institutional
   calendars are known ahead of prediction time.
7. Predictor features (``features``) and target (``target``) are stored separately.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from water_intelligence.config import BASELINE_DIR, PROCESSED_DIR, SYNTHETIC_DIR

TARGET_COLUMN = "demand_liters"

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 3, 7, 14)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (7, 14, 28)

FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "demand_liters",
        "target",
        "is_injected_anomaly",
        "anomaly_type",
        "anomaly_label",
        "is_anomaly",
        "data_origin",
        "residual_liters",
        "predicted_liters",
        "actual_liters",
        "holiday_name",
    }
)


@dataclass(frozen=True)
class FeatureConfig:
    lags: tuple[int, ...] = DEFAULT_LAGS
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS
    include_same_day_weather: bool = False  # OFF by default (realistic day-ahead mode)
    include_academic_calendar: bool = True  # Only populated when dataset contains academic_period
    cooling_degree_base_c: float = 25.0


@dataclass(frozen=True)
class FeatureRow:
    date: str
    zone_id: str
    date_gap_detected: bool
    has_missing_history: bool
    features: dict[str, float | None]
    target: float


@dataclass(frozen=True)
class FeatureDataset:
    dataset_name: str
    feature_columns: tuple[str, ...]
    target_column: str
    config: FeatureConfig
    rows: list[FeatureRow]
    gap_summary: dict[str, list[dict[str, str]]]
    feature_availability: dict[str, str]


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    return float(raw)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def _std_sample(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def detect_date_gaps(records: list[dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    """Detect missing calendar dates independently per zone."""
    dates_by_zone: dict[str, list[date]] = defaultdict(list)
    for rec in records:
        dates_by_zone[str(rec["zone_id"])].append(date.fromisoformat(str(rec["date"])))

    gaps: dict[str, list[dict[str, str]]] = {}
    for zid in sorted(dates_by_zone.keys()):
        d_sorted = sorted(set(dates_by_zone[zid]))
        zone_gaps: list[dict[str, str]] = []
        for prev_d, curr_d in zip(d_sorted, d_sorted[1:]):
            delta = (curr_d - prev_d).days
            if delta > 1:
                zone_gaps.append(
                    {
                        "previous_date": prev_d.isoformat(),
                        "next_date": curr_d.isoformat(),
                        "missing_days": str(delta - 1),
                    }
                )
        gaps[zid] = zone_gaps
    return gaps


def _build_feature_availability(
    has_humidity: bool,
    has_academic: bool,
    cfg: FeatureConfig,
) -> dict[str, str]:
    avail: dict[str, str] = {}
    for lag in cfg.lags:
        avail[f"demand_lag_{lag}"] = f"past_observed_demand (t-{lag})"
    for w in cfg.rolling_windows:
        avail[f"demand_roll_mean_{w}"] = f"past_observed_demand (t-{w}..t-1)"
        if w == 7:
            avail[f"demand_roll_std_{w}"] = f"past_observed_demand (t-{w}..t-1)"
    if 1 in cfg.lags and 7 in cfg.lags:
        avail["demand_diff_lag1_lag7"] = "past_observed_demand (t-1 minus t-7)"

    # Past-observed lagged weather (genuinely available at prediction time)
    avail["temp_lag_1"] = "past_observed_weather (t-1)"
    avail["cdd_lag_1"] = "past_observed_weather (max(0, temp[t-1]-base))"
    avail["temp_roll_mean_7"] = "past_observed_weather (t-7..t-1)"
    avail["rainfall_lag_1"] = "past_observed_weather (t-1, nullable)"
    avail["is_rainy_lag_1"] = "past_observed_weather (t-1 > 0mm, nullable)"
    if has_humidity:
        avail["humidity_lag_1"] = "past_observed_weather (t-1)"

    # Future-known institutional/calendar features
    avail.update(
        {
            "dayofweek": "future_known_calendar",
            "is_weekend": "future_known_calendar",
            "is_holiday": "future_known_calendar",
            "is_holiday_lag_1": "past_calendar (t-1)",
            "month": "future_known_calendar",
            "dow_sin": "future_known_calendar (cyclical)",
            "dow_cos": "future_known_calendar (cyclical)",
            "month_sin": "future_known_calendar (cyclical)",
            "month_cos": "future_known_calendar (cyclical)",
        }
    )

    if has_academic and cfg.include_academic_calendar:
        avail.update(
            {
                "is_exam_period": "future_known_academic_schedule",
                "is_summer_vacation": "future_known_academic_schedule",
                "is_winter_vacation": "future_known_academic_schedule",
                "scheduled_occupancy_factor": "future_known_academic_schedule_proxy",
            }
        )

    if cfg.include_same_day_weather:
        avail.update(
            {
                "same_day_temp_c": "oracle_or_nwp_forecast_weather (t)",
                "same_day_cdd": "oracle_or_nwp_forecast_weather (t)",
                "same_day_rainfall_mm": "oracle_or_nwp_forecast_weather (t)",
                "same_day_is_rainy": "oracle_or_nwp_forecast_weather (t)",
            }
        )
        if has_humidity:
            avail["same_day_humidity_pct"] = "oracle_or_nwp_forecast_weather (t)"

    return avail


def _assert_no_forbidden_features(feature_columns: tuple[str, ...]) -> None:
    forbidden_hits = sorted(col for col in feature_columns if col in FORBIDDEN_FEATURE_COLS or "anomaly" in col.lower())
    if forbidden_hits:
        raise ValueError(f"Forbidden target/anomaly columns detected in features: {forbidden_hits}")


def build_features(
    records: list[dict[str, Any]],
    dataset_name: str,
    config: FeatureConfig | None = None,
) -> FeatureDataset:
    """Build deterministic, leakage-free per-zone features from chronological records.

    Raises ValueError on duplicate ``(zone_id, date)`` keys or forbidden feature names.
    """
    cfg = config or FeatureConfig()

    # Validate non-duplicate keys and partition by zone (deep isolation)
    by_zone: dict[str, dict[date, dict[str, Any]]] = defaultdict(dict)
    has_humidity = False
    has_academic = False

    for rec in records:
        zid = str(rec["zone_id"])
        d = date.fromisoformat(str(rec["date"]))
        if d in by_zone[zid]:
            raise ValueError(f"Duplicate observation for zone_id={zid}, date={d.isoformat()}")
        by_zone[zid][d] = dict(rec)
        if _parse_optional_float(rec.get("humidity_pct")) is not None:
            has_humidity = True
        if rec.get("academic_period") not in (None, "", "unknown"):
            has_academic = True

    availability = _build_feature_availability(has_humidity, has_academic, cfg)
    feature_columns = tuple(availability.keys())
    _assert_no_forbidden_features(feature_columns)

    gap_summary = detect_date_gaps(records)
    output_rows: list[FeatureRow] = []

    for zid in sorted(by_zone.keys()):
        zone_map = by_zone[zid]
        sorted_dates = sorted(zone_map.keys())
        max_lookback = max((*cfg.lags, *cfg.rolling_windows, 7))

        for idx, curr_date in enumerate(sorted_dates):
            curr = zone_map[curr_date]
            target_val = float(curr[TARGET_COLUMN])
            feats: dict[str, float | None] = {}

            # Detect whether any gap exists immediately prior to curr_date within lookback
            prev_date = sorted_dates[idx - 1] if idx > 0 else None
            gap_here = prev_date is not None and (curr_date - prev_date).days > 1

            # Check calendar completeness for lagged/rolling demand features
            missing_history = False

            # 1. Exact calendar-day demand lags (t - k)
            for lag in cfg.lags:
                lag_rec = zone_map.get(curr_date - timedelta(days=lag))
                if lag_rec is None:
                    feats[f"demand_lag_{lag}"] = None
                    missing_history = True
                else:
                    feats[f"demand_lag_{lag}"] = float(lag_rec[TARGET_COLUMN])

            # 2. Exact past-calendar rolling windows [t - w, ..., t - 1] (excludes t!)
            for w in cfg.rolling_windows:
                window_vals: list[float] = []
                complete = True
                for k in range(1, w + 1):
                    hist = zone_map.get(curr_date - timedelta(days=k))
                    if hist is None:
                        complete = False
                        break
                    window_vals.append(float(hist[TARGET_COLUMN]))
                if complete and len(window_vals) == w:
                    feats[f"demand_roll_mean_{w}"] = round(_mean(window_vals), 4)
                    if w == 7:
                        feats[f"demand_roll_std_{w}"] = round(_std_sample(window_vals), 4)
                else:
                    feats[f"demand_roll_mean_{w}"] = None
                    if w == 7:
                        feats[f"demand_roll_std_{w}"] = None
                    missing_history = True

            if 1 in cfg.lags and 7 in cfg.lags:
                l1 = feats["demand_lag_1"]
                l7 = feats["demand_lag_7"]
                feats["demand_diff_lag1_lag7"] = None if (l1 is None or l7 is None) else (l1 - l7)

            # 3. Past-observed lagged weather (strictly < t)
            rec_t1 = zone_map.get(curr_date - timedelta(days=1))
            if rec_t1 is None:
                feats["temp_lag_1"] = None
                feats["cdd_lag_1"] = None
                feats["rainfall_lag_1"] = None
                feats["is_rainy_lag_1"] = None
                if has_humidity:
                    feats["humidity_lag_1"] = None
                missing_history = True
            else:
                t1_temp = _parse_optional_float(rec_t1.get("temperature_c"))
                feats["temp_lag_1"] = t1_temp
                feats["cdd_lag_1"] = None if t1_temp is None else max(0.0, t1_temp - cfg.cooling_degree_base_c)
                t1_rain = _parse_optional_float(rec_t1.get("rainfall_mm"))
                feats["rainfall_lag_1"] = t1_rain
                feats["is_rainy_lag_1"] = None if t1_rain is None else (1.0 if t1_rain > 0 else 0.0)
                if has_humidity:
                    feats["humidity_lag_1"] = _parse_optional_float(rec_t1.get("humidity_pct"))

            # 7-day lagged mean temperature [t-7..t-1]
            temp_window: list[float] = []
            temp_complete = True
            for k in range(1, 8):
                h_rec = zone_map.get(curr_date - timedelta(days=k))
                h_temp = None if h_rec is None else _parse_optional_float(h_rec.get("temperature_c"))
                if h_temp is None:
                    temp_complete = False
                    break
                temp_window.append(h_temp)
            feats["temp_roll_mean_7"] = round(_mean(temp_window), 4) if temp_complete else None

            # 4. Future-known institutional/calendar features
            dow = float(curr_date.weekday())
            month = float(curr_date.month)
            is_hol = float(int(curr.get("is_holiday", 0)))
            prev_hol_rec = zone_map.get(curr_date - timedelta(days=1))
            feats["dayofweek"] = dow
            feats["is_weekend"] = 1.0 if curr_date.weekday() >= 5 else 0.0
            feats["is_holiday"] = is_hol
            feats["is_holiday_lag_1"] = None if prev_hol_rec is None else float(int(prev_hol_rec.get("is_holiday", 0)))
            feats["month"] = month
            feats["dow_sin"] = round(math.sin(2.0 * math.pi * dow / 7.0), 6)
            feats["dow_cos"] = round(math.cos(2.0 * math.pi * dow / 7.0), 6)
            feats["month_sin"] = round(math.sin(2.0 * math.pi * (month - 1.0) / 12.0), 6)
            feats["month_cos"] = round(math.cos(2.0 * math.pi * (month - 1.0) / 12.0), 6)

            if has_academic and cfg.include_academic_calendar:
                period = str(curr.get("academic_period", "unknown"))
                feats["is_exam_period"] = 1.0 if period == "exam_period" else 0.0
                feats["is_summer_vacation"] = 1.0 if period == "summer_vacation" else 0.0
                feats["is_winter_vacation"] = 1.0 if period == "winter_vacation" else 0.0
                feats["scheduled_occupancy_factor"] = _parse_optional_float(curr.get("occupancy_factor"))

            # 5. Optional same-day weather (oracle / NWP-forecast proxy ONLY when explicitly enabled)
            if cfg.include_same_day_weather:
                sd_temp = _parse_optional_float(curr.get("temperature_c"))
                sd_rain = _parse_optional_float(curr.get("rainfall_mm"))
                feats["same_day_temp_c"] = sd_temp
                feats["same_day_cdd"] = None if sd_temp is None else max(0.0, sd_temp - cfg.cooling_degree_base_c)
                feats["same_day_rainfall_mm"] = sd_rain
                feats["same_day_is_rainy"] = None if sd_rain is None else (1.0 if sd_rain > 0 else 0.0)
                if has_humidity:
                    feats["same_day_humidity_pct"] = _parse_optional_float(curr.get("humidity_pct"))

            # Also flag insufficient warm-up history explicitly even if no gap occurred
            if idx < max_lookback:
                missing_history = True

            # Guarantee exact column ordering & absence of any forbidden field
            ordered_feats = {col: feats[col] for col in feature_columns}
            output_rows.append(
                FeatureRow(
                    date=curr_date.isoformat(),
                    zone_id=zid,
                    date_gap_detected=gap_here,
                    has_missing_history=missing_history,
                    features=ordered_feats,
                    target=target_val,
                )
            )

    return FeatureDataset(
        dataset_name=dataset_name,
        feature_columns=feature_columns,
        target_column=TARGET_COLUMN,
        config=cfg,
        rows=output_rows,
        gap_summary=gap_summary,
        feature_availability=availability,
    )


def save_feature_dataset(dataset: FeatureDataset, output_dir: Path = PROCESSED_DIR) -> tuple[Path, Path]:
    """Write feature table CSV and metadata JSON separately from predictor logic."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"features_{dataset.dataset_name}.csv"
    meta_path = output_dir / f"features_{dataset.dataset_name}_meta.json"

    fieldnames = [
        "date",
        "zone_id",
        "date_gap_detected",
        "has_missing_history",
        *dataset.feature_columns,
        dataset.target_column,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in dataset.rows:
            out: dict[str, Any] = {
                "date": row.date,
                "zone_id": row.zone_id,
                "date_gap_detected": int(row.date_gap_detected),
                "has_missing_history": int(row.has_missing_history),
                dataset.target_column: row.target,
            }
            for col in dataset.feature_columns:
                val = row.features[col]
                out[col] = "" if val is None else val
            writer.writerow(out)

    complete_rows = sum(
        1 for r in dataset.rows if not r.has_missing_history and all(r.features[c] is not None for c in dataset.feature_columns)
    )
    meta = {
        "dataset_name": dataset.dataset_name,
        "total_rows": len(dataset.rows),
        "rows_with_missing_history": sum(1 for r in dataset.rows if r.has_missing_history),
        "fully_populated_feature_rows": complete_rows,
        "date_gap_rows": sum(1 for r in dataset.rows if r.date_gap_detected),
        "feature_count": len(dataset.feature_columns),
        "feature_columns": list(dataset.feature_columns),
        "target_column": dataset.target_column,
        "include_same_day_weather": dataset.config.include_same_day_weather,
        "lags": list(dataset.config.lags),
        "rolling_windows": list(dataset.config.rolling_windows),
        "feature_availability": dataset.feature_availability,
        "gap_summary": dataset.gap_summary,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return csv_path, meta_path


def load_csv_records(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def to_pandas_frames(dataset: FeatureDataset):
    """Return ``(X, y, meta_df)`` Pandas objects (local Python 3.11 environment)."""
    try:
        import pandas as pd  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "pandas is required for to_pandas_frames(). Install requirements.txt locally."
        ) from exc

    feat_dicts = [r.features for r in dataset.rows]
    meta_dicts = [
        {
            "date": r.date,
            "zone_id": r.zone_id,
            "date_gap_detected": r.date_gap_detected,
            "has_missing_history": r.has_missing_history,
        }
        for r in dataset.rows
    ]
    X = pd.DataFrame(feat_dicts, columns=list(dataset.feature_columns))
    y = pd.Series([r.target for r in dataset.rows], name=dataset.target_column)
    meta_df = pd.DataFrame(meta_dicts)
    return X, y, meta_df


if __name__ == "__main__":
    base_records = load_csv_records(BASELINE_DIR / "hostel_a_baseline_100d.csv")
    base_ds = build_features(base_records, dataset_name="baseline_100d")
    b_csv, b_meta = save_feature_dataset(base_ds)
    print(f"[baseline_100d] rows={len(base_ds.rows)} features={len(base_ds.feature_columns)} saved={b_csv.name}")

    syn_records = load_csv_records(SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv")
    syn_ds = build_features(syn_records, dataset_name="synthetic_2y_5zones")
    s_csv, s_meta = save_feature_dataset(syn_ds)
    print(f"[synthetic_2y_5zones] rows={len(syn_ds.rows)} features={len(syn_ds.feature_columns)} saved={s_csv.name}")
    print(f"  baseline meta: missing_history={sum(1 for r in base_ds.rows if r.has_missing_history)}/{len(base_ds.rows)}")
    print(f"  synthetic meta: missing_history={sum(1 for r in syn_ds.rows if r.has_missing_history)}/{len(syn_ds.rows)}")
