"""SQLite database loader and parameterized query layer (Python stdlib sqlite3)."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from water_intelligence.config import (
    BASELINE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_ZONES,
    SQL_DIR,
    SYNTHETIC_DIR,
)

MONTH_NAMES = [
    "",
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _to_date_key(iso_date: str) -> int:
    return int(iso_date.replace("-", ""))


def _upsert_date(conn: sqlite3.Connection, iso_date: str, is_holiday: int, holiday_name: str, academic_period: str) -> int:
    d = date.fromisoformat(iso_date)
    dk = _to_date_key(iso_date)
    conn.execute(
        """
        INSERT INTO dim_date (
            date_key, full_date, year, quarter, month, month_name,
            day, dayofweek, day_name, is_weekend, is_holiday, holiday_name, academic_period
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(date_key) DO UPDATE SET
            holiday_name = CASE WHEN excluded.holiday_name <> '' THEN excluded.holiday_name ELSE dim_date.holiday_name END,
            academic_period = CASE WHEN excluded.academic_period <> 'unknown' THEN excluded.academic_period ELSE dim_date.academic_period END
        """,
        (
            dk,
            iso_date,
            d.year,
            ((d.month - 1) // 3) + 1,
            d.month,
            MONTH_NAMES[d.month],
            d.day,
            d.weekday(),
            DAY_NAMES[d.weekday()],
            1 if d.weekday() >= 5 else 0,
            is_holiday,
            holiday_name,
            academic_period,
        ),
    )
    return dk


def init_database(db_path: Path = DEFAULT_DB_PATH, schema_path: Path = SQL_DIR / "sqlite_schema.sql") -> None:
    """Create tables and indexes in SQLite from the authoritative schema file."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = schema_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)


def load_dimensions_and_consumption(
    db_path: Path = DEFAULT_DB_PATH,
    baseline_csv: Path = BASELINE_DIR / "hostel_a_baseline_100d.csv",
    synthetic_csv: Path = SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv",
    baseline_meta_json: Path = BASELINE_DIR / "baseline_metadata.json",
    original_preds_csv: Path = BASELINE_DIR / "original_lstm_test_predictions.csv",
) -> dict[str, int]:
    """Populate dim_zone, dim_date, fact_consumption, and immutable original model records."""
    init_database(db_path)
    counts: dict[str, int] = {}

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")

        # 1. Load zones
        for z in DEFAULT_ZONES:
            conn.execute(
                """
                INSERT OR REPLACE INTO dim_zone (
                    zone_id, zone_name, zone_type, occupancy_capacity,
                    base_demand_liters, tank_capacity_liters,
                    pump_power_kw, pump_rate_lph, fixed_hours_per_day
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    z.zone_id,
                    z.zone_name,
                    z.zone_type,
                    z.occupancy_capacity,
                    z.base_demand_liters,
                    z.tank_capacity_liters,
                    z.pump_power_kw,
                    z.pump_rate_lph,
                    z.fixed_hours_per_day,
                ),
            )
        counts["dim_zone"] = len(DEFAULT_ZONES)

        # 2. Load baseline 100d CSV
        baseline_rows = 0
        if baseline_csv.exists():
            with baseline_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    dk = _upsert_date(conn, row["date"], int(row["is_holiday"]), "", "unknown")
                    rain = None if row["rainfall_mm"] == "" else float(row["rainfall_mm"])
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO fact_consumption (
                            dataset_name, date_key, zone_id, demand_liters,
                            temperature_c, humidity_pct, rainfall_mm,
                            occupancy_factor, occupancy_count,
                            is_injected_anomaly, anomaly_type, data_origin
                        ) VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, NULL, 0, 'none', ?)
                        """,
                        (
                            "baseline_100d",
                            dk,
                            row["zone_id"],
                            float(row["demand_liters"]),
                            float(row["temperature_c"]),
                            rain,
                            row["data_origin"],
                        ),
                    )
                    baseline_rows += 1
        counts["baseline_100d_rows"] = baseline_rows

        # 3. Load upgraded synthetic 2y 5-zone CSV
        synth_rows = 0
        if synthetic_csv.exists():
            with synthetic_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    dk = _upsert_date(
                        conn,
                        row["date"],
                        int(row["is_holiday"]),
                        row.get("holiday_name", ""),
                        row.get("academic_period", "unknown"),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO fact_consumption (
                            dataset_name, date_key, zone_id, demand_liters,
                            temperature_c, humidity_pct, rainfall_mm,
                            occupancy_factor, occupancy_count,
                            is_injected_anomaly, anomaly_type, data_origin
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "synthetic_2y_5zones",
                            dk,
                            row["zone_id"],
                            float(row["demand_liters"]),
                            float(row["temperature_c"]),
                            float(row["humidity_pct"]),
                            float(row["rainfall_mm"]),
                            float(row["occupancy_factor"]),
                            int(row["occupancy_count"]),
                            int(row["is_injected_anomaly"]),
                            row["anomaly_type"],
                            row["data_origin"],
                        ),
                    )
                    synth_rows += 1
        counts["synthetic_2y_5zones_rows"] = synth_rows

        # 4. Seed original immutable benchmark metrics into fact_model_runs (idempotent)
        if baseline_meta_json.exists():
            meta = json.loads(baseline_meta_json.read_text(encoding="utf-8"))
            conn.execute(
                "DELETE FROM fact_model_runs WHERE dataset_name = ? AND split_label = ?",
                ("baseline_100d", "original_test_13d"),
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            entries = [
                ("Original LSTM (Notebook)", "deep_learning", meta["original_lstm_metrics"], "Executed notebook Cell 20/22; dropped first 7 test days."),
                ("Naive Lag-1 Persistence", "baseline", meta["naive_lag1_metrics_same_13d"], "Audit recomputation on same 13 test days."),
                ("Training-Mean Baseline", "baseline", meta["train_mean_metrics_same_13d"], f"Constant train mean = {meta['train_mean_liters']} L."),
            ]
            for name, family, metrics, note in entries:
                conn.execute(
                    """
                    INSERT INTO fact_model_runs (
                        dataset_name, model_name, model_family, zone_scope,
                        horizon_days, split_label, n_samples,
                        mae_liters, rmse_liters, mape_percent, smape_percent, r2,
                        notes, recorded_at
                    ) VALUES (?, ?, ?, 'Z1', 1, 'original_test_13d', ?, ?, ?, ?, NULL, ?, ?, ?)
                    """,
                    (
                        "baseline_100d",
                        name,
                        family,
                        int(metrics["n"]),
                        metrics["mae_liters"],
                        metrics["rmse_liters"],
                        metrics["mape_percent"],
                        metrics["r2"],
                        note,
                        now_iso,
                    ),
                )
            counts["original_model_runs"] = len(entries)

        # 5. Seed original LSTM test predictions into fact_forecast
        if original_preds_csv.exists():
            conn.execute(
                "DELETE FROM fact_forecast WHERE dataset_name = ? AND model_name = ?",
                ("baseline_100d", "Original LSTM (Notebook)"),
            )
            pred_count = 0
            with original_preds_csv.open("r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    dk = _to_date_key(row["date"])
                    conn.execute(
                        """
                        INSERT INTO fact_forecast (
                            dataset_name, date_key, zone_id, model_name, horizon_days,
                            actual_liters, predicted_liters, lower_80_liters, upper_80_liters, residual_liters
                        ) VALUES (?, ?, ?, 'Original LSTM (Notebook)', 1, ?, ?, NULL, NULL, ?)
                        """,
                        (
                            "baseline_100d",
                            dk,
                            row["zone_id"],
                            float(row["actual_liters"]),
                            float(row["predicted_liters"]),
                            float(row["residual_liters"]),
                        ),
                    )
                    pred_count += 1
            counts["original_forecast_rows"] = pred_count

        counts["dim_date"] = conn.execute("SELECT COUNT(*) FROM dim_date").fetchone()[0]
        conn.commit()

    return counts


def query_table_counts(db_path: Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return row counts for all core warehouse tables."""
    tables = (
        "dim_zone",
        "dim_date",
        "fact_consumption",
        "fact_model_runs",
        "fact_forecast",
        "fact_anomaly",
        "fact_pumping_plan",
    )
    with sqlite3.connect(db_path) as conn:
        return {t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


if __name__ == "__main__":
    loaded = load_dimensions_and_consumption()
    print(f"Loaded SQLite database: {DEFAULT_DB_PATH}")
    for k, v in loaded.items():
        print(f"  {k}: {v}")
    print("Warehouse table totals:", query_table_counts())
