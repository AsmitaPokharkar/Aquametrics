"""Data quality and schema validation suite (stdlib Python, zero external deps)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from water_intelligence.config import BASELINE_DIR, PROCESSED_DIR, SYNTHETIC_DIR

BASELINE_REQUIRED_COLS = {
    "date",
    "zone_id",
    "demand_liters",
    "temperature_c",
    "rainfall_mm",
    "is_holiday",
    "dayofweek",
    "month",
}

SYNTHETIC_REQUIRED_COLS = {
    "date",
    "zone_id",
    "zone_name",
    "zone_type",
    "demand_liters",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "is_holiday",
    "dayofweek",
    "month",
    "academic_period",
    "occupancy_factor",
    "is_injected_anomaly",
    "anomaly_type",
}


def validate_consumption_csv(
    csv_path: Path,
    required_cols: set[str],
    allow_null_rainfall: bool = False,
) -> dict[str, Any]:
    """Run structural, physical-bound, duplicate, and chronological gap checks."""
    issues: list[str] = []
    warnings: list[str] = []

    if not csv_path.exists():
        return {"file": str(csv_path), "passed": False, "issues": ["File not found"], "warnings": []}

    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        columns = set(reader.fieldnames or [])
        rows = list(reader)

    missing_cols = sorted(required_cols - columns)
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    if not rows:
        issues.append("Dataset is empty (0 rows).")
        return {"file": csv_path.name, "passed": False, "issues": issues, "warnings": warnings}

    null_counts: Counter[str] = Counter()
    seen_keys: set[tuple[str, str]] = set()
    dup_keys = 0
    neg_demand = 0
    out_of_range_temp = 0
    out_of_range_rain = 0
    bad_holidays = 0
    dates_by_zone: dict[str, list[date]] = {}

    for row in rows:
        for col in required_cols & columns:
            val = row.get(col, "")
            if val is None or val == "":
                null_counts[col] += 1

        key = (row.get("zone_id", ""), row.get("date", ""))
        if key in seen_keys:
            dup_keys += 1
        seen_keys.add(key)

        try:
            d = date.fromisoformat(row["date"])
            dates_by_zone.setdefault(row["zone_id"], []).append(d)
        except Exception:
            issues.append(f"Invalid ISO date: {row.get('date')!r}")

        try:
            demand = float(row["demand_liters"])
            if demand < 0:
                neg_demand += 1
        except Exception:
            issues.append(f"Non-numeric demand_liters: {row.get('demand_liters')!r}")

        try:
            temp = float(row["temperature_c"])
            if temp < -10 or temp > 55:
                out_of_range_temp += 1
        except Exception:
            issues.append(f"Non-numeric temperature_c: {row.get('temperature_c')!r}")

        rain_raw = row.get("rainfall_mm", "")
        if rain_raw != "":
            try:
                rain = float(rain_raw)
                if rain < 0 or rain > 500:
                    out_of_range_rain += 1
            except Exception:
                issues.append(f"Non-numeric rainfall_mm: {rain_raw!r}")

        if row.get("is_holiday") not in ("0", "1"):
            bad_holidays += 1

    if dup_keys > 0:
        issues.append(f"Found {dup_keys} duplicate (zone_id, date) keys.")
    if neg_demand > 0:
        issues.append(f"Found {neg_demand} negative demand_liters values.")
    if out_of_range_temp > 0:
        issues.append(f"Found {out_of_range_temp} out-of-range temperature_c values.")
    if out_of_range_rain > 0:
        issues.append(f"Found {out_of_range_rain} out-of-range rainfall_mm values.")
    if bad_holidays > 0:
        issues.append(f"Found {bad_holidays} invalid is_holiday flags.")

    for col, count in sorted(null_counts.items()):
        if col == "rainfall_mm" and allow_null_rainfall:
            warnings.append(
                f"Column 'rainfall_mm' has {count} NULL rows (expected for baseline notebook output)."
            )
        else:
            issues.append(f"Column '{col}' has {count} unexpected NULL values.")

    # Check date continuity per zone
    gap_count = 0
    for zid, dlist in dates_by_zone.items():
        d_sorted = sorted(set(dlist))
        for prev_d, curr_d in zip(d_sorted, d_sorted[1:]):
            if curr_d - prev_d != timedelta(days=1):
                gap_count += 1
                issues.append(f"Date gap in zone {zid}: {prev_d} -> {curr_d}")

    return {
        "file": csv_path.name,
        "row_count": len(rows),
        "zone_count": len(dates_by_zone),
        "null_counts": dict(null_counts),
        "duplicate_keys": dup_keys,
        "date_gaps": gap_count,
        "passed": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
    }


def run_all_validations(output_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Validate both baseline and upgraded synthetic datasets and persist JSON report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "baseline_100d": validate_consumption_csv(
            BASELINE_DIR / "hostel_a_baseline_100d.csv",
            BASELINE_REQUIRED_COLS,
            allow_null_rainfall=True,
        ),
        "synthetic_2y_5zones": validate_consumption_csv(
            SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv",
            SYNTHETIC_REQUIRED_COLS,
            allow_null_rainfall=False,
        ),
    }
    report["all_passed"] = report["baseline_100d"]["passed"] and report["synthetic_2y_5zones"]["passed"]

    out_path = output_dir / "data_validation_report.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    result = run_all_validations()
    for name in ("baseline_100d", "synthetic_2y_5zones"):
        r = result[name]
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] {r['file']} | rows={r.get('row_count')} | zones={r.get('zone_count')}")
        for w in r["warnings"]:
            print(f"  WARN: {w}")
        for err in r["issues"]:
            print(f"  ISSUE: {err}")
