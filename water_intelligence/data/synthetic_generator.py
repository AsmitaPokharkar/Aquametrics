"""Upgraded multi-zone synthetic campus water demand dataset generator.

IMPORTANT: This module produces SYNTHETIC data for analytics, ML benchmarking,
anomaly detection testing, and BI prototyping. It is NOT real campus meter data.

Improvements over the original 100-day generator:
1. Covers 5 campus zones (Hostel A, Hostel B, Academic Block, Canteen, Gardens)
   over 730 days (2024-01-01 to 2025-12-30) with deterministic seeding.
2. Fixes the original temperature phase mismatch so summer peaks in Apr-Jun
   (~34-36 C in Navi Mumbai / western India) and drops in Dec-Jan (~23-24 C).
3. Adds realistic monsoon rainfall (Jun-Sep) and academic calendar regimes
   (semester, exams, summer/winter vacation, Indian national holidays).
4. Adds campus-wide shared weather so cross-zone correlation analysis is valid.
5. Injects explicitly labeled synthetic anomalies (pipe_leak, valve_burst,
   meter_spike, supply_drop) so anomaly detectors can be evaluated rigorously.
"""

from __future__ import annotations

import csv
import json
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from water_intelligence.config import DEFAULT_ZONES, SYNTHETIC_DIR, ZoneSpec

# Fixed representative Indian public holidays (month, day) for synthetic calendar
PUBLIC_HOLIDAYS: dict[tuple[int, int], str] = {
    (1, 1): "New Year Day",
    (1, 26): "Republic Day",
    (3, 25): "Festival Holiday",
    (5, 1): "Maharashtra Day / Labour Day",
    (8, 15): "Independence Day",
    (10, 2): "Gandhi Jayanti",
    (11, 1): "Diwali Break Day",
    (12, 25): "Christmas Day",
}


def get_academic_period(d: date) -> tuple[str, float]:
    """Return (academic_period_name, occupancy_factor) for an Indian engineering campus."""
    m = d.month
    if m == 6 or (m == 5 and d.day >= 20):
        return "summer_vacation", 0.38
    if m == 12 and d.day >= 18:
        return "winter_vacation", 0.48
    if (m == 5 and d.day < 20) or (m == 11 and d.day >= 15) or (m == 12 and d.day < 18):
        return "exam_period", 0.92
    return "regular_semester", 1.00


def get_climate_day(rng: random.Random, d: date) -> dict[str, float]:
    """Generate realistic western-India daily weather (peaks pre-monsoon Apr-May, rainy Jun-Sep)."""
    day_of_year = d.timetuple().tm_yday
    # Peak around day 130 (May 10), trough around day 15 (Jan 15)
    seasonal_temp = 27.5 + 5.8 * math.cos(2.0 * math.pi * (day_of_year - 130) / 365.0)
    # Monsoon cloud cover cools peak temperatures slightly (Jun-Sep)
    if 6 <= d.month <= 9:
        seasonal_temp -= 2.2

    temp_c = round(max(15.0, min(43.0, rng.gauss(seasonal_temp, 1.9))), 1)

    # Humidity (%) correlated with monsoon season
    hum_mean = 82.0 if 6 <= d.month <= 9 else (50.0 if 2 <= d.month <= 4 else 62.0)
    humidity_pct = round(max(25.0, min(98.0, rng.gauss(hum_mean, 7.5))), 1)

    # Monsoon rainfall probability and intensity
    if d.month in (7, 8):
        rain_prob, rain_scale = 0.72, 18.0
    elif d.month in (6, 9):
        rain_prob, rain_scale = 0.50, 12.0
    elif d.month in (5, 10):
        rain_prob, rain_scale = 0.16, 6.0
    else:
        rain_prob, rain_scale = 0.03, 3.0

    rainfall_mm = round(rng.expovariate(1.0 / rain_scale), 1) if rng.random() < rain_prob else 0.0
    return {
        "temperature_c": temp_c,
        "humidity_pct": humidity_pct,
        "rainfall_mm": rainfall_mm,
    }


def _zone_multipliers(
    zone: ZoneSpec,
    day_of_week: int,
    is_holiday: bool,
    academic_period: str,
    occupancy_factor: float,
    temp_c: float,
    rainfall_mm: float,
) -> float:
    """Zone-specific realistic consumption multipliers."""
    is_weekend = day_of_week >= 5

    # Weekend effect differs strongly by zone type
    if zone.zone_type == "Residential":
        dow_mult = 0.91 if is_weekend else 1.00
        occ_mult = 0.45 + 0.55 * occupancy_factor
        hol_mult = 0.72 if is_holiday else 1.00
    elif zone.zone_type == "Instructional":
        dow_mult = 0.28 if is_weekend else 1.00
        occ_mult = 0.20 + 0.80 * occupancy_factor
        hol_mult = 0.22 if is_holiday else 1.00
    elif zone.zone_type == "Food Service":
        dow_mult = 0.74 if is_weekend else 1.00
        occ_mult = 0.35 + 0.65 * occupancy_factor
        hol_mult = 0.45 if is_holiday else 1.00
    else:  # Irrigation / Gardens
        dow_mult = 0.95 if is_weekend else 1.00
        occ_mult = 1.00
        hol_mult = 1.00

    # Exam periods slightly elevate hostel occupancy usage late night
    if academic_period == "exam_period" and zone.zone_type == "Residential":
        occ_mult *= 1.05

    # Weather effects
    cooling_deg = max(0.0, temp_c - 25.0)
    if zone.zone_type == "Irrigation":
        temp_mult = 1.0 + 0.025 * cooling_deg
        rain_mult = 0.20 if rainfall_mm >= 5.0 else (0.55 if rainfall_mm > 0.0 else 1.0)
    else:
        temp_mult = 1.0 + 0.012 * cooling_deg
        rain_mult = 0.94 if rainfall_mm >= 8.0 else (0.97 if rainfall_mm > 0.0 else 1.0)

    return dow_mult * occ_mult * hol_mult * temp_mult * rain_mult


def _build_anomaly_schedule(
    zones: tuple[ZoneSpec, ...],
    start_dt: date,
    n_days: int,
    seed: int,
) -> dict[tuple[str, date], tuple[str, float]]:
    """Inject reproducible, labeled synthetic anomalies for detector benchmarking.

    Includes multi-day pipe leaks, single-day valve bursts/meter spikes, and
    temporary supply drops. Returns {(zone_id, date): (anomaly_type, multiplier)}.
    """
    rng = random.Random(seed + 99)
    schedule: dict[tuple[str, date], tuple[str, float]] = {}

    # Deterministic realistic scenarios spread across train, val, and test periods
    presets = [
        ("Z1", 95, 4, "pipe_leak", 1.38),        # 4-day Hostel A leak in Apr 2024
        ("Z1", 310, 1, "meter_spike", 1.65),     # Single-day spike in Nov 2024
        ("Z1", 520, 3, "pipe_leak", 1.34),       # 3-day leak in Jun 2025
        ("Z1", 675, 1, "valve_burst", 1.80),     # Test-window burst in Nov 2025
        ("Z2", 180, 3, "pipe_leak", 1.36),       # 3-day leak in Jun 2024
        ("Z2", 440, 1, "supply_drop", 0.35),     # Maintenance shutdown/drop in Mar 2025
        ("Z2", 650, 2, "pipe_leak", 1.42),       # Test-window leak in Oct 2025
        ("Z3", 230, 1, "valve_burst", 1.95),     # Weekend/academic burst
        ("Z3", 615, 2, "pipe_leak", 1.50),       # Test-window leak
        ("Z4", 140, 1, "meter_spike", 1.72),     # Canteen meter fault
        ("Z4", 690, 1, "supply_drop", 0.30),     # Canteen supply interruption
        ("Z5", 410, 3, "pipe_leak", 1.60),       # Irrigation main leak
        ("Z5", 660, 1, "valve_burst", 1.85),     # Test-window irrigation burst
    ]

    for zone_id, offset, duration, label, mult in presets:
        if any(z.zone_id == zone_id for z in zones):
            for k in range(duration):
                if 0 <= offset + k < n_days:
                    jitter = rng.uniform(-0.04, 0.04)
                    schedule[(zone_id, start_dt + timedelta(days=offset + k))] = (
                        label,
                        max(0.15, mult + jitter),
                    )
    return schedule


def generate_campus_dataset(
    start_date: str = "2024-01-01",
    n_days: int = 730,
    seed: int = 2026,
    zones: tuple[ZoneSpec, ...] = DEFAULT_ZONES,
    inject_anomalies: bool = True,
    output_dir: Path = SYNTHETIC_DIR,
) -> dict[str, Any]:
    """Generate the 5-zone, 2-year synthetic campus dataset and persist CSV + metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    start_dt = date.fromisoformat(start_date)

    anomalies = (
        _build_anomaly_schedule(zones, start_dt, n_days, seed) if inject_anomalies else {}
    )

    rows: list[dict[str, Any]] = []
    # Maintain mild AR(1) residual autocorrelation per zone for realistic time-series behavior
    prev_noise = {z.zone_id: 0.0 for z in zones}

    for day_idx in range(n_days):
        d = start_dt + timedelta(days=day_idx)
        weather = get_climate_day(rng, d)
        holiday_name = PUBLIC_HOLIDAYS.get((d.month, d.day), "")
        is_holiday = 1 if holiday_name else 0
        academic_period, occupancy_factor = get_academic_period(d)
        dow = d.weekday()
        is_weekend = 1 if dow >= 5 else 0

        for z in zones:
            mult = _zone_multipliers(
                zone=z,
                day_of_week=dow,
                is_holiday=bool(is_holiday),
                academic_period=academic_period,
                occupancy_factor=occupancy_factor,
                temp_c=weather["temperature_c"],
                rainfall_mm=weather["rainfall_mm"],
            )
            # Slow annual growth/drift (~1.5% across 2 years)
            trend_mult = 1.0 + 0.015 * (day_idx / max(1, n_days))
            # AR(1) noise centered around 0 with ~4.2% daily std
            innovation = rng.gauss(0.0, 0.036)
            noise = 0.45 * prev_noise[z.zone_id] + innovation
            prev_noise[z.zone_id] = noise
            noise_mult = max(0.75, min(1.25, 1.0 + noise))

            expected_normal = z.base_demand_liters * mult * trend_mult * noise_mult

            anom_info = anomalies.get((z.zone_id, d))
            if anom_info:
                anomaly_type, anom_mult = anom_info
                is_anomaly = 1
                actual_demand = expected_normal * anom_mult
            else:
                anomaly_type = "none"
                is_anomaly = 0
                actual_demand = expected_normal

            demand_liters = max(0, int(round(actual_demand)))
            occupancy_count = (
                int(round(z.occupancy_capacity * occupancy_factor * (0.25 if is_holiday and z.zone_type != "Residential" else 1.0)))
                if z.occupancy_capacity > 0
                else 0
            )

            rows.append(
                {
                    "date": d.isoformat(),
                    "zone_id": z.zone_id,
                    "zone_name": z.zone_name,
                    "zone_type": z.zone_type,
                    "demand_liters": demand_liters,
                    "temperature_c": weather["temperature_c"],
                    "humidity_pct": weather["humidity_pct"],
                    "rainfall_mm": weather["rainfall_mm"],
                    "is_holiday": is_holiday,
                    "holiday_name": holiday_name,
                    "is_weekend": is_weekend,
                    "dayofweek": dow,
                    "month": d.month,
                    "year": d.year,
                    "academic_period": academic_period,
                    "occupancy_factor": round(occupancy_factor, 2),
                    "occupancy_count": occupancy_count,
                    "is_injected_anomaly": is_anomaly,
                    "anomaly_type": anomaly_type,
                    "data_origin": "upgraded_synthetic_v2",
                }
            )

    csv_path = output_dir / "campus_water_synthetic_2y_5zones.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    end_date = (start_dt + timedelta(days=n_days - 1)).isoformat()
    anomaly_counts: dict[str, int] = {}
    for r in rows:
        if r["is_injected_anomaly"] == 1:
            t = str(r["anomaly_type"])
            anomaly_counts[t] = anomaly_counts.get(t, 0) + 1

    meta = {
        "file": csv_path.name,
        "data_origin": "upgraded_synthetic_v2",
        "disclaimer": "SYNTHETIC DATA — NOT REAL-WORLD CAMPUS MEASUREMENTS",
        "seed": seed,
        "start_date": start_date,
        "end_date": end_date,
        "n_days": n_days,
        "n_zones": len(zones),
        "total_rows": len(rows),
        "total_injected_anomalies": sum(anomaly_counts.values()),
        "anomaly_counts_by_type": anomaly_counts,
        "zone_summary": {
            z.zone_id: {
                "zone_name": z.zone_name,
                "mean_demand_liters": round(
                    sum(r["demand_liters"] for r in rows if r["zone_id"] == z.zone_id) / n_days, 2
                ),
            }
            for z in zones
        },
        "improvements_over_baseline": [
            "Aligned western-India temperature curve (peaks Apr-May, cools in Jun-Sep monsoon).",
            "Added realistic monsoon rainfall intensity and relative humidity.",
            "Expanded from 1 zone (100 days) to 5 campus zones (730 days = 3,650 rows).",
            "Added academic calendar regimes (regular semester, exams, summer/winter vacations).",
            "Injected labeled anomalies (pipe_leak, valve_burst, meter_spike, supply_drop) for evaluation.",
            "Added AR(1) temporal autocorrelation for realistic forecasting benchmarks.",
        ],
    }

    meta_path = output_dir / "synthetic_metadata.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return meta


if __name__ == "__main__":
    info = generate_campus_dataset()
    print(f"Generated {info['total_rows']} rows across {info['n_zones']} zones ({info['start_date']}..{info['end_date']})")
    print(f"Injected anomalies: {info['total_injected_anomalies']} -> {info['anomaly_counts_by_type']}")
    for zid, stats in info["zone_summary"].items():
        print(f"  {zid} ({stats['zone_name']}): mean {stats['mean_demand_liters']:,.1f} L/day")
