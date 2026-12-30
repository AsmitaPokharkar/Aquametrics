"""Comprehensive EDA, statistical analysis, and data-quality profiling.

All core statistical computations use Python stdlib so they execute identically
in minimal containers and full local Python 3.11 environments. Optional plotting
helpers (Matplotlib, Seaborn, Plotly) live in ``generate_eda_plots`` and are
only invoked when those libraries are installed locally.

IMPORTANT: ``baseline_100d`` and ``synthetic_2y_5zones`` are analyzed and
reported strictly separately. Both datasets are synthetic; observed patterns
reflect generator rules and assumptions, not empirical real-world campus data.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from water_intelligence.config import BASELINE_DIR, PROCESSED_DIR, SYNTHETIC_DIR

DISCLAIMER = (
    "SYNTHETIC DATA — Statistical relationships reflect synthetic generator "
    "assumptions and must NOT be presented as real-world empirical campus findings."
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _std_sample(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (n - 1))


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _skewness(values: list[float]) -> float:
    n = len(values)
    if n < 3:
        return 0.0
    m = _mean(values)
    s = _std_sample(values)
    if s == 0:
        return 0.0
    return (n / ((n - 1) * (n - 2))) * sum(((x - m) / s) ** 3 for x in values)


def describe_series(values: list[float]) -> dict[str, Any]:
    """Return full descriptive statistics plus Tukey IQR fence outlier count."""
    if not values:
        return {"count": 0}
    s = sorted(values)
    q1 = _quantile(s, 0.25)
    med = _quantile(s, 0.50)
    q3 = _quantile(s, 0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    m = _mean(values)
    sd = _std_sample(values)
    outliers_low = sum(1 for v in values if v < lower)
    outliers_high = sum(1 for v in values if v > upper)
    return {
        "count": len(values),
        "mean": round(m, 2),
        "std": round(sd, 2),
        "cv_percent": round((sd / m) * 100.0, 2) if m != 0 else 0.0,
        "min": round(s[0], 2),
        "q1": round(q1, 2),
        "median": round(med, 2),
        "q3": round(q3, 2),
        "max": round(s[-1], 2),
        "iqr": round(iqr, 2),
        "skewness": round(_skewness(values), 3),
        "iqr_lower_fence": round(lower, 2),
        "iqr_upper_fence": round(upper, 2),
        "iqr_outliers_low": outliers_low,
        "iqr_outliers_high": outliers_high,
    }


def pearson_corr(xs: list[float], ys: list[float]) -> float | None:
    """Compute sample Pearson correlation, returning None if variance is zero or n < 3."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def lag_autocorr(series: list[float], lag: int) -> float | None:
    if lag <= 0 or len(series) <= lag + 2:
        return None
    return pearson_corr(series[:-lag], series[lag:])


def linear_slope_per_day(values: list[float]) -> float:
    """Ordinary least squares slope of demand over day index (liters/day)."""
    n = len(values)
    if n < 2:
        return 0.0
    xm = (n - 1) / 2.0
    ym = _mean(values)
    num = sum((i - xm) * (y - ym) for i, y in enumerate(values))
    den = sum((i - xm) ** 2 for i in range(n))
    return round(num / den, 2) if den > 0 else 0.0


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _group_mean(rows: list[dict[str, str]], key_fn) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        buckets[str(key_fn(r))].append(float(r["demand_liters"]))
    return {
        k: {"count": len(v), "mean_liters": round(_mean(v), 2)}
        for k, v in sorted(buckets.items())
    }


def _analyze_zone_rows(rows: list[dict[str, str]], is_synthetic_v2: bool) -> dict[str, Any]:
    rows_sorted = sorted(rows, key=lambda r: r["date"])
    demands = [float(r["demand_liters"]) for r in rows_sorted]
    temps = [float(r["temperature_c"]) for r in rows_sorted]

    # Rain correlation computed strictly on non-NULL rainfall rows
    rain_pairs = [
        (float(r["rainfall_mm"]), float(r["demand_liters"]))
        for r in rows_sorted
        if r.get("rainfall_mm", "") != ""
    ]
    rain_corr = (
        pearson_corr([p[0] for p in rain_pairs], [p[1] for p in rain_pairs])
        if len(rain_pairs) >= 3
        else None
    )
    rainy_vals = [p[1] for p in rain_pairs if p[0] > 0]
    dry_vals = [p[1] for p in rain_pairs if p[0] == 0]

    hum_corr = None
    if is_synthetic_v2:
        hums = [float(r["humidity_pct"]) for r in rows_sorted]
        hum_corr = pearson_corr(hums, demands)

    # Temperature split at 25 C (threshold used in original notebook formula)
    warm_vals = [d for t, d in zip(temps, demands) if t > 25.0]
    cool_vals = [d for t, d in zip(temps, demands) if t <= 25.0]

    missing_counts = {}
    for col in ("demand_liters", "temperature_c", "rainfall_mm"):
        missing_counts[col] = sum(1 for r in rows_sorted if r.get(col, "") == "")

    result: dict[str, Any] = {
        "date_range": [rows_sorted[0]["date"], rows_sorted[-1]["date"]],
        "missing_counts": missing_counts,
        "demand_stats": describe_series(demands),
        "temperature_stats": describe_series(temps),
        "trend_slope_liters_per_day": linear_slope_per_day(demands),
        "autocorrelation": {
            "lag_1": lag_autocorr(demands, 1),
            "lag_7": lag_autocorr(demands, 7),
            "lag_14": lag_autocorr(demands, 14),
        },
        "weather_relationships": {
            "corr_demand_vs_temp": pearson_corr(temps, demands),
            "corr_demand_vs_humidity": hum_corr,
            "corr_demand_vs_rainfall": rain_corr,
            "rainfall_non_null_n": len(rain_pairs),
            "mean_demand_temp_gt_25c": round(_mean(warm_vals), 2) if warm_vals else None,
            "mean_demand_temp_le_25c": round(_mean(cool_vals), 2) if cool_vals else None,
            "mean_demand_rainy_days": round(_mean(rainy_vals), 2) if rainy_vals else None,
            "mean_demand_dry_days": round(_mean(dry_vals), 2) if dry_vals else None,
        },
        "calendar_breakdowns": {
            "by_day_type": _group_mean(
                rows_sorted,
                lambda r: "holiday"
                if r["is_holiday"] == "1"
                else ("weekend" if int(r["dayofweek"]) >= 5 else "weekday"),
            ),
            "by_month": _group_mean(rows_sorted, lambda r: f"{int(r['month']):02d}"),
            "by_dayofweek": _group_mean(rows_sorted, lambda r: r["dayofweek"]),
        },
    }

    if is_synthetic_v2:
        result["calendar_breakdowns"]["by_academic_period"] = _group_mean(
            rows_sorted, lambda r: r["academic_period"]
        )
        y2024 = [float(r["demand_liters"]) for r in rows_sorted if r["year"] == "2024"]
        y2025 = [float(r["demand_liters"]) for r in rows_sorted if r["year"] == "2025"]
        if y2024 and y2025:
            m24, m25 = _mean(y2024), _mean(y2025)
            result["year_over_year"] = {
                "mean_2024": round(m24, 2),
                "mean_2025": round(m25, 2),
                "pct_change": round((m25 - m24) / m24 * 100.0, 2) if m24 > 0 else 0.0,
            }
        # Injected anomaly counts reported solely for audit — NOT used in modeling
        anom_counts: dict[str, int] = defaultdict(int)
        for r in rows_sorted:
            if r.get("is_injected_anomaly") == "1":
                anom_counts[r["anomaly_type"]] += 1
        result["injected_anomaly_audit"] = {
            "total": sum(anom_counts.values()),
            "by_type": dict(sorted(anom_counts.items())),
        }

    return result


def analyze_baseline_dataset(
    csv_path: Path = BASELINE_DIR / "hostel_a_baseline_100d.csv",
) -> dict[str, Any]:
    rows = _load_csv_rows(csv_path)
    return {
        "dataset_name": "baseline_100d",
        "source_file": csv_path.name,
        "data_origin": "original_notebook_synthetic",
        "disclaimer": DISCLAIMER,
        "total_rows": len(rows),
        "total_demand_liters": int(sum(float(r["demand_liters"]) for r in rows)),
        "zones": {
            "Z1": _analyze_zone_rows(rows, is_synthetic_v2=False),
        },
        "notes": [
            "Baseline rainfall_mm is NULL for 95 of 100 rows (only rows 0-4 printed in notebook Cell 5); rainfall correlation is computed only on n=5 non-null rows and is NOT statistically reliable.",
            "Original notebook temperature formula peaks in April while seasonal_factor peaks Jun-Aug (outside the 100-day Jan-Apr window).",
        ],
    }


def analyze_synthetic_dataset(
    csv_path: Path = SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv",
) -> dict[str, Any]:
    rows = _load_csv_rows(csv_path)
    by_zone: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_zone[r["zone_id"]].append(r)

    zone_ids = sorted(by_zone.keys())
    zone_reports: dict[str, Any] = {}
    aligned_series: dict[str, list[float]] = {}

    for zid in zone_ids:
        z_rows = sorted(by_zone[zid], key=lambda r: r["date"])
        zone_reports[zid] = {
            "zone_name": z_rows[0]["zone_name"],
            "zone_type": z_rows[0]["zone_type"],
            **_analyze_zone_rows(z_rows, is_synthetic_v2=True),
        }
        aligned_series[zid] = [float(r["demand_liters"]) for r in z_rows]

    cross_zone_corr: dict[str, dict[str, float | None]] = {}
    for z1 in zone_ids:
        cross_zone_corr[z1] = {
            z2: pearson_corr(aligned_series[z1], aligned_series[z2]) for z2 in zone_ids
        }

    # Campus-wide total daily demand
    daily_totals: dict[str, float] = defaultdict(float)
    for r in rows:
        daily_totals[r["date"]] += float(r["demand_liters"])
    total_series = [daily_totals[d] for d in sorted(daily_totals.keys())]

    return {
        "dataset_name": "synthetic_2y_5zones",
        "source_file": csv_path.name,
        "data_origin": "upgraded_synthetic_v2",
        "disclaimer": DISCLAIMER,
        "total_rows": len(rows),
        "total_demand_liters": int(sum(total_series)),
        "campus_daily_total_stats": describe_series(total_series),
        "cross_zone_correlation": cross_zone_corr,
        "zones": zone_reports,
        "notes": [
            "All correlations and calendar differences reflect the upgraded_synthetic_v2 generator rules and western-India climate curve.",
            "Injected anomaly counts are recorded solely for downstream detector evaluation; they are excluded from forecasting model inputs.",
        ],
    }


def write_eda_outputs(output_dir: Path = PROCESSED_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute and persist separate EDA JSON reports for baseline and synthetic datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_eda = analyze_baseline_dataset()
    synth_eda = analyze_synthetic_dataset()

    with (output_dir / "eda_baseline_100d.json").open("w", encoding="utf-8") as fh:
        json.dump(baseline_eda, fh, indent=2)
    with (output_dir / "eda_synthetic_2y_5zones.json").open("w", encoding="utf-8") as fh:
        json.dump(synth_eda, fh, indent=2)

    return baseline_eda, synth_eda


def generate_eda_plots(output_dir: Path = PROCESSED_DIR / "figures") -> list[Path]:
    """Generate Matplotlib/Seaborn/Plotly EDA figures (requires local Python packages)."""
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-untyped]
        import pandas as pd  # type: ignore[import-untyped]
        import seaborn as sns  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "Local visualization packages (pandas, matplotlib, seaborn) are required to render EDA plots. "
            "Install requirements.txt in a local Python 3.11 environment."
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    df_base = pd.read_csv(BASELINE_DIR / "hostel_a_baseline_100d.csv", parse_dates=["date"])
    df_syn = pd.read_csv(SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv", parse_dates=["date"])

    sns.set_theme(style="whitegrid")

    # 1. Baseline 100d time series
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df_base["date"], df_base["demand_liters"], color="#0284c7", linewidth=1.6)
    ax.set_title("Baseline 100-Day Water Demand — Hostel A (Original Synthetic)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand (Liters)")
    fig.tight_layout()
    p1 = output_dir / "baseline_100d_demand_series.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Upgraded 5-zone demand distribution boxplot
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df_syn, x="zone_name", y="demand_liters", ax=ax, palette="Blues")
    ax.set_title("Upgraded 2-Year Synthetic Demand Distribution by Zone")
    ax.set_xlabel("Campus Zone")
    ax.set_ylabel("Daily Demand (Liters)")
    fig.tight_layout()
    p2 = output_dir / "synthetic_zone_boxplot.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # 3. Cross-zone correlation heatmap
    pivot = df_syn.pivot(index="date", columns="zone_name", values="demand_liters")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot.corr(), annot=True, fmt=".2f", cmap="YlGnBu", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Cross-Zone Daily Demand Correlation (Synthetic v2)")
    fig.tight_layout()
    p3 = output_dir / "synthetic_cross_zone_corr.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3)

    # 4. Monthly seasonality profile per zone
    monthly = df_syn.groupby(["month", "zone_name"])["demand_liters"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=monthly, x="month", y="demand_liters", hue="zone_name", marker="o", ax=ax)
    ax.set_title("Monthly Average Demand by Zone (Synthetic v2)")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Demand (Liters/day)")
    fig.tight_layout()
    p4 = output_dir / "synthetic_monthly_seasonality.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    created.append(p4)

    return created


if __name__ == "__main__":
    base, syn = write_eda_outputs()
    b_stats = base["zones"]["Z1"]["demand_stats"]
    b_w = base["zones"]["Z1"]["weather_relationships"]
    print(f"[baseline_100d] mean={b_stats['mean']} L | std={b_stats['std']} L | skew={b_stats['skewness']} | r(temp)={b_w['corr_demand_vs_temp']} | r(rain, n={b_w['rainfall_non_null_n']})={b_w['corr_demand_vs_rainfall']}")
    print(f"  autocorr: {base['zones']['Z1']['autocorrelation']}")
    print(f"  by_day_type: {base['zones']['Z1']['calendar_breakdowns']['by_day_type']}")

    print(f"\n[synthetic_2y_5zones] campus daily total mean={syn['campus_daily_total_stats']['mean']:,.2f} L | total_rows={syn['total_rows']}")
    for zid, z in syn["zones"].items():
        ds = z["demand_stats"]
        ac = z["autocorrelation"]
        wr = z["weather_relationships"]
        print(
            f"  {zid} ({z['zone_name']}): mean={ds['mean']:,.1f} | IQR={ds['iqr']:,.1f} | "
            f"outliers={ds['iqr_outliers_low']+ds['iqr_outliers_high']} | "
            f"lag1={ac['lag_1']} lag7={ac['lag_7']} | r(temp)={wr['corr_demand_vs_temp']} r(rain)={wr['corr_demand_vs_rainfall']}"
        )
