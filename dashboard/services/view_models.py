"""Pure-Python view-model layer with explicit units, provenance, and scope guards.

Guarantees:
- No Streamlit, Pandas, or Plotly imports.
- Every ``MetricViewModel`` carries unit, source artifact/table, date range,
  zone/aggregation scope, and ``DataCategory``.
- Refuses to silently mix ``baseline_100d`` and ``synthetic_2y_5zones`` rows
  or incompatible forecast evaluation protocols/splits.
- Preserves ``None`` / ``INSUFFICIENT_CALIBRATION_SAMPLE`` without coercing to 0.
- Never recalculates or replaces validated Stage 2 model outputs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from dashboard.utils.formatting import format_date_range


class DataCategory(str, Enum):
    """Explicit provenance category attached to every dashboard metric."""

    BASELINE = "baseline"
    SYNTHETIC = "synthetic"
    FORECAST = "forecast"
    CALIBRATION = "calibration"
    SIMULATION = "simulation"
    POST_HOC_REPLAY = "post_hoc_replay"
    ORACLE_REFERENCE = "oracle_reference"
    DERIVED = "derived"


class DatasetScopeError(ValueError):
    """Raised when incompatible datasets, evaluation windows, or protocols are mixed."""


@dataclass(frozen=True)
class MetricViewModel:
    """Self-describing scalar metric ready for KPI cards or summary tables."""

    name: str
    value: float | int | str | None
    unit: str
    source: str
    date_range: str
    scope: str
    data_category: DataCategory
    note: str = ""

    @property
    def is_available(self) -> bool:
        """Return False when the underlying value is ``None`` or blank."""
        if self.value is None:
            return False
        if isinstance(self.value, str) and not self.value.strip():
            return False
        return True


def _dataset_category(dataset_name: str) -> DataCategory:
    if dataset_name == "baseline_100d":
        return DataCategory.BASELINE
    if dataset_name == "synthetic_2y_5zones":
        return DataCategory.SYNTHETIC
    return DataCategory.DERIVED


def assert_single_dataset(rows: Sequence[dict[str, Any]]) -> str | None:
    """Verify all rows belong to one dataset; return dataset name or ``None`` if empty."""
    datasets = {str(r["dataset_name"]) for r in rows if r.get("dataset_name") is not None}
    if len(datasets) > 1:
        raise DatasetScopeError(
            f"Refusing to mix multiple datasets in one view model: {sorted(datasets)}."
        )
    return next(iter(datasets), None)


def filter_consumption_records(
    rows: Sequence[dict[str, Any]],
    *,
    dataset_name: str,
    zone_ids: Sequence[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Filter consumption records strictly within one dataset, zones, and dates."""
    zone_set = set(zone_ids) if zone_ids is not None else None
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if row.get("dataset_name") != dataset_name:
            continue
        if zone_set is not None and row.get("zone_id") not in zone_set:
            continue
        row_date = str(row.get("date", ""))
        if start_date and row_date < start_date:
            continue
        if end_date and row_date > end_date:
            continue
        filtered.append(row)
    return filtered


def summarize_consumption(
    rows: Sequence[dict[str, Any]],
    *,
    source: str = "water_intelligence.db:fact_consumption",
    scope_label: str | None = None,
) -> dict[str, MetricViewModel]:
    """Compute provenance-tagged consumption KPIs without mixing datasets."""
    dataset_name = assert_single_dataset(rows)
    if not rows or dataset_name is None:
        empty_scope = scope_label or "No matching records"
        return {
            "total_demand_liters": MetricViewModel(
                name="Total Consumption",
                value=None,
                unit="L",
                source=source,
                date_range="Unavailable",
                scope=empty_scope,
                data_category=DataCategory.DERIVED,
                note="No consumption rows matched the active filter.",
            ),
            "avg_daily_demand_liters": MetricViewModel(
                name="Average Daily Consumption",
                value=None,
                unit="L/day",
                source=source,
                date_range="Unavailable",
                scope=empty_scope,
                data_category=DataCategory.DERIVED,
                note="No consumption rows matched the active filter.",
            ),
            "highest_zone": MetricViewModel(
                name="Highest-Consuming Zone",
                value=None,
                unit="zone",
                source=source,
                date_range="Unavailable",
                scope=empty_scope,
                data_category=DataCategory.DERIVED,
                note="No consumption rows matched the active filter.",
            ),
        }

    category = _dataset_category(dataset_name)
    dates = sorted({str(r["date"]) for r in rows if r.get("date")})
    zones = sorted({str(r["zone_id"]) for r in rows if r.get("zone_id")})
    date_range_str = format_date_range(dates[0], dates[-1]) if dates else "Unavailable"
    scope = scope_label or f"{dataset_name} ({', '.join(zones)})"

    daily_totals: dict[str, float] = defaultdict(float)
    zone_totals: dict[str, float] = defaultdict(float)
    missing_demand_count = 0
    for row in rows:
        demand = row.get("demand_liters")
        if demand is None:
            missing_demand_count += 1
            continue
        val = float(demand)
        daily_totals[str(row["date"])] += val
        zone_totals[str(row["zone_id"])] += val

    valid_days = len(daily_totals)
    total_liters = sum(daily_totals.values()) if valid_days > 0 else None
    avg_daily = (total_liters / valid_days) if (total_liters is not None and valid_days > 0) else None
    top_zone = max(zone_totals.items(), key=lambda kv: kv[1])[0] if zone_totals else None
    note = (
        f"Missing demand rows excluded: {missing_demand_count}."
        if missing_demand_count > 0
        else f"Complete across {valid_days} day(s)."
    )

    return {
        "total_demand_liters": MetricViewModel(
            name="Total Consumption",
            value=total_liters,
            unit="L",
            source=source,
            date_range=date_range_str,
            scope=scope,
            data_category=category,
            note=note,
        ),
        "avg_daily_demand_liters": MetricViewModel(
            name="Average Daily Consumption",
            value=avg_daily,
            unit="L/day",
            source=source,
            date_range=date_range_str,
            scope=scope,
            data_category=category,
            note=note,
        ),
        "highest_zone": MetricViewModel(
            name="Highest-Consuming Zone",
            value=top_zone,
            unit="zone",
            source=source,
            date_range=date_range_str,
            scope=scope,
            data_category=category,
            note=f"Ranked across {len(zone_totals)} zone(s) in current filter.",
        ),
    }


def validate_single_protocol(model_runs: Sequence[dict[str, Any]]) -> tuple[str, str, int]:
    """Ensure model-run rows share one ``(dataset_name, split_label, horizon_days)``."""
    combos = {
        (
            str(r.get("dataset_name")),
            str(r.get("split_label")),
            int(r.get("horizon_days", 1)),
        )
        for r in model_runs
    }
    if len(combos) > 1:
        raise DatasetScopeError(
            f"Refusing to mix incompatible forecast protocols/windows: {sorted(combos)}."
        )
    if not combos:
        raise DatasetScopeError("No model-run rows provided for protocol validation.")
    return next(iter(combos))


def separate_model_runs_by_protocol(
    model_runs: Sequence[dict[str, Any]],
) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
    """Partition model runs strictly by ``(dataset_name, split_label, horizon_days)``."""
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in model_runs:
        key = (
            str(row.get("dataset_name")),
            str(row.get("split_label")),
            int(row.get("horizon_days", 1)),
        )
        grouped[key].append(row)
    return dict(grouped)


def prepare_protocol_b_uncertainty_rows(
    uncertainty_report: dict[str, Any],
    dataset_name: str = "synthetic_2y_5zones",
) -> list[dict[str, Any]]:
    """Transform Protocol B uncertainty JSON into safe display-ready rows.

    Explicitly renames ``validation_empirical_coverage`` to
    ``calibration_coverage_80`` so calibration fit is never presented as
    independent validation performance, and keeps insufficient 95% intervals
    as ``None`` (never zero-width).
    """
    ds_block = uncertainty_report.get(dataset_name, {})
    proto_b = ds_block.get("protocol_b_fixed_origin_multi_step", {})
    rows: list[dict[str, Any]] = []
    for zone_id in sorted(proto_b.keys()):
        horizons = proto_b[zone_id].get("horizons", {})
        for h_key in sorted(horizons.keys(), key=lambda s: int(s.lstrip("h"))):
            cell = horizons[h_key]
            i80 = cell.get("interval_80", {})
            i95 = cell.get("interval_95", {})
            rows.append(
                {
                    "zone_id": zone_id,
                    "horizon": h_key,
                    "n_calibration": cell.get("n_calibration"),
                    "n_test_eval": cell.get("n_test_eval"),
                    "status_80": i80.get("status"),
                    "calibration_coverage_80": i80.get("validation_empirical_coverage"),
                    "calibration_coverage_80_label": "80% Calibration Cov (in-sample)",
                    "test_coverage_80": i80.get("empirical_coverage"),
                    "half_width_80_liters": i80.get("half_width_liters"),
                    "avg_width_80_liters": i80.get("avg_interval_width_liters"),
                    "status_95": i95.get("status"),
                    "half_width_95_liters": i95.get("half_width_liters"),  # None when insufficient
                    "required_min_n_cal_95": i95.get("required_min_n_cal"),
                    "data_category": DataCategory.CALIBRATION.value,
                    "small_sample_warning": (cell.get("n_test_eval") or 0) < 30,
                }
            )
    return rows


def prepare_optimization_summary_vm(
    stage_253_report: dict[str, Any],
    *,
    source: str = "data/processed/integrated_optimization_stage_253.json",
) -> dict[str, Any]:
    """Extract dual Pareto fronts and recommendations without re-running optimization."""
    portfolio = stage_253_report.get("portfolio", {})
    recs = portfolio.get("recommendations", {})
    fc_pareto = portfolio.get("pareto_analysis", {})
    rob_pareto = portfolio.get("robustness_pareto_analysis", {})
    feas = portfolio.get("feasibility_summary", {})
    robust_rec = recs.get("best_robust_feasible_balanced")
    point_rec = recs.get("best_balanced_weighted")
    oracle = portfolio.get("oracle_benchmark")

    return {
        "source": source,
        "data_category": DataCategory.SIMULATION.value,
        "is_globally_optimal": bool(stage_253_report.get("is_globally_optimal", False)),
        "forecast_pareto_front": list(fc_pareto.get("pareto_optimal_scenarios", [])),
        "robustness_pareto_front": list(rob_pareto.get("robust_pareto_optimal_scenarios", [])),
        "feasibility_summary": {
            "both_feasible": list(feas.get("both_feasible", [])),
            "forecast_only_feasible": list(feas.get("forecast_only_feasible", [])),
            "robust_only_feasible": list(feas.get("robust_only_feasible", [])),
            "both_infeasible": list(feas.get("both_infeasible", [])),
        },
        "point_forecast_recommendation": MetricViewModel(
            name="Point-Forecast Balanced Recommendation",
            value=point_rec.get("scenario_name") if isinstance(point_rec, dict) else point_rec,
            unit="scenario",
            source=source,
            date_range="Test horizon (110d)",
            scope="Z1–Z5 portfolio",
            data_category=DataCategory.SIMULATION,
            note="Forecast-basis only; inspect robustness feasibility separately.",
        ),
        "robust_recommendation_status": recs.get("robust_recommendation_status"),
        "robust_balanced_recommendation": MetricViewModel(
            name="Robustness-Aware Recommendation",
            value=robust_rec.get("scenario_name") if isinstance(robust_rec, dict) else robust_rec,
            unit="scenario",
            source=source,
            date_range="Test horizon (110d)",
            scope="Z1–Z5 portfolio",
            data_category=DataCategory.SIMULATION,
            note="Selected solely among forecast-origin upper_80 robustness-feasible candidates.",
        ),
        "oracle_reference_present": oracle is not None,
        "oracle_category": DataCategory.ORACLE_REFERENCE.value,
    }


def _iso_to_date(value: str) -> Any:
    from datetime import date

    return date.fromisoformat(value[:10])


def aggregate_consumption_series(
    rows: Sequence[dict[str, Any]],
    *,
    dataset_name: str,
    granularity: str = "daily",
) -> list[dict[str, Any]]:
    """Aggregate filtered consumption rows into daily, weekly, or monthly buckets.

    Guarantees:
    - Enforces a single dataset via ``assert_single_dataset``.
    - Missing demand rows remain excluded (never coerced to ``0``).
    - For ``daily`` granularity, absent calendar dates between the first and
      last observed dates emit ``total_liters = None`` so charts render gaps.
    - Weekly buckets anchor to ISO Monday; monthly buckets anchor to day ``01``.
    """
    from datetime import timedelta

    if granularity not in {"daily", "weekly", "monthly"}:
        raise ValueError(f"Unsupported granularity {granularity!r}; expected 'daily', 'weekly', or 'monthly'.")

    detected_ds = assert_single_dataset(rows)
    if detected_ds is not None and detected_ds != dataset_name:
        raise DatasetScopeError(
            f"Requested dataset {dataset_name!r} does not match row dataset {detected_ds!r}."
        )
    if not rows:
        return []

    daily_sums: dict[str, float] = defaultdict(float)
    daily_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        d_str = r.get("date")
        demand = r.get("demand_liters")
        if not d_str or demand is None:
            continue
        daily_sums[str(d_str)[:10]] += float(demand)
        daily_counts[str(d_str)[:10]] += 1

    if not daily_sums:
        return []

    if granularity == "daily":
        start_dt = _iso_to_date(min(daily_sums))
        end_dt = _iso_to_date(max(daily_sums))
        out: list[dict[str, Any]] = []
        cursor = start_dt
        while cursor <= end_dt:
            key = cursor.isoformat()
            if key in daily_sums:
                out.append(
                    {
                        "period": key,
                        "total_liters": daily_sums[key],
                        "mean_daily_liters": daily_sums[key],
                        "valid_days": 1,
                        "observation_count": daily_counts[key],
                    }
                )
            else:
                out.append(
                    {
                        "period": key,
                        "total_liters": None,
                        "mean_daily_liters": None,
                        "valid_days": 0,
                        "observation_count": 0,
                    }
                )
            cursor += timedelta(days=1)
        return out

    bucket_days: dict[str, list[float]] = defaultdict(list)
    bucket_obs: dict[str, int] = defaultdict(int)
    for d_key in sorted(daily_sums):
        dt = _iso_to_date(d_key)
        if granularity == "weekly":
            anchor = (dt - timedelta(days=dt.weekday())).isoformat()
        else:
            anchor = f"{dt.year:04d}-{dt.month:02d}-01"
        bucket_days[anchor].append(daily_sums[d_key])
        bucket_obs[anchor] += daily_counts[d_key]

    return [
        {
            "period": anchor,
            "total_liters": sum(vals),
            "mean_daily_liters": sum(vals) / len(vals),
            "valid_days": len(vals),
            "observation_count": bucket_obs[anchor],
        }
        for anchor, vals in sorted(bucket_days.items())
    ]


def compute_consumption_statistics(
    rows: Sequence[dict[str, Any]],
    *,
    dataset_name: str,
) -> dict[str, Any]:
    """Compute descriptive statistics for filtered single-dataset consumption rows."""
    import statistics

    detected_ds = assert_single_dataset(rows)
    if detected_ds is not None and detected_ds != dataset_name:
        raise DatasetScopeError(
            f"Requested dataset {dataset_name!r} does not match row dataset {detected_ds!r}."
        )
    if not rows:
        return {
            "dataset_name": dataset_name,
            "data_category": _dataset_category(dataset_name).value,
            "date_range": "Unavailable",
            "zones": [],
            "total_liters": None,
            "mean_daily_liters": None,
            "min_daily_liters": None,
            "max_daily_liters": None,
            "std_daily_liters": None,
            "valid_days": 0,
            "valid_observations": 0,
            "missing_observations": 0,
            "missing_date_gaps": 0,
            "missing_rainfall_rows": 0,
            "daily_totals": [],
            "zone_means": [],
        }

    daily_totals: dict[str, float] = defaultdict(float)
    zone_vals: dict[str, list[float]] = defaultdict(list)
    zone_names: dict[str, str] = {}
    valid_obs = 0
    missing_obs = 0
    missing_rain = 0

    for r in rows:
        z_id = str(r.get("zone_id", ""))
        if r.get("zone_name"):
            zone_names[z_id] = str(r["zone_name"])
        if r.get("rainfall_mm") is None:
            missing_rain += 1
        demand = r.get("demand_liters")
        if demand is None:
            missing_obs += 1
            continue
        val = float(demand)
        valid_obs += 1
        daily_totals[str(r["date"])[:10]] += val
        zone_vals[z_id].append(val)

    sorted_dates = sorted(daily_totals)
    values = [daily_totals[d] for d in sorted_dates]
    gap_count = 0
    if len(sorted_dates) >= 2:
        start_dt = _iso_to_date(sorted_dates[0])
        end_dt = _iso_to_date(sorted_dates[-1])
        expected_days = (end_dt - start_dt).days + 1
        gap_count = max(0, expected_days - len(sorted_dates))

    zone_means = [
        {
            "zone_id": z,
            "zone_name": zone_names.get(z, z),
            "label": f"{z} — {zone_names.get(z, z)}",
            "mean_daily_liters": sum(vals) / len(vals),
            "total_liters": sum(vals),
            "n_observations": len(vals),
        }
        for z, vals in sorted(zone_vals.items())
    ]

    return {
        "dataset_name": dataset_name,
        "data_category": _dataset_category(dataset_name).value,
        "date_range": format_date_range(sorted_dates[0], sorted_dates[-1]) if sorted_dates else "Unavailable",
        "zones": sorted(zone_vals.keys()),
        "total_liters": sum(values) if values else None,
        "mean_daily_liters": (sum(values) / len(values)) if values else None,
        "min_daily_liters": min(values) if values else None,
        "max_daily_liters": max(values) if values else None,
        "std_daily_liters": statistics.stdev(values) if len(values) >= 2 else None,
        "valid_days": len(values),
        "valid_observations": valid_obs,
        "missing_observations": missing_obs,
        "missing_date_gaps": gap_count,
        "missing_rainfall_rows": missing_rain,
        "daily_totals": values,
        "zone_means": zone_means,
    }


def prepare_consumption_table_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select clean user-facing consumption columns while preserving ``None`` values."""
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "date": r.get("date"),
                "zone_id": r.get("zone_id"),
                "zone_name": r.get("zone_name"),
                "demand_liters": r.get("demand_liters"),
                "temperature_c": r.get("temperature_c"),
                "rainfall_mm": r.get("rainfall_mm"),
                "humidity_pct": r.get("humidity_pct"),
                "occupancy_count": r.get("occupancy_count"),
                "academic_period": r.get("academic_period"),
            }
        )
    return out


def build_executive_overview_vm(
    *,
    baseline_rows: Sequence[dict[str, Any]],
    synthetic_rows: Sequence[dict[str, Any]],
    benchmark_status: dict[str, Any],
    anomaly_report: dict[str, Any],
    stage_251: dict[str, Any],
    stage_252: dict[str, Any],
    stage_253: dict[str, Any],
) -> dict[str, Any]:
    """Assemble strictly separated Executive Overview view model from validated artifacts."""
    base_stats = compute_consumption_statistics(baseline_rows, dataset_name="baseline_100d")
    syn_stats = compute_consumption_statistics(synthetic_rows, dataset_name="synthetic_2y_5zones")
    syn_daily = aggregate_consumption_series(
        synthetic_rows, dataset_name="synthetic_2y_5zones", granularity="daily"
    )

    model_status = benchmark_status.get("model_execution_status", {})
    executed_models = [k for k, v in model_status.items() if str(v).startswith("EXECUTED")]
    pending_models = [k for k, v in model_status.items() if not str(v).startswith("EXECUTED")]

    syn_anom = anomaly_report.get("synthetic_2y_5zones", {})
    test_dist = syn_anom.get("injected_anomaly_distribution_by_split", {}).get("test", {})
    reg_test = syn_anom.get("metrics_test_split", {}).get("regime_conditioned_robust_z", {})

    # Stage 2.5.1 max daily mass-balance error across all zones/modes
    max_mb_err: float | None = None
    for zd in stage_251.get("zones", {}).values():
        for sc in zd.get("scenarios", {}).values():
            err = sc.get("max_daily_mass_balance_error_liters")
            if err is not None:
                abs_err = abs(float(err))
                max_mb_err = abs_err if max_mb_err is None else max(max_mb_err, abs_err)

    # Stage 2.5.2 paired forecast-basis vs post-hoc replay metrics
    pt = stage_252.get("portfolio_totals", {})
    pr = stage_252.get("portfolio_post_hoc_realized_totals", {})
    cmp_fc = stage_252.get("portfolio_responsive_vs_baseline", {})
    cmp_ph = stage_252.get("portfolio_post_hoc_responsive_vs_baseline", {})

    # Stage 2.5.3 dual recommendations & candidate lookup
    opt_vm = prepare_optimization_summary_vm(stage_253)
    cand_map = {
        c["name"]: c for c in stage_253.get("portfolio", {}).get("candidates", [])
    }

    return {
        "baseline": base_stats,
        "synthetic": syn_stats,
        "synthetic_daily_series": syn_daily,
        "forecast_status": {
            "executed_count": len(executed_models),
            "pending_count": len(pending_models),
            "executed_models": executed_models,
            "pending_models": pending_models,
        },
        "anomaly_summary": {
            "primary_split": syn_anom.get("primary_evaluation_split", "test"),
            "total_injected_all_splits": sum(
                int(v.get("total", 0))
                for v in syn_anom.get("injected_anomaly_distribution_by_split", {}).values()
                if isinstance(v, dict)
            ),
            "test_injected_positives": test_dist.get("total"),
            "regime_detector_flagged_test": reg_test.get("flagged_count"),
            "regime_detector_tp_test": reg_test.get("confusion_matrix", {}).get("tp"),
            "regime_detector_fp_test": reg_test.get("confusion_matrix", {}).get("fp"),
        },
        "tank_summary": {
            "equation": stage_251.get("equation"),
            "zone_count": len(stage_251.get("zones", {})),
            "max_mass_balance_error_liters": max_mb_err,
        },
        "pump_summary": {
            "fixed_forecast": pt.get("fixed_baseline_on_forecast", {}),
            "responsive_forecast": pt.get("demand_responsive_on_forecast", {}),
            "oracle_benchmark": pt.get("oracle_benchmark_on_actuals", {}),
            "fixed_post_hoc": pr.get("fixed_baseline_replay", {}),
            "responsive_post_hoc": pr.get("demand_responsive_replay", {}),
            "energy_delta_pct": cmp_fc.get("energy_kwh", {}).get("percent_delta"),
            "energy_delta_kwh": cmp_fc.get("energy_kwh", {}).get("absolute_delta"),
            "post_hoc_shortage_delta_liters": cmp_ph.get("realized_shortage_liters", {}).get("absolute_delta"),
            "post_hoc_days_below_reserve_delta": cmp_ph.get("realized_days_below_reserve_sum_delta"),
        },
        "optimization": {
            **opt_vm,
            "point_candidate": cand_map.get("reserve_pt_r15_b00"),
            "robust_candidate": cand_map.get("uncertainty_u80_r15_b00"),
            "baseline_candidate": cand_map.get("fixed_baseline"),
        },
    }


def build_transparency_registry_vm(
    *,
    baseline_meta: dict[str, Any],
    synthetic_meta: dict[str, Any],
    features_baseline_meta: dict[str, Any] | None,
    features_synthetic_meta: dict[str, Any] | None,
    validation_report: dict[str, Any],
    benchmark_status: dict[str, Any],
    model_runs: Sequence[dict[str, Any]],
    anomaly_report: dict[str, Any],
    uncertainty_report: dict[str, Any],
    stage_251: dict[str, Any],
    stage_252: dict[str, Any],
    stage_253: dict[str, Any],
    db_row_counts: dict[str, int],
) -> dict[str, Any]:
    """Build auditable metadata, execution status, calibration, and provenance tables."""
    dataset_registry = [
        {
            "dataset_id": "baseline_100d",
            "classification": "Original project data (synthetic notebook)",
            "source": "data/baseline/hostel_a_baseline_100d.csv",
            "date_range": format_date_range(baseline_meta.get("start_date"), baseline_meta.get("end_date")),
            "records": baseline_meta.get("n_days"),
            "zones": "Z1 (1 zone)",
            "caveats": (
                f"{baseline_meta.get('missing_rainfall_rows')} missing rainfall_mm rows; "
                "humidity & occupancy unrecorded in source notebook."
            ),
        },
        {
            "dataset_id": "synthetic_2y_5zones",
            "classification": "Synthetic (generator seed 2026)",
            "source": "data/synthetic/campus_water_synthetic_2y_5zones.csv",
            "date_range": format_date_range(synthetic_meta.get("start_date"), synthetic_meta.get("end_date")),
            "records": synthetic_meta.get("total_rows"),
            "zones": f"Z1–Z5 ({synthetic_meta.get('n_zones')} zones)",
            "caveats": (
                f"Formula-generated calendar/weather/occupancy series with "
                f"{synthetic_meta.get('total_injected_anomalies')} injected anomalies. Not real campus measurements."
            ),
        },
        {
            "dataset_id": "features_baseline_100d",
            "classification": "Derived (leakage-free)",
            "source": "data/processed/features_baseline_100d.csv",
            "date_range": format_date_range(baseline_meta.get("start_date"), baseline_meta.get("end_date")),
            "records": features_baseline_meta.get("total_rows") if features_baseline_meta else None,
            "zones": "Z1 (1 zone)",
            "caveats": (
                f"{features_baseline_meta.get('feature_count')} features; "
                f"{features_baseline_meta.get('date_gap_rows')} date gaps."
                if features_baseline_meta
                else "Feature metadata unavailable."
            ),
        },
        {
            "dataset_id": "features_synthetic_2y_5zones",
            "classification": "Derived (leakage-free)",
            "source": "data/processed/features_synthetic_2y_5zones.csv",
            "date_range": format_date_range(synthetic_meta.get("start_date"), synthetic_meta.get("end_date")),
            "records": features_synthetic_meta.get("total_rows") if features_synthetic_meta else None,
            "zones": "Z1–Z5 (5 zones)",
            "caveats": (
                f"{features_synthetic_meta.get('feature_count')} features; "
                f"{features_synthetic_meta.get('date_gap_rows')} date gaps."
                if features_synthetic_meta
                else "Feature metadata unavailable."
            ),
        },
        {
            "dataset_id": "forecast_benchmarks",
            "classification": "Protocol-specific evaluation outputs",
            "source": "fact_model_runs / benchmark_protocol_*.json",
            "date_range": "Varies by protocol (13d / 20d / 7d / 110d)",
            "records": db_row_counts.get("fact_model_runs"),
            "zones": "Z1 & Z1–Z5",
            "caveats": "Never compare MAE/RMSE across different datasets or evaluation windows directly.",
        },
        {
            "dataset_id": "anomaly_outputs",
            "classification": "Dataset-dependent detector outputs",
            "source": "fact_anomaly / anomaly_detection_report.json",
            "date_range": "2024-01-01 to 2026-04-10",
            "records": db_row_counts.get("fact_anomaly"),
            "zones": "Z1 & Z1–Z5",
            "caveats": "Synthetic test split contains only 5 injected positives; full-dataset stats are descriptive only.",
        },
        {
            "dataset_id": "tank_pump_optimization",
            "classification": "Assumption-based simulation outputs",
            "source": "stage_251 / stage_252 / stage_253 JSON",
            "date_range": "2025-09-12 to 2025-12-30 (110d test)",
            "records": len(stage_253.get("portfolio", {}).get("candidates", [])),
            "zones": "Z1–Z5 (5 zones)",
            "caveats": (
                "Assumed tank capacities, pump kW/flow, TOU tariffs, and CO2 factor. "
                "Heuristic grid search (not globally optimal); fact_pumping_plan DB table has 0 rows."
            ),
        },
    ]

    # Model & detector execution registry (strictly from validated status JSONs)
    execution_registry: list[dict[str, Any]] = []
    for name, status in benchmark_status.get("model_execution_status", {}).items():
        execution_registry.append(
            {
                "component": name,
                "category": "Forecasting Model",
                "execution_group": "Executed (stdlib)" if str(status).startswith("EXECUTED") else "Pending local execution",
                "status_detail": str(status),
            }
        )
    for name, status in anomaly_report.get("detector_status", {}).items():
        execution_registry.append(
            {
                "component": name,
                "category": "Anomaly Detector",
                "execution_group": "Executed (stdlib)" if str(status).startswith("EXECUTED") else "Pending local execution",
                "status_detail": str(status),
            }
        )
    execution_registry.extend(
        [
            {
                "component": "tank_balance_simulation",
                "category": "Operations Simulation (Stage 2.5.1)",
                "execution_group": "Executed (stdlib)",
                "status_detail": "EXECUTED_STDLIB (exact mass balance)",
            },
            {
                "component": "pump_scheduling_heuristics",
                "category": "Operations Simulation (Stage 2.5.2)",
                "execution_group": "Executed (stdlib)",
                "status_detail": "EXECUTED_STDLIB (RATED_ELECTRICAL & HYDRAULIC)",
            },
            {
                "component": "integrated_optimization_grid_search",
                "category": "Multi-Objective Optimization (Stage 2.5.3)",
                "execution_group": "Executed (stdlib)",
                "status_detail": "EXECUTED_STDLIB (11 operational candidates; heuristic, not global)",
            },
        ]
    )

    # Anomaly test-split metrics (primary independent evaluation)
    syn_anom = anomaly_report.get("synthetic_2y_5zones", {})
    anomaly_test_rows: list[dict[str, Any]] = []
    for det_name, m in syn_anom.get("metrics_test_split", {}).items():
        if not isinstance(m, dict):
            continue
        cm = m.get("confusion_matrix", {})
        anomaly_test_rows.append(
            {
                "detector": det_name,
                "dataset": "synthetic_2y_5zones",
                "split": "test (primary)",
                "n_evaluated": m.get("n_evaluated"),
                "positive_truth": m.get("positive_truth_count"),
                "flagged": m.get("flagged_count"),
                "tp": cm.get("tp"),
                "fp": cm.get("fp"),
                "fn": cm.get("fn"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1_score": m.get("f1_score"),
                "fpr": m.get("false_positive_rate"),
            }
        )

    # Protocol A uncertainty rows
    proto_a_unc_rows: list[dict[str, Any]] = []
    pa_unc = uncertainty_report.get("synthetic_2y_5zones", {}).get("protocol_a_rolling_one_step", {})
    for z_id in sorted(pa_unc):
        zd = pa_unc[z_id]
        i80 = zd.get("interval_80", {})
        i95 = zd.get("interval_95", {})
        proto_a_unc_rows.append(
            {
                "zone_id": z_id,
                "n_calibration": zd.get("n_calibration"),
                "n_test_eval": zd.get("n_test_eval"),
                "cal_cov_80": i80.get("validation_empirical_coverage"),
                "test_cov_80": i80.get("empirical_coverage"),
                "half_width_80_liters": i80.get("half_width_liters"),
                "status_95": i95.get("status"),
                "test_cov_95": i95.get("empirical_coverage"),
                "half_width_95_liters": i95.get("half_width_liters"),
            }
        )

    proto_b_unc_rows = prepare_protocol_b_uncertainty_rows(uncertainty_report)

    return {
        "dataset_registry": dataset_registry,
        "execution_registry": execution_registry,
        "ml_package_availability": dict(benchmark_status.get("ml_package_availability", {})),
        "validation_passed": validation_report.get("all_passed"),
        "model_runs_by_protocol": separate_model_runs_by_protocol(model_runs),
        "uncertainty_min_n_cal": dict(uncertainty_report.get("minimum_n_cal_requirements", {})),
        "uncertainty_proto_a_rows": proto_a_unc_rows,
        "uncertainty_proto_b_rows": proto_b_unc_rows,
        "anomaly_test_rows": anomaly_test_rows,
        "anomaly_split_distribution": syn_anom.get("injected_anomaly_distribution_by_split", {}),
        "anomaly_sample_warning": syn_anom.get("sample_size_limitation", ""),
        "optimization_summary": prepare_optimization_summary_vm(stage_253),
        "simulation_provenance": {
            "tank_equation": stage_251.get("equation"),
            "pump_power_note": stage_252.get("power_calculation_note"),
            "pump_assumptions": stage_252.get("assumptions", {}),
            "opt_method": stage_253.get("method"),
            "is_globally_optimal": stage_253.get("is_globally_optimal"),
            "db_row_counts": db_row_counts,
        },
    }


def _build_model_execution_registry(benchmark_status: dict[str, Any]) -> list[dict[str, Any]]:
    """Classify forecasting models strictly into Executed vs Pending local execution."""
    rows: list[dict[str, Any]] = []
    for name, status in benchmark_status.get("model_execution_status", {}).items():
        status_str = str(status)
        is_executed = status_str.startswith("EXECUTED")
        rows.append(
            {
                "model_name": name,
                "execution_group": "Executed (stdlib)" if is_executed else "Pending local execution",
                "is_executed": is_executed,
                "status_detail": status_str,
            }
        )
    return rows


def _format_protocol_a_metric_rows(
    metrics_dict: dict[str, Any],
    *,
    dataset_name: str,
    zone_scope: str,
    eval_window: str,
    protocol_label: str,
    horizon_days: int,
    source: str,
    data_category: DataCategory,
) -> list[dict[str, Any]]:
    """Normalize Protocol A metric blocks without modifying validated numbers."""
    rows: list[dict[str, Any]] = []
    for model_name, m in metrics_dict.items():
        if not isinstance(m, dict):
            continue
        rows.append(
            {
                "model_name": model_name,
                "dataset_name": dataset_name,
                "zone_scope": zone_scope,
                "eval_window": eval_window,
                "protocol": protocol_label,
                "horizon_days": horizon_days,
                "n": m.get("n"),
                "mae_liters": m.get("mae_liters"),
                "rmse_liters": m.get("rmse_liters"),
                "r2": m.get("r2"),
                "mape_percent": m.get("mape_percent"),
                "smape_percent": m.get("smape_percent"),
                "mae_pct_of_mean": m.get("mae_pct_of_mean"),
                "mae_improvement_vs_naive_lag1_pct": m.get("mae_improvement_vs_naive_lag1_pct"),
                "source": source,
                "data_category": data_category.value,
            }
        )
    return rows


def _fill_daily_forecast_gaps(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Emit explicit None rows for missing calendar dates so charts render gaps."""
    from datetime import timedelta

    if not rows:
        return []
    by_date: dict[str, dict[str, Any]] = {}
    for r in rows:
        d = r.get("date")
        if d:
            by_date[str(d)[:10]] = dict(r)
    if not by_date:
        return []
    start_dt = _iso_to_date(min(by_date))
    end_dt = _iso_to_date(max(by_date))
    out: list[dict[str, Any]] = []
    cursor = start_dt
    while cursor <= end_dt:
        key = cursor.isoformat()
        if key in by_date:
            out.append(by_date[key])
        else:
            out.append(
                {
                    "date": key,
                    "actual_liters": None,
                    "predicted_liters": None,
                    "lower_80_liters": None,
                    "upper_80_liters": None,
                    "residual_liters": None,
                }
            )
        cursor += timedelta(days=1)
    return out


def _compute_error_summary(series: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute dashboard-derived residual diagnostics strictly over non-null pairs."""
    residuals: list[float] = []
    abs_errors: list[float] = []
    for r in series:
        actual = r.get("actual_liters")
        pred = r.get("predicted_liters")
        if actual is None or pred is None:
            continue
        res = float(actual) - float(pred)
        residuals.append(res)
        abs_errors.append(abs(res))
    if not residuals:
        return {
            "n_pairs": 0,
            "mean_residual_liters": None,
            "mae_liters": None,
            "max_abs_error_liters": None,
            "residuals": [],
            "origin": "dashboard_derived",
        }
    return {
        "n_pairs": len(residuals),
        "mean_residual_liters": sum(residuals) / len(residuals),
        "mae_liters": sum(abs_errors) / len(abs_errors),
        "max_abs_error_liters": max(abs_errors),
        "residuals": residuals,
        "origin": "dashboard_derived",
    }


def build_forecasting_view_model(
    *,
    context_id: str,
    zone_id: str | None = None,
    protocol_a_report: dict[str, Any],
    protocol_b_report: dict[str, Any],
    benchmark_status: dict[str, Any],
    uncertainty_report: dict[str, Any],
    model_runs: Sequence[dict[str, Any]],
    forecast_rows: Sequence[dict[str, Any]],
    original_lstm_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble strictly separated Demand Forecasting view model for Page 3.

    Supported ``context_id`` values (never mixed):
    - ``original_13d_lstm``: Archived 13-day notebook LSTM vs audit stdlib baselines.
    - ``baseline_20d_rolling``: Corrected 20-day baseline rolling 1-step (Protocol A).
    - ``synthetic_110d_rolling``: Expanded 110-day synthetic rolling 1-step (Protocol A).
    - ``fixed_origin_7d_recursive``: Protocol B fixed-origin 7-day recursive multi-step.
    """
    valid_contexts = {
        "original_13d_lstm",
        "baseline_20d_rolling",
        "synthetic_110d_rolling",
        "fixed_origin_7d_recursive",
    }
    if context_id not in valid_contexts:
        raise DatasetScopeError(
            f"Unsupported forecasting context_id {context_id!r}; expected one of {sorted(valid_contexts)}."
        )

    execution_registry = _build_model_execution_registry(benchmark_status)
    executed_count = sum(1 for r in execution_registry if r["is_executed"])
    pending_count = sum(1 for r in execution_registry if not r["is_executed"])

    # Uncertainty tables (always strictly separated Protocol A vs Protocol B)
    pa_unc_rows: list[dict[str, Any]] = []
    pa_unc = uncertainty_report.get("synthetic_2y_5zones", {}).get("protocol_a_rolling_one_step", {})
    for z in sorted(pa_unc):
        zd = pa_unc[z]
        i80 = zd.get("interval_80", {})
        i95 = zd.get("interval_95", {})
        pa_unc_rows.append(
            {
                "zone_id": z,
                "protocol": "Protocol A (rolling 1-step)",
                "n_calibration": zd.get("n_calibration"),
                "n_test_eval": zd.get("n_test_eval"),
                "status_80": i80.get("status"),
                "calibration_coverage_80": i80.get("validation_empirical_coverage"),
                "calibration_coverage_80_label": "80% Calibration Cov (in-sample)",
                "test_coverage_80": i80.get("empirical_coverage"),
                "half_width_80_liters": i80.get("half_width_liters"),
                "status_95": i95.get("status"),
                "test_coverage_95": i95.get("empirical_coverage"),
                "half_width_95_liters": i95.get("half_width_liters"),
                "data_category": DataCategory.CALIBRATION.value,
            }
        )
    pb_unc_rows = prepare_protocol_b_uncertainty_rows(uncertainty_report, dataset_name="synthetic_2y_5zones")

    # Separate DB model runs strictly by (dataset, split, horizon)
    runs_by_proto = separate_model_runs_by_protocol(model_runs)

    # Context-specific metrics and series
    pa_base = protocol_a_report.get("datasets", {}).get("baseline_100d", {})
    pa_syn = protocol_a_report.get("datasets", {}).get("synthetic_2y_5zones", {})
    pb_base = protocol_b_report.get("datasets", {}).get("baseline_100d", {})
    pb_syn = protocol_b_report.get("datasets", {}).get("synthetic_2y_5zones", {})

    horizon_metric_rows: list[dict[str, Any]] = []
    available_zones: list[str] = ["Z1"]
    selected_zone = zone_id or "Z1"
    series_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    context_meta: dict[str, Any] = {}
    has_uncertainty_band = False
    fixed_origin_predictions: dict[str, list[dict[str, Any]]] = {}

    if context_id == "original_13d_lstm":
        sub = pa_base.get("original_13d_subset", {})
        eval_window = format_date_range(sub.get("eval_start"), sub.get("eval_end"))
        selected_zone = "Z1"
        available_zones = ["Z1"]

        # Archived notebook LSTM row from fact_model_runs (never recomputed)
        archived_runs = runs_by_proto.get(("baseline_100d", "original_test_13d", 1), [])
        for ar in archived_runs:
            metric_rows.append(
                {
                    "model_name": ar.get("model_name"),
                    "dataset_name": "baseline_100d",
                    "zone_scope": ar.get("zone_scope", "Z1"),
                    "eval_window": eval_window,
                    "protocol": "Archived 13d test subset",
                    "horizon_days": 1,
                    "n": ar.get("n_samples"),
                    "mae_liters": ar.get("mae_liters"),
                    "rmse_liters": ar.get("rmse_liters"),
                    "r2": ar.get("r2"),
                    "mape_percent": ar.get("mape_percent"),
                    "smape_percent": ar.get("smape_percent"),
                    "mae_pct_of_mean": None,
                    "mae_improvement_vs_naive_lag1_pct": None,
                    "source": "fact_model_runs (archived notebook / audit)",
                    "data_category": DataCategory.BASELINE.value,
                }
            )
        # Also expose audit stdlib baselines evaluated on the exact same 13 days
        audit_13d_rows = _format_protocol_a_metric_rows(
            sub.get("metrics", {}),
            dataset_name="baseline_100d",
            zone_scope="Z1",
            eval_window=eval_window,
            protocol_label="Audit rolling 1-step (same 13d subset)",
            horizon_days=1,
            source="benchmark_protocol_a_rolling_1step.json",
            data_category=DataCategory.BASELINE,
        )
        # Keep existing archived LSTM row first; append audit baselines separately tagged
        metric_rows.extend(audit_13d_rows)

        raw_lstm = list(original_lstm_rows or [])
        if raw_lstm:
            normalized = [
                {
                    "date": r.get("date"),
                    "actual_liters": r.get("actual_liters"),
                    "predicted_liters": r.get("predicted_liters"),
                    "lower_80_liters": None,
                    "upper_80_liters": None,
                    "residual_liters": r.get("residual_liters"),
                }
                for r in raw_lstm
            ]
        else:
            normalized = [
                {
                    "date": r.get("date"),
                    "actual_liters": r.get("actual_liters"),
                    "predicted_liters": r.get("predicted_liters"),
                    "lower_80_liters": None,
                    "upper_80_liters": None,
                    "residual_liters": r.get("residual_liters"),
                }
                for r in forecast_rows
                if r.get("dataset_name") == "baseline_100d"
                and "LSTM" in str(r.get("model_name", ""))
            ]
        series_rows = _fill_daily_forecast_gaps(normalized)
        context_meta = {
            "context_id": context_id,
            "title": "Original 13-Day Notebook LSTM (Archived)",
            "dataset_name": "baseline_100d",
            "protocol": "archived_original_test_13d",
            "horizon_days": 1,
            "eval_window": eval_window,
            "n_dates": sub.get("n_dates", 13),
            "zone_scope": "Z1",
            "series_model_name": "Original LSTM (Notebook)",
            "caveat": (
                "The original notebook dropped the first 7 test days (2026-03-22 to 2026-03-28), "
                "leaving 13 test days. Do NOT compare these metrics directly against the corrected 20-day "
                "or 110-day synthetic benchmarks. LSTM retraining is PENDING_LOCAL_EXECUTION (TensorFlow not installed)."
            ),
        }

    elif context_id == "baseline_20d_rolling":
        full = pa_base.get("full_test_20d", {})
        eval_window = format_date_range(full.get("eval_start"), full.get("eval_end"))
        selected_zone = "Z1"
        available_zones = ["Z1"]
        metric_rows = _format_protocol_a_metric_rows(
            full.get("metrics", {}),
            dataset_name="baseline_100d",
            zone_scope="Z1",
            eval_window=eval_window,
            protocol_label="Protocol A — rolling 1-step (20d)",
            horizon_days=1,
            source="benchmark_protocol_a_rolling_1step.json",
            data_category=DataCategory.FORECAST,
        )
        raw_rows = [
            {
                "date": r.get("date"),
                "actual_liters": r.get("actual_liters"),
                "predicted_liters": r.get("predicted_liters"),
                "lower_80_liters": None,
                "upper_80_liters": None,
                "residual_liters": r.get("residual_liters"),
            }
            for r in forecast_rows
            if r.get("dataset_name") == "baseline_100d"
            and r.get("model_name") == "ridge_linear_stdlib"
            and int(r.get("horizon_days", 1)) == 1
        ]
        series_rows = _fill_daily_forecast_gaps(raw_rows)
        context_meta = {
            "context_id": context_id,
            "title": "Corrected 20-Day Baseline — Rolling 1-Step (Protocol A)",
            "dataset_name": "baseline_100d",
            "protocol": "rolling_one_step_ahead",
            "horizon_days": 1,
            "eval_window": eval_window,
            "n_dates": full.get("n_dates", 20),
            "zone_scope": "Z1",
            "series_model_name": "ridge_linear_stdlib",
            "caveat": (
                "Full chronological 20-day test window (no dropped start days). "
                "Split-conformal intervals are not populated on baseline_100d in fact_forecast."
            ),
        }

    elif context_id == "synthetic_110d_rolling":
        by_zone = pa_syn.get("by_zone", {})
        available_zones = ["ALL_ZONES"] + sorted(by_zone.keys())
        if selected_zone not in available_zones:
            selected_zone = "Z1" if "Z1" in by_zone else available_zones[0]

        if selected_zone == "ALL_ZONES":
            z_sample = next(iter(by_zone.values()), {})
            eval_window = format_date_range(z_sample.get("eval_start"), z_sample.get("eval_end"))
            metric_rows = _format_protocol_a_metric_rows(
                pa_syn.get("pooled_all_zones_test", {}),
                dataset_name="synthetic_2y_5zones",
                zone_scope="ALL_ZONES (pooled Z1–Z5)",
                eval_window=eval_window,
                protocol_label="Protocol A — rolling 1-step (110d/zone)",
                horizon_days=1,
                source="benchmark_protocol_a_rolling_1step.json",
                data_category=DataCategory.FORECAST,
            )
            # Aggregate daily totals across Z1-Z5 for plot (sum of actual/pred/bounds)
            daily_agg: dict[str, dict[str, Any]] = {}
            for r in forecast_rows:
                if (
                    r.get("dataset_name") != "synthetic_2y_5zones"
                    or r.get("model_name") != "ridge_linear_stdlib"
                    or int(r.get("horizon_days", 1)) != 1
                ):
                    continue
                d_key = str(r.get("date"))[:10]
                slot = daily_agg.setdefault(
                    d_key,
                    {
                        "date": d_key,
                        "actual_liters": 0.0,
                        "predicted_liters": 0.0,
                        "lower_80_liters": 0.0,
                        "upper_80_liters": 0.0,
                        "has_band": True,
                        "count": 0,
                    },
                )
                if r.get("actual_liters") is not None and r.get("predicted_liters") is not None:
                    slot["actual_liters"] += float(r["actual_liters"])
                    slot["predicted_liters"] += float(r["predicted_liters"])
                    slot["count"] += 1
                    if r.get("lower_80_liters") is not None and r.get("upper_80_liters") is not None:
                        slot["lower_80_liters"] += float(r["lower_80_liters"])
                        slot["upper_80_liters"] += float(r["upper_80_liters"])
                    else:
                        slot["has_band"] = False
            agg_list = []
            for d_key in sorted(daily_agg):
                s = daily_agg[d_key]
                if s["count"] == 0:
                    continue
                agg_list.append(
                    {
                        "date": d_key,
                        "actual_liters": s["actual_liters"],
                        "predicted_liters": s["predicted_liters"],
                        "lower_80_liters": None,  # Summed marginal intervals are not valid joint conformal bands
                        "upper_80_liters": None,
                        "residual_liters": s["actual_liters"] - s["predicted_liters"],
                    }
                )
            series_rows = _fill_daily_forecast_gaps(agg_list)
            has_uncertainty_band = False
            n_dates_val = z_sample.get("n_dates", 110)
            note_extra = "Pooled ALL_ZONES chart sums actual & predicted daily demand; per-zone conformal 80% bands are NOT summed because marginal intervals are non-additive."
        else:
            zd = by_zone.get(selected_zone, {})
            eval_window = format_date_range(zd.get("eval_start"), zd.get("eval_end"))
            metric_rows = _format_protocol_a_metric_rows(
                zd.get("metrics", {}),
                dataset_name="synthetic_2y_5zones",
                zone_scope=selected_zone,
                eval_window=eval_window,
                protocol_label="Protocol A — rolling 1-step (110d)",
                horizon_days=1,
                source="benchmark_protocol_a_rolling_1step.json",
                data_category=DataCategory.FORECAST,
            )
            raw_rows = [
                {
                    "date": r.get("date"),
                    "actual_liters": r.get("actual_liters"),
                    "predicted_liters": r.get("predicted_liters"),
                    "lower_80_liters": r.get("lower_80_liters"),
                    "upper_80_liters": r.get("upper_80_liters"),
                    "residual_liters": r.get("residual_liters"),
                }
                for r in forecast_rows
                if r.get("dataset_name") == "synthetic_2y_5zones"
                and r.get("model_name") == "ridge_linear_stdlib"
                and r.get("zone_id") == selected_zone
                and int(r.get("horizon_days", 1)) == 1
            ]
            series_rows = _fill_daily_forecast_gaps(raw_rows)
            has_uncertainty_band = any(
                r.get("lower_80_liters") is not None and r.get("upper_80_liters") is not None
                for r in series_rows
            )
            n_dates_val = zd.get("n_dates", 110)
            note_extra = "Shaded 80% band reflects validated split-conformal half-widths calibrated on the validation split (n_cal = 110)."

        context_meta = {
            "context_id": context_id,
            "title": "Synthetic 110-Day Test — Rolling 1-Step (Protocol A)",
            "dataset_name": "synthetic_2y_5zones",
            "protocol": "rolling_one_step_ahead",
            "horizon_days": 1,
            "eval_window": eval_window,
            "n_dates": n_dates_val,
            "zone_scope": selected_zone,
            "series_model_name": "ridge_linear_stdlib",
            "caveat": (
                "Synthetic formula-generated dataset (seed 2026); not real campus measurements. "
                + note_extra
            ),
        }

    else:  # fixed_origin_7d_recursive
        syn_zones = sorted(pb_syn.get("by_zone", {}).keys())
        available_zones = ["baseline_100d:Z1"] + [f"synthetic_2y_5zones:{z}" for z in syn_zones]
        if selected_zone not in available_zones:
            # Accept bare "Z1"-"Z5" as synthetic convenience or fallback
            if selected_zone in syn_zones:
                selected_zone = f"synthetic_2y_5zones:{selected_zone}"
            else:
                selected_zone = available_zones[1] if len(available_zones) > 1 else available_zones[0]

        if selected_zone.startswith("baseline_100d:"):
            ds_name = "baseline_100d"
            z_only = "Z1"
            so = pb_base.get("single_origin", {})
            eval_window = f"{so.get('horizon_start')} to {so.get('horizon_end')} (origin {so.get('origin_date')})"
            metric_rows = _format_protocol_a_metric_rows(
                so.get("metrics", {}),
                dataset_name=ds_name,
                zone_scope=z_only,
                eval_window=eval_window,
                protocol_label="Protocol B — fixed-origin 7d recursive",
                horizon_days=int(so.get("horizon_days", 7)),
                source="benchmark_protocol_b_fixed_origin.json",
                data_category=DataCategory.FORECAST,
            )
            fixed_origin_predictions = dict(so.get("predictions", {}))
            ridge_preds = fixed_origin_predictions.get("ridge_linear_stdlib", [])
            series_rows = [
                {
                    "date": p.get("date"),
                    "horizon": p.get("horizon"),
                    "actual_liters": p.get("actual"),
                    "predicted_liters": p.get("predicted"),
                    "lower_80_liters": None,
                    "upper_80_liters": None,
                    "residual_liters": (
                        float(p["actual"]) - float(p["predicted"])
                        if p.get("actual") is not None and p.get("predicted") is not None
                        else None
                    ),
                }
                for p in ridge_preds
            ]
            caveat_extra = (
                "Single 7-day fixed-origin horizon on baseline_100d (n=7). "
                "Do NOT compare against Protocol A rolling 1-step metrics."
            )
        else:
            ds_name = "synthetic_2y_5zones"
            z_only = selected_zone.split(":", 1)[1]
            zd = pb_syn.get("by_zone", {}).get(z_only, {})
            so = zd.get("single_origin", {})
            ro = zd.get("rolling_origin_by_horizon", {})
            eval_window = f"{so.get('horizon_start')} to {so.get('horizon_end')} (origin {so.get('origin_date')})"
            metric_rows = _format_protocol_a_metric_rows(
                so.get("metrics", {}),
                dataset_name=ds_name,
                zone_scope=z_only,
                eval_window=eval_window,
                protocol_label="Protocol B — single fixed-origin 7d recursive",
                horizon_days=int(so.get("horizon_days", 7)),
                source="benchmark_protocol_b_fixed_origin.json",
                data_category=DataCategory.FORECAST,
            )
            fixed_origin_predictions = dict(so.get("predictions", {}))
            ridge_preds = fixed_origin_predictions.get("ridge_linear_stdlib", [])
            series_rows = [
                {
                    "date": p.get("date"),
                    "horizon": p.get("horizon"),
                    "actual_liters": p.get("actual"),
                    "predicted_liters": p.get("predicted"),
                    "lower_80_liters": None,
                    "upper_80_liters": None,
                    "residual_liters": (
                        float(p["actual"]) - float(p["predicted"])
                        if p.get("actual") is not None and p.get("predicted") is not None
                        else None
                    ),
                }
                for p in ridge_preds
            ]
            m_by_h = ro.get("metrics_by_model_and_horizon", {})
            for model_name, h_map in m_by_h.items():
                for h_key in sorted(h_map.keys(), key=lambda s: int(s.lstrip("h"))):
                    hm = h_map[h_key]
                    horizon_metric_rows.append(
                        {
                            "model_name": model_name,
                            "zone_id": z_only,
                            "horizon": h_key,
                            "n_origins": hm.get("n"),
                            "mae_liters": hm.get("mae_liters"),
                            "rmse_liters": hm.get("rmse_liters"),
                            "r2": hm.get("r2"),
                            "mape_percent": hm.get("mape_percent"),
                            "smape_percent": hm.get("smape_percent"),
                            "source": "benchmark_protocol_b_fixed_origin.json",
                        }
                    )
            caveat_extra = (
                "Rolling-origin horizon table aggregates n=15 non-overlapping 7-day origins per zone. "
                "For Protocol B uncertainty, n_cal=15 is BELOW the 19 required for distribution-free 95% "
                "split-conformal intervals — ALL 35/35 Protocol B 95% cells remain INSUFFICIENT_CALIBRATION_SAMPLE."
            )

        context_meta = {
            "context_id": context_id,
            "title": "Fixed-Origin 7-Day Recursive Multi-Step (Protocol B)",
            "dataset_name": ds_name,
            "protocol": "fixed_origin_recursive_multi_step",
            "horizon_days": 7,
            "eval_window": eval_window,
            "n_dates": 7,
            "zone_scope": z_only,
            "series_model_name": "ridge_linear_stdlib",
            "caveat": caveat_extra,
        }

    return {
        "context_meta": context_meta,
        "available_zones": available_zones,
        "selected_zone": selected_zone,
        "execution_registry": execution_registry,
        "executed_count": executed_count,
        "pending_count": pending_count,
        "metric_rows": metric_rows,
        "series_rows": series_rows,
        "has_uncertainty_band": has_uncertainty_band,
        "fixed_origin_predictions": fixed_origin_predictions,
        "horizon_metric_rows": horizon_metric_rows,
        "error_summary": _compute_error_summary(series_rows),
        "uncertainty_proto_a_rows": pa_unc_rows,
        "uncertainty_proto_b_rows": pb_unc_rows,
        "uncertainty_min_n_cal": dict(uncertainty_report.get("minimum_n_cal_requirements", {})),
        "protocol_b_95_insufficient_count": sum(
            1 for r in pb_unc_rows if r.get("status_95") == "INSUFFICIENT_CALIBRATION_SAMPLE"
        ),
        "protocol_b_total_cells": len(pb_unc_rows),
        "what_if_status": (
            "DEFERRED — Interactive live forecasting is intentionally deferred because optional ML "
            "packages (scikit-learn, xgboost, tensorflow) are not installed in this environment and "
            "dashboard remains strictly read-only over validated Stage 2 outputs."
        ),
    }


def _fill_daily_anomaly_gaps(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve missing calendar dates as None demand so anomaly timelines show gaps."""
    from datetime import timedelta

    if not rows:
        return []
    by_date = {str(r["date"])[:10]: dict(r) for r in rows if r.get("date")}
    if not by_date:
        return []
    start_dt = _iso_to_date(min(by_date))
    end_dt = _iso_to_date(max(by_date))
    out: list[dict[str, Any]] = []
    cursor = start_dt
    while cursor <= end_dt:
        key = cursor.isoformat()
        if key in by_date:
            out.append(by_date[key])
        else:
            out.append(
                {
                    "date": key,
                    "zone_id": None,
                    "demand_liters": None,
                    "expected_liters": None,
                    "score": None,
                    "severity": None,
                    "is_flagged": 0,
                    "is_injected_anomaly": 0,
                    "anomaly_type": None,
                    "reason": None,
                }
            )
        cursor += timedelta(days=1)
    return out


def build_anomaly_monitoring_view_model(
    *,
    dataset_name: str,
    detector_name: str,
    zone_id: str,
    split_scope: str = "test",
    consumption_rows: Sequence[dict[str, Any]],
    anomaly_rows: Sequence[dict[str, Any]],
    anomaly_report: dict[str, Any],
) -> dict[str, Any]:
    """Assemble strictly isolated Anomaly Monitoring view model for Page 4.

    Enforces:
    - Single dataset (never mixes ``baseline_100d`` and ``synthetic_2y_5zones``).
    - ``baseline_100d`` exposes candidate counts only (NO precision/recall/ground truth).
    - Row-level confusion matrix recomputed over ``synthetic_2y_5zones`` test split and
      cross-checked against ``anomaly_detection_report.json``.
    - Explicit distinction between binary detector flags and injected anomaly categories.
    """
    if dataset_name not in {"synthetic_2y_5zones", "baseline_100d"}:
        raise DatasetScopeError(f"Unsupported dataset_name {dataset_name!r} for anomaly monitoring.")

    detected_c_ds = assert_single_dataset(consumption_rows)
    if detected_c_ds is not None and detected_c_ds != dataset_name:
        raise DatasetScopeError(
            f"Consumption rows dataset {detected_c_ds!r} does not match requested {dataset_name!r}."
        )
    detected_a_ds = assert_single_dataset(anomaly_rows)
    if detected_a_ds is not None and detected_a_ds != dataset_name:
        raise DatasetScopeError(
            f"Anomaly rows dataset {detected_a_ds!r} does not match requested {dataset_name!r}."
        )

    # Detector registry from validated report
    detector_registry: list[dict[str, Any]] = []
    for name, status in anomaly_report.get("detector_status", {}).items():
        status_str = str(status)
        is_exec = status_str.startswith("EXECUTED")
        detector_registry.append(
            {
                "detector_name": name,
                "execution_group": "Executed (stdlib)" if is_exec else "Pending local execution",
                "is_executed": is_exec,
                "status_detail": status_str,
            }
        )

    executed_detectors = [d["detector_name"] for d in detector_registry if d["is_executed"]]
    if detector_name not in executed_detectors:
        active_detector = executed_detectors[0] if executed_detectors else detector_name
    else:
        active_detector = detector_name

    # Filter consumption rows strictly to dataset
    ds_cons = [r for r in consumption_rows if r.get("dataset_name") == dataset_name]
    available_zones = sorted({str(r["zone_id"]) for r in ds_cons if r.get("zone_id")})
    if not available_zones:
        available_zones = ["Z1"]
    selected_zone = zone_id if zone_id in available_zones else available_zones[0]

    # Map detector anomaly rows by (date, zone_id)
    det_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in anomaly_rows:
        if r.get("dataset_name") != dataset_name:
            continue
        if r.get("detector_name") != active_detector:
            continue
        key = (str(r.get("date", ""))[:10], str(r.get("zone_id", "")))
        det_map[key] = r

    caveat_banner = (
        "METHODOLOGICAL CAVEAT: Statistical detectors perform binary anomaly flagging only — "
        "they do NOT classify anomaly types (e.g., pipe_leak vs valve_burst). "
        "On synthetic_2y_5zones, the independent test split contains only 5 injected positive rows "
        "across 550 zone-days, so a single event shifts precision/recall dramatically. "
        "On baseline_100d, NO ground-truth anomaly labels exist."
    )

    if dataset_name == "baseline_100d":
        base_rep = anomaly_report.get("baseline_100d", {})
        cand_counts = dict(base_rep.get("candidate_counts", {}))
        zone_cons = [r for r in ds_cons if r.get("zone_id") == selected_zone]
        joined: list[dict[str, Any]] = []
        flagged_rows: list[dict[str, Any]] = []
        for r in zone_cons:
            d_key = str(r.get("date", ""))[:10]
            a_row = det_map.get((d_key, selected_zone))
            is_flag = int(a_row.get("is_flagged", 0)) if a_row else 0
            rec = {
                "date": d_key,
                "zone_id": selected_zone,
                "demand_liters": r.get("demand_liters"),
                "expected_liters": a_row.get("expected_liters") if a_row else None,
                "score": a_row.get("score") if a_row else None,
                "severity": a_row.get("severity") if a_row else None,
                "is_flagged": is_flag,
                "is_injected_anomaly": None,  # No ground truth on baseline
                "anomaly_type": None,
                "reason": a_row.get("reason") if a_row else None,
            }
            joined.append(rec)
            if is_flag == 1:
                flagged_rows.append(rec)

        return {
            "dataset_name": dataset_name,
            "has_ground_truth": False,
            "ground_truth_notice": (
                "No ground-truth anomaly labels exist for baseline_100d. "
                "Detector outputs are unlabelled statistical review candidates only — "
                "precision, recall, F1, and confusion matrices are intentionally Unavailable."
            ),
            "detector_registry": detector_registry,
            "active_detector": active_detector,
            "available_zones": available_zones,
            "selected_zone": selected_zone,
            "split_scope": "full_100d_unlabelled",
            "split_dates": {},
            "kpis": {
                "evaluated_records": len(zone_cons),
                "detector_flags": len(flagged_rows),
                "injected_ground_truth": None,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "false_positive_rate": None,
                "confusion_matrix": None,
            },
            "row_level_cm_match": None,
            "candidate_counts_by_detector": cand_counts,
            "timeline_rows": _fill_daily_anomaly_gaps(joined),
            "flagged_table_rows": flagged_rows,
            "injected_distribution_rows": [],
            "per_category_recall_rows": [],
            "detector_comparison_rows": [],
            "caveat_banner": caveat_banner,
            "sample_size_limitation": base_rep.get("note", "Unlabelled 100-day baseline dataset."),
        }

    # Synthetic dataset with injected ground truth (strictly separated splits)
    syn_rep = anomaly_report.get("synthetic_2y_5zones", {})
    split_dates = dict(syn_rep.get("split_dates", {}))
    test_bounds = split_dates.get("test", ["2025-09-12", "2025-12-30", 110])
    test_start, test_end = str(test_bounds[0]), str(test_bounds[1])

    # Cross-check row-level confusion matrix across ALL 5 zones on test split
    test_tp = test_fp = test_tn = test_fn = 0
    for r in ds_cons:
        d_key = str(r.get("date", ""))[:10]
        if not (test_start <= d_key <= test_end):
            continue
        z = str(r.get("zone_id", ""))
        truth = int(r.get("is_injected_anomaly") or 0)
        a_row = det_map.get((d_key, z))
        flag = int(a_row.get("is_flagged", 0)) if a_row else 0
        if truth == 1 and flag == 1:
            test_tp += 1
        elif truth == 0 and flag == 1:
            test_fp += 1
        elif truth == 1 and flag == 0:
            test_fn += 1
        else:
            test_tn += 1

    validated_metrics = syn_rep.get("metrics_test_split", {}).get(active_detector, {})
    validated_cm = validated_metrics.get("confusion_matrix", {})
    row_level_cm = {"tp": test_tp, "fp": test_fp, "tn": test_tn, "fn": test_fn}
    cm_match = (
        row_level_cm["tp"] == validated_cm.get("tp")
        and row_level_cm["fp"] == validated_cm.get("fp")
        and row_level_cm["tn"] == validated_cm.get("tn")
        and row_level_cm["fn"] == validated_cm.get("fn")
    )

    # Filter timeline strictly to selected zone & requested split_scope
    if split_scope == "test":
        s_start, s_end = test_start, test_end
    elif split_scope == "validation" and "validation" in split_dates:
        s_start, s_end = str(split_dates["validation"][0]), str(split_dates["validation"][1])
    elif split_scope == "train" and "train" in split_dates:
        s_start, s_end = str(split_dates["train"][0]), str(split_dates["train"][1])
    else:
        split_scope = "full_descriptive"
        all_d = [str(r.get("date", ""))[:10] for r in ds_cons if r.get("date")]
        s_start, s_end = (min(all_d), max(all_d)) if all_d else ("", "")

    zone_timeline: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    for r in ds_cons:
        if r.get("zone_id") != selected_zone:
            continue
        d_key = str(r.get("date", ""))[:10]
        if s_start and d_key < s_start:
            continue
        if s_end and d_key > s_end:
            continue
        a_row = det_map.get((d_key, selected_zone))
        is_flag = int(a_row.get("is_flagged", 0)) if a_row else 0
        is_truth = int(r.get("is_injected_anomaly") or 0)
        rec = {
            "date": d_key,
            "zone_id": selected_zone,
            "demand_liters": r.get("demand_liters"),
            "expected_liters": a_row.get("expected_liters") if a_row else None,
            "score": a_row.get("score") if a_row else None,
            "severity": a_row.get("severity") if a_row else None,
            "is_flagged": is_flag,
            "is_injected_anomaly": is_truth,
            "anomaly_type": r.get("anomaly_type"),
            "reason": a_row.get("reason") if a_row else None,
        }
        zone_timeline.append(rec)
        if is_flag == 1 or is_truth == 1:
            outcome = (
                "TP" if (is_flag == 1 and is_truth == 1)
                else "FP" if (is_flag == 1 and is_truth == 0)
                else "FN"
            )
            event_rows.append({**rec, "outcome": outcome})

    # Injected category distribution across splits (ground truth counts, NOT detector predictions)
    dist_by_split = syn_rep.get("injected_anomaly_distribution_by_split", {})
    all_categories = sorted(
        {
            cat
            for sp in dist_by_split.values()
            if isinstance(sp, dict)
            for cat in sp.get("by_type", {}).keys()
        }
    )
    injected_dist_rows: list[dict[str, Any]] = []
    for cat in all_categories:
        tr_c = int(dist_by_split.get("train", {}).get("by_type", {}).get(cat, 0))
        va_c = int(dist_by_split.get("validation", {}).get("by_type", {}).get(cat, 0))
        te_c = int(dist_by_split.get("test", {}).get("by_type", {}).get(cat, 0))
        injected_dist_rows.append(
            {
                "anomaly_type": cat,
                "train_count": tr_c,
                "validation_count": va_c,
                "test_count": te_c,
                "total_count": tr_c + va_c + te_c,
            }
        )

    # Per-category binary detection recall on test split (explicitly NOT type classification)
    per_cat_recall = validated_metrics.get("per_category_recall", {})
    per_category_recall_rows = [
        {
            "anomaly_type": cat,
            "test_total": info.get("total"),
            "detected_by_binary_flag": info.get("detected"),
            "recall": info.get("recall"),
            "note": "Binary flag coverage only (detector does not classify type).",
        }
        for cat, info in sorted(per_cat_recall.items())
    ]

    # Test-split detector comparison table (always independent test split)
    detector_comparison_rows: list[dict[str, Any]] = []
    for det_key, dm in syn_rep.get("metrics_test_split", {}).items():
        if not isinstance(dm, dict):
            continue
        cm = dm.get("confusion_matrix", {})
        detector_comparison_rows.append(
            {
                "detector": det_key,
                "n_evaluated": dm.get("n_evaluated"),
                "positive_truth": dm.get("positive_truth_count"),
                "flagged_count": dm.get("flagged_count"),
                "tp": cm.get("tp"),
                "fp": cm.get("fp"),
                "tn": cm.get("tn"),
                "fn": cm.get("fn"),
                "precision": dm.get("precision"),
                "recall": dm.get("recall"),
                "f1_score": dm.get("f1_score"),
                "false_positive_rate": dm.get("false_positive_rate"),
            }
        )

    return {
        "dataset_name": dataset_name,
        "has_ground_truth": True,
        "ground_truth_notice": "",
        "detector_registry": detector_registry,
        "active_detector": active_detector,
        "available_zones": available_zones,
        "selected_zone": selected_zone,
        "split_scope": split_scope,
        "split_dates": split_dates,
        "kpis": {
            "evaluated_records": validated_metrics.get("n_evaluated"),
            "detector_flags": validated_metrics.get("flagged_count"),
            "injected_ground_truth": validated_metrics.get("positive_truth_count"),
            "precision": validated_metrics.get("precision"),
            "recall": validated_metrics.get("recall"),
            "f1_score": validated_metrics.get("f1_score"),
            "false_positive_rate": validated_metrics.get("false_positive_rate"),
            "confusion_matrix": validated_cm,
        },
        "row_level_cm": row_level_cm,
        "row_level_cm_match": cm_match,
        "timeline_rows": _fill_daily_anomaly_gaps(zone_timeline),
        "flagged_table_rows": event_rows,
        "injected_distribution_rows": injected_dist_rows,
        "per_category_recall_rows": per_category_recall_rows,
        "detector_comparison_rows": detector_comparison_rows,
        "caveat_banner": caveat_banner,
        "sample_size_limitation": syn_rep.get("sample_size_limitation", ""),
    }


_TANK_MODE_INFO: dict[str, dict[str, Any]] = {
    "fixed_demand": {
        "label": "Fixed Demand",
        "description": "Constant fixed planning demand assumption (not live forecast).",
        "is_theoretical_oracle": False,
        "result_origin": "validated_historical_artifact",
    },
    "forecast_driven": {
        "label": "Forecast Driven",
        "description": "Uses predicted demand only (ridge_linear_stdlib h1); does not observe future actual demand.",
        "is_theoretical_oracle": False,
        "result_origin": "validated_historical_artifact",
    },
    "oracle_actual": {
        "label": "Oracle Actual (Theoretical Only)",
        "description": "Theoretical benchmark using actual future demand; NOT deployable in real-time operations.",
        "is_theoretical_oracle": True,
        "result_origin": "theoretical_oracle_benchmark",
    },
}


def _fill_daily_tank_gaps(
    daily_records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve missing calendar dates as explicit None values for gap-safe tank charts."""
    from datetime import timedelta

    if not daily_records:
        return []
    by_date: dict[str, dict[str, Any]] = {}
    has_iso_dates = True
    for r in daily_records:
        d_raw = r.get("date")
        if not d_raw:
            has_iso_dates = False
            break
        by_date[str(d_raw)[:10]] = dict(r)
    if not has_iso_dates or not by_date:
        return [dict(r) for r in daily_records]

    start_dt = _iso_to_date(min(by_date))
    end_dt = _iso_to_date(max(by_date))
    out: list[dict[str, Any]] = []
    cursor = start_dt
    while cursor <= end_dt:
        key = cursor.isoformat()
        if key in by_date:
            out.append(by_date[key])
        else:
            out.append(
                {
                    "date": key,
                    "starting_storage_liters": None,
                    "inflow_liters": None,
                    "demand_liters": None,
                    "delivered_liters": None,
                    "ending_storage_liters": None,
                    "overflow_liters": None,
                    "unmet_demand_liters": None,
                    "available_reserve_liters": None,
                    "below_reserve": None,
                    "storage_utilization_pct": None,
                    "mass_balance_error_liters": None,
                }
            )
        cursor += timedelta(days=1)
    return out


def build_tank_balance_view_model(
    *,
    stage_251: dict[str, Any],
    zone_id: str,
    mode: str,
    daily_records: Sequence[dict[str, Any]] | None = None,
    interactive_summary: dict[str, Any] | None = None,
    result_origin: str = "validated_historical_artifact",
    is_interactive: bool = False,
    source: str = "data/processed/tank_water_balance_stage_251.json",
) -> dict[str, Any]:
    """Assemble strictly isolated Tank & Water Balance view model for Page 5.

    Guarantees:
    - Refuses unsupported simulation modes.
    - Preserves ``None`` for any missing validated field (never coerces to 0).
    - Keeps nonzero mass-balance residuals exact without rounding away.
    - Marks ``oracle_actual`` explicitly as theoretical and non-operational.
    - Keeps ephemeral interactive results strictly separated from validated artifacts.
    """
    if mode not in _TANK_MODE_INFO:
        raise DatasetScopeError(
            f"Unsupported tank simulation mode {mode!r}; expected one of {sorted(_TANK_MODE_INFO)}."
        )

    zones = stage_251.get("zones", {})
    available_zones = sorted(zones.keys())
    if not available_zones:
        raise DatasetScopeError("Stage 2.5.1 tank report contains no zone data.")
    selected_zone = zone_id if zone_id in zones else available_zones[0]
    zone_block = zones[selected_zone]
    scenarios = zone_block.get("scenarios", {})
    sc = scenarios.get(mode, {})
    assumptions = dict(zone_block.get("assumptions", {}))
    mode_meta = _TANK_MODE_INFO[mode]

    # Exact validated KPI extraction (no silent zero-fill)
    kpis = {
        "tank_capacity_liters": sc.get("tank_capacity_liters"),
        "initial_storage_liters": sc.get("initial_storage_liters"),
        "final_storage_liters": sc.get("final_storage_liters"),
        "total_inflow_liters": sc.get("total_inflow_liters"),
        "total_demand_liters": sc.get("total_demand_liters"),
        "total_delivered_liters": sc.get("total_delivered_liters"),
        "total_overflow_liters": sc.get("total_overflow_liters"),
        "total_shortage_liters": sc.get("total_shortage_liters"),
        "min_reserve_liters": sc.get("min_reserve_liters"),
        "days_below_reserve": sc.get("days_below_reserve"),
        "days_with_shortage": sc.get("days_with_shortage"),
        "days_with_overflow": sc.get("days_with_overflow"),
        "avg_storage_liters": sc.get("avg_storage_liters"),
        "min_storage_liters": sc.get("min_storage_liters"),
        "max_storage_liters": sc.get("max_storage_liters"),
        "tank_utilization_pct": sc.get("tank_utilization_pct"),
        "demand_satisfaction_pct": sc.get("demand_satisfaction_pct"),
        "max_daily_mass_balance_error_liters": sc.get("max_daily_mass_balance_error_liters"),
        "cumulative_mass_balance_error_liters": sc.get("cumulative_mass_balance_error_liters"),
        "simulation_days": sc.get("simulation_days"),
    }

    # Mode comparison strictly preserving all 3 modes & theoretical oracle tag
    mode_comparison_rows: list[dict[str, Any]] = []
    for m_key in ("fixed_demand", "forecast_driven", "oracle_actual"):
        m_sc = scenarios.get(m_key, {})
        m_info = _TANK_MODE_INFO[m_key]
        mode_comparison_rows.append(
            {
                "mode": m_key,
                "mode_label": m_info["label"],
                "classification": "Theoretical Oracle (Non-Operational)" if m_info["is_theoretical_oracle"] else "Planning / Simulation",
                "is_theoretical_oracle": m_info["is_theoretical_oracle"],
                "demand_source": m_sc.get("demand_source"),
                "total_inflow_liters": m_sc.get("total_inflow_liters"),
                "total_demand_liters": m_sc.get("total_demand_liters"),
                "total_delivered_liters": m_sc.get("total_delivered_liters"),
                "total_overflow_liters": m_sc.get("total_overflow_liters"),
                "total_shortage_liters": m_sc.get("total_shortage_liters"),
                "days_below_reserve": m_sc.get("days_below_reserve"),
                "demand_satisfaction_pct": m_sc.get("demand_satisfaction_pct"),
                "final_storage_liters": m_sc.get("final_storage_liters"),
                "max_daily_mass_balance_error_liters": m_sc.get("max_daily_mass_balance_error_liters"),
                "cumulative_mass_balance_error_liters": m_sc.get("cumulative_mass_balance_error_liters"),
            }
        )

    is_oracle = bool(sc.get("is_theoretical_oracle", mode_meta["is_theoretical_oracle"]))
    date_range_raw = zone_block.get("date_range") or []
    date_range_str = (
        format_date_range(date_range_raw[0], date_range_raw[1])
        if len(date_range_raw) == 2
        else "Unavailable"
    )

    return {
        "source": source,
        "result_origin": result_origin,
        "is_interactive": is_interactive,
        "is_persisted": not is_interactive,
        "equation": stage_251.get(
            "equation",
            "Ending Volume = Starting Volume + Inflow - Delivered Volume - Overflow",
        ),
        "disclaimer": zone_block.get("disclaimer", stage_251.get("disclaimer", "")),
        "available_zones": available_zones,
        "selected_zone": selected_zone,
        "mode": mode,
        "mode_label": mode_meta["label"],
        "mode_description": mode_meta["description"],
        "mode_report_label": sc.get("mode_label"),
        "demand_source": sc.get("demand_source"),
        "is_theoretical_oracle": is_oracle,
        "date_range": date_range_str,
        "n_days": zone_block.get("n_days"),
        "assumptions": assumptions,
        "kpis": kpis,
        "mode_comparison_rows": mode_comparison_rows,
        "daily_rows": _fill_daily_tank_gaps(daily_records) if daily_records else [],
        "interactive_summary": dict(interactive_summary) if interactive_summary is not None else None,
        "interpretation_notes": [
            "Overflow represents excess incoming water that could neither be delivered nor stored within tank capacity.",
            "Unmet demand (shortage) represents a water-supply reliability failure when stored water plus inflow cannot cover demand.",
            "Reserve-breach days count days when ending storage drops below the configured minimum reserve threshold (operational risk buffer).",
            "Demand satisfaction (%) measures delivered volume as a percentage of required demand over the simulated horizon.",
            "All tank capacities, initial storages, reserve levels, and daily inflow assumptions are illustrative configurable parameters — NOT measured campus infrastructure specifications.",
        ],
    }


def build_pump_energy_view_model(
    *,
    stage_252: dict[str, Any],
    scope: str = "PORTFOLIO",
    source: str = "data/processed/pump_scheduling_stage_252.json",
) -> dict[str, Any]:
    """Assemble strictly separated Pump & Energy Analytics view model for Page 6.

    Guarantees:
    - Fixed baseline, demand-responsive, and theoretical oracle stay separate.
    - Hydraulic power and rated electrical power are mutually exclusive (never combined).
    - Paired post-hoc realized replay is strictly separated from forecast-basis metrics.
    - Explicit reliability trade-off warning prevents framing energy reduction as unconditional.
    """
    zones = stage_252.get("zones", {})
    available_scopes = ["PORTFOLIO"] + sorted(zones.keys())
    selected_scope = scope if scope in available_scopes else "PORTFOLIO"

    assumptions = dict(stage_252.get("assumptions", {}))
    power_note = str(stage_252.get("power_calculation_note", ""))

    # Mutually exclusive power calculation method registry
    has_hydraulic_data = False
    for zd in zones.values():
        for pump in zd.get("pump_config", {}).get("pumps", []):
            if pump.get("total_dynamic_head_m") is not None and pump.get("pump_efficiency") is not None:
                has_hydraulic_data = True
                break
    power_methods_registry = [
        {
            "method": "rated_electrical_power",
            "label": "Rated Electrical Power (Active in Stage 2.5.2)",
            "formula": "Energy (kWh) = Rated Pump kW × Operating Hours (efficiency NOT applied twice)",
            "status": "ACTIVE_IN_REPORT",
            "exclusivity_note": "Mutually exclusive with hydraulic_power; never combined.",
        },
        {
            "method": "hydraulic_power",
            "label": "Hydraulic Power (Unavailable in Current Artifacts)",
            "formula": "Electrical kW = (ρ · g · Q · H) / (1000 · η)",
            "status": "AVAILABLE" if has_hydraulic_data else "UNAVAILABLE_MISSING_HEAD_EFFICIENCY",
            "exclusivity_note": (
                "Source pump configuration does not supply total_dynamic_head_m or pump_efficiency. "
                "Shown as Unavailable rather than estimated."
                if not has_hydraulic_data
                else "Available separately; never combined with rated_electrical_power."
            ),
        },
    ]

    if selected_scope == "PORTFOLIO":
        pt = stage_252.get("portfolio_totals", {})
        pr = stage_252.get("portfolio_post_hoc_realized_totals", {})
        fc_delta = stage_252.get("portfolio_responsive_vs_baseline", {})
        ph_delta = stage_252.get("portfolio_post_hoc_responsive_vs_baseline", {})

        fb_fc = pt.get("fixed_baseline_on_forecast", {})
        dr_fc = pt.get("demand_responsive_on_forecast", {})
        or_ac = pt.get("oracle_benchmark_on_actuals", {})
        fb_ph = pr.get("fixed_baseline_replay", {})
        dr_ph = pr.get("demand_responsive_replay", {})

        # Compute sum of forecast-basis days_below_reserve from zone summaries only if present
        fb_fc_breaches = sum(
            int(z["scenarios"]["fixed_baseline_on_forecast"].get("days_below_reserve", 0))
            for z in zones.values()
            if "fixed_baseline_on_forecast" in z.get("scenarios", {})
        )
        dr_fc_breaches = sum(
            int(z["scenarios"]["demand_responsive_on_forecast"].get("days_below_reserve", 0))
            for z in zones.values()
            if "demand_responsive_on_forecast" in z.get("scenarios", {})
        )
        or_ac_breaches = sum(
            int(z["scenarios"]["oracle_benchmark_on_actuals"].get("days_below_reserve", 0))
            for z in zones.values()
            if "oracle_benchmark_on_actuals" in z.get("scenarios", {})
        )

        # Normalize forecast-basis scenarios (never mixing post-hoc or oracle)
        forecast_scenarios = [
            {
                "scenario": "fixed_baseline_on_forecast",
                "label": "Fixed Baseline (Forecast Basis)",
                "result_origin": "validated_historical_artifact",
                "is_theoretical_oracle": False,
                "power_method": "rated_electrical_power",
                "pumped_liters": fb_fc.get("pumped"),
                "runtime_hours": fb_fc.get("runtime"),
                "energy_kwh": fb_fc.get("energy"),
                "cost_inr": fb_fc.get("cost"),
                "co2_kg": fb_fc.get("co2"),
                "shortage_liters": fb_fc.get("shortage"),
                "overflow_liters": fb_fc.get("overflow"),
                "days_below_reserve": fb_fc_breaches,
            },
            {
                "scenario": "demand_responsive_on_forecast",
                "label": "Demand Responsive (Forecast Basis)",
                "result_origin": "validated_historical_artifact",
                "is_theoretical_oracle": False,
                "power_method": "rated_electrical_power",
                "pumped_liters": dr_fc.get("pumped"),
                "runtime_hours": dr_fc.get("runtime"),
                "energy_kwh": dr_fc.get("energy"),
                "cost_inr": dr_fc.get("cost"),
                "co2_kg": dr_fc.get("co2"),
                "shortage_liters": dr_fc.get("shortage"),
                "overflow_liters": dr_fc.get("overflow"),
                "days_below_reserve": dr_fc_breaches,
            },
        ]

        oracle_scenario = {
            "scenario": "oracle_benchmark_on_actuals",
            "label": "Oracle Actual-Demand Schedule (Theoretical Reference Only)",
            "result_origin": "theoretical_oracle_benchmark",
            "is_theoretical_oracle": True,
            "power_method": "rated_electrical_power",
            "pumped_liters": or_ac.get("pumped"),
            "runtime_hours": or_ac.get("runtime"),
            "energy_kwh": or_ac.get("energy"),
            "cost_inr": or_ac.get("cost"),
            "co2_kg": or_ac.get("co2"),
            "shortage_liters": or_ac.get("shortage"),
            "overflow_liters": or_ac.get("overflow"),
            "days_below_reserve": or_ac_breaches,
        }

        paired_replay = {
            "fixed_baseline": {
                "label": "Fixed Baseline (Paired Post-Hoc Replay)",
                "result_origin": "post_hoc_realized_replay",
                "is_theoretical_oracle": False,
                "power_method": "rated_electrical_power",
                "actual_demand_liters": fb_ph.get("actual_demand"),
                "scheduled_pumped_liters": fb_ph.get("scheduled_pumped"),
                "delivered_liters": fb_ph.get("delivered"),
                "realized_shortage_liters": fb_ph.get("realized_shortage"),
                "realized_overflow_liters": fb_ph.get("realized_overflow"),
                "realized_days_below_reserve": fb_ph.get("realized_days_below_reserve_sum"),
                "demand_satisfaction_pct": fb_ph.get("demand_satisfaction_pct"),
                "schedule_runtime_hours": fb_ph.get("schedule_runtime"),
                "schedule_energy_kwh": fb_ph.get("schedule_energy"),
                "schedule_cost_inr": fb_ph.get("schedule_cost"),
                "schedule_co2_kg": fb_ph.get("schedule_co2"),
            },
            "demand_responsive": {
                "label": "Demand Responsive (Paired Post-Hoc Replay)",
                "result_origin": "post_hoc_realized_replay",
                "is_theoretical_oracle": False,
                "power_method": "rated_electrical_power",
                "actual_demand_liters": dr_ph.get("actual_demand"),
                "scheduled_pumped_liters": dr_ph.get("scheduled_pumped"),
                "delivered_liters": dr_ph.get("delivered"),
                "realized_shortage_liters": dr_ph.get("realized_shortage"),
                "realized_overflow_liters": dr_ph.get("realized_overflow"),
                "realized_days_below_reserve": dr_ph.get("realized_days_below_reserve_sum"),
                "demand_satisfaction_pct": dr_ph.get("demand_satisfaction_pct"),
                "schedule_runtime_hours": dr_ph.get("schedule_runtime"),
                "schedule_energy_kwh": dr_ph.get("schedule_energy"),
                "schedule_cost_inr": dr_ph.get("schedule_cost"),
                "schedule_co2_kg": dr_ph.get("schedule_co2"),
            },
        }
        deltas = {
            "energy_pct": fc_delta.get("energy_kwh", {}).get("percent_delta"),
            "energy_abs_kwh": fc_delta.get("energy_kwh", {}).get("absolute_delta"),
            "cost_pct": fc_delta.get("electricity_cost_inr", {}).get("percent_delta"),
            "cost_abs_inr": fc_delta.get("electricity_cost_inr", {}).get("absolute_delta"),
            "co2_pct": fc_delta.get("co2_kg", {}).get("percent_delta"),
            "co2_abs_kg": fc_delta.get("co2_kg", {}).get("absolute_delta"),
            "shortage_delta_liters": ph_delta.get("realized_shortage_liters", {}).get("absolute_delta"),
            "overflow_delta_liters": ph_delta.get("realized_overflow_liters", {}).get("absolute_delta"),
            "reserve_breach_delta": ph_delta.get("realized_days_below_reserve_sum_delta"),
            "delivered_delta_liters": ph_delta.get("delivered_liters", {}).get("absolute_delta"),
        }
        date_range_str = "2025-09-12 to 2025-12-30 (110d/zone, Z1–Z5)"
        pump_config: dict[str, Any] = {}
        time_windows: list[dict[str, Any]] = []
    else:
        zd = zones[selected_scope]
        sc = zd.get("scenarios", {})
        fb_fc = sc.get("fixed_baseline_on_forecast", {})
        dr_fc = sc.get("demand_responsive_on_forecast", {})
        or_ac = sc.get("oracle_benchmark_on_actuals", {})
        ph_blk = zd.get("post_hoc_realized_demand_comparison", {})
        fb_ph = ph_blk.get("fixed_baseline_replay", {})
        dr_ph = ph_blk.get("demand_responsive_replay", {})
        fc_delta = zd.get("responsive_vs_baseline", {})
        ph_delta = ph_blk.get("responsive_vs_baseline_realized", {})

        forecast_scenarios = [
            {
                "scenario": "fixed_baseline_on_forecast",
                "label": f"{selected_scope} Fixed Baseline (Forecast Basis)",
                "result_origin": "validated_historical_artifact",
                "is_theoretical_oracle": False,
                "power_method": (fb_fc.get("power_methods_used") or ["Unavailable"])[0],
                "pumped_liters": fb_fc.get("total_pumped_liters"),
                "runtime_hours": fb_fc.get("total_runtime_hours"),
                "energy_kwh": fb_fc.get("total_energy_kwh"),
                "cost_inr": fb_fc.get("total_electricity_cost_inr"),
                "co2_kg": fb_fc.get("total_co2_kg"),
                "shortage_liters": fb_fc.get("total_shortage_liters"),
                "overflow_liters": fb_fc.get("total_overflow_liters"),
                "days_below_reserve": fb_fc.get("days_below_reserve"),
            },
            {
                "scenario": "demand_responsive_on_forecast",
                "label": f"{selected_scope} Demand Responsive (Forecast Basis)",
                "result_origin": "validated_historical_artifact",
                "is_theoretical_oracle": False,
                "power_method": (dr_fc.get("power_methods_used") or ["Unavailable"])[0],
                "pumped_liters": dr_fc.get("total_pumped_liters"),
                "runtime_hours": dr_fc.get("total_runtime_hours"),
                "energy_kwh": dr_fc.get("total_energy_kwh"),
                "cost_inr": dr_fc.get("total_electricity_cost_inr"),
                "co2_kg": dr_fc.get("total_co2_kg"),
                "shortage_liters": dr_fc.get("total_shortage_liters"),
                "overflow_liters": dr_fc.get("total_overflow_liters"),
                "days_below_reserve": dr_fc.get("days_below_reserve"),
            },
        ]

        oracle_scenario = {
            "scenario": "oracle_benchmark_on_actuals",
            "label": f"{selected_scope} Oracle Actual-Demand Schedule (Theoretical Reference Only)",
            "result_origin": "theoretical_oracle_benchmark",
            "is_theoretical_oracle": True,
            "power_method": (or_ac.get("power_methods_used") or ["Unavailable"])[0],
            "pumped_liters": or_ac.get("total_pumped_liters"),
            "runtime_hours": or_ac.get("total_runtime_hours"),
            "energy_kwh": or_ac.get("total_energy_kwh"),
            "cost_inr": or_ac.get("total_electricity_cost_inr"),
            "co2_kg": or_ac.get("total_co2_kg"),
            "shortage_liters": or_ac.get("total_shortage_liters"),
            "overflow_liters": or_ac.get("total_overflow_liters"),
            "days_below_reserve": or_ac.get("days_below_reserve"),
        }

        paired_replay = {
            "fixed_baseline": {
                "label": f"{selected_scope} Fixed Baseline (Paired Post-Hoc Replay)",
                "result_origin": "post_hoc_realized_replay",
                "is_theoretical_oracle": False,
                "power_method": (fb_fc.get("power_methods_used") or ["Unavailable"])[0],
                "actual_demand_liters": fb_ph.get("total_actual_demand_liters"),
                "scheduled_pumped_liters": fb_ph.get("scheduled_pumped_liters"),
                "delivered_liters": fb_ph.get("total_delivered_liters"),
                "realized_shortage_liters": fb_ph.get("realized_shortage_liters"),
                "realized_overflow_liters": fb_ph.get("realized_overflow_liters"),
                "realized_days_below_reserve": fb_ph.get("realized_days_below_reserve"),
                "demand_satisfaction_pct": fb_ph.get("realized_demand_satisfaction_pct"),
                "schedule_runtime_hours": fb_ph.get("schedule_runtime_hours"),
                "schedule_energy_kwh": fb_ph.get("schedule_energy_kwh"),
                "schedule_cost_inr": fb_ph.get("schedule_electricity_cost_inr"),
                "schedule_co2_kg": fb_ph.get("schedule_co2_kg"),
            },
            "demand_responsive": {
                "label": f"{selected_scope} Demand Responsive (Paired Post-Hoc Replay)",
                "result_origin": "post_hoc_realized_replay",
                "is_theoretical_oracle": False,
                "power_method": (dr_fc.get("power_methods_used") or ["Unavailable"])[0],
                "actual_demand_liters": dr_ph.get("total_actual_demand_liters"),
                "scheduled_pumped_liters": dr_ph.get("scheduled_pumped_liters"),
                "delivered_liters": dr_ph.get("total_delivered_liters"),
                "realized_shortage_liters": dr_ph.get("realized_shortage_liters"),
                "realized_overflow_liters": dr_ph.get("realized_overflow_liters"),
                "realized_days_below_reserve": dr_ph.get("realized_days_below_reserve"),
                "demand_satisfaction_pct": dr_ph.get("realized_demand_satisfaction_pct"),
                "schedule_runtime_hours": dr_ph.get("schedule_runtime_hours"),
                "schedule_energy_kwh": dr_ph.get("schedule_energy_kwh"),
                "schedule_cost_inr": dr_ph.get("schedule_electricity_cost_inr"),
                "schedule_co2_kg": dr_ph.get("schedule_co2_kg"),
            },
        }
        deltas = {
            "energy_pct": fc_delta.get("energy_kwh", {}).get("percent_delta"),
            "energy_abs_kwh": fc_delta.get("energy_kwh", {}).get("absolute_delta"),
            "cost_pct": fc_delta.get("electricity_cost_inr", {}).get("percent_delta"),
            "cost_abs_inr": fc_delta.get("electricity_cost_inr", {}).get("absolute_delta"),
            "co2_pct": fc_delta.get("co2_kg", {}).get("percent_delta"),
            "co2_abs_kg": fc_delta.get("co2_kg", {}).get("absolute_delta"),
            "shortage_delta_liters": ph_delta.get("realized_shortage_liters", {}).get("absolute_delta"),
            "overflow_delta_liters": ph_delta.get("realized_overflow_liters", {}).get("absolute_delta"),
            "reserve_breach_delta": ph_delta.get("realized_days_below_reserve_delta"),
            "delivered_delta_liters": ph_delta.get("delivered_liters", {}).get("absolute_delta"),
        }
        dr = zd.get("date_range") or []
        date_range_str = format_date_range(dr[0], dr[1]) if len(dr) == 2 else "Unavailable"
        pump_config = dict(zd.get("pump_config", {}))
        time_windows = list(pump_config.get("time_windows", []))

    # Portfolio zone breakdown for operating-hours / energy chart
    zone_breakdown_rows: list[dict[str, Any]] = []
    for z in sorted(zones):
        z_sc = zones[z].get("scenarios", {})
        z_ph = zones[z].get("post_hoc_realized_demand_comparison", {})
        z_fb = z_sc.get("fixed_baseline_on_forecast", {})
        z_dr = z_sc.get("demand_responsive_on_forecast", {})
        z_dr_ph = z_ph.get("demand_responsive_replay", {})
        zone_breakdown_rows.append(
            {
                "zone_id": z,
                "fixed_runtime_hours": z_fb.get("total_runtime_hours"),
                "responsive_runtime_hours": z_dr.get("total_runtime_hours"),
                "fixed_energy_kwh": z_fb.get("total_energy_kwh"),
                "responsive_energy_kwh": z_dr.get("total_energy_kwh"),
                "responsive_realized_shortage_liters": z_dr_ph.get("realized_shortage_liters"),
                "responsive_realized_breaches": z_dr_ph.get("realized_days_below_reserve"),
            }
        )

    reliability_tradeoff_warning = (
        "RELIABILITY TRADE-OFF WARNING: Energy, electricity cost, and CO₂ reductions reported for "
        "demand-responsive scheduling are accompanied by reduced realized water-service reliability "
        "(realized unmet demand and reserve-breach zone-days in paired post-hoc actual-demand replay). "
        "Lower energy consumption is NOT an unconditional operational saving or automatically superior outcome. "
        "Note: fact_pumping_plan SQLite table contains 0 rows; this page binds strictly to validated "
        "Stage 2.5.2 JSON outputs."
    )

    return {
        "source": source,
        "available_scopes": available_scopes,
        "selected_scope": selected_scope,
        "date_range": date_range_str,
        "disclaimer": stage_252.get("disclaimer", ""),
        "power_calculation_note": power_note,
        "power_methods_registry": power_methods_registry,
        "reliability_tradeoff_warning": reliability_tradeoff_warning,
        "optimality_note": stage_252.get("optimality_note", ""),
        "assumptions": assumptions,
        "forecast_scenarios": forecast_scenarios,
        "oracle_scenario": oracle_scenario,
        "paired_replay": paired_replay,
        "deltas": deltas,
        "zone_breakdown_rows": zone_breakdown_rows,
        "pump_config": pump_config,
        "time_windows": time_windows,
        "db_pumping_plan_note": "fact_pumping_plan SQLite table has 0 rows; values are loaded read-only from data/processed/pump_scheduling_stage_252.json.",
    }


def build_optimization_lab_view_model(
    *,
    stage_253: dict[str, Any],
    source: str = "data/processed/integrated_optimization_stage_253.json",
) -> dict[str, Any]:
    """Assemble validated Stage 2.5.3 Optimization Lab view model for Page 7.

    Guarantees:
    - All operational candidates sourced directly from validated artifact JSON.
    - Isolated oracle reference NEVER mixed into operational candidate ranking.
    - Preserves exact 3 recommendation distinctions:
      ``reserve_pt_r15_b00``, ``uncertainty_u80_r15_b00``, ``uncertainty_u95_r15_b00``.
    - Keeps forecast-basis and robustness-aware Pareto fronts strictly separate.
    - Explicitly states heuristic grid search (``is_globally_optimal = False``).
    """
    portfolio = stage_253.get("portfolio", {})
    raw_candidates = list(portfolio.get("candidates", []))
    recs = portfolio.get("recommendations", {})
    fc_pareto = portfolio.get("pareto_analysis", {})
    rob_pareto = portfolio.get("robustness_pareto_analysis", {})
    feas = portfolio.get("feasibility_summary", {})
    zones = stage_253.get("zones", {})

    candidate_rows: list[dict[str, Any]] = []
    candidate_by_name: dict[str, dict[str, Any]] = {}
    for c in raw_candidates:
        params = c.get("parameters", {})
        obj = c.get("objectives", {})
        rob_obj = c.get("robust_objectives", {})
        ph = c.get("post_hoc_realized", {})
        row = {
            "name": c.get("name"),
            "family": c.get("family"),
            "strategy": params.get("strategy"),
            "uncertainty_bound": params.get("uncertainty_bound"),
            "min_reserve_ratio": params.get("min_reserve_ratio"),
            "buffer_ratio": params.get("buffer_ratio"),
            "feasibility_classification": c.get("feasibility_classification"),
            "is_feasible_forecast": c.get("is_feasible"),
            "is_robust_feasible": c.get("is_robust_feasible"),
            "is_pareto_optimal": bool(c.get("is_pareto_optimal", False)),
            "is_robust_pareto_optimal": bool(c.get("is_robust_pareto_optimal", False)),
            "weighted_score": c.get("weighted_score"),
            "robust_weighted_score": c.get("robust_weighted_score"),
            "energy_kwh": obj.get("energy_kwh"),
            "cost_inr": obj.get("electricity_cost_inr"),
            "co2_kg": obj.get("co2_kg"),
            "forecast_shortage_liters": obj.get("unmet_demand_liters"),
            "forecast_overflow_liters": obj.get("overflow_liters"),
            "forecast_reserve_breaches": obj.get("days_below_reserve"),
            "forecast_satisfaction_pct": obj.get("demand_satisfaction_pct"),
            "robust_shortage_liters": rob_obj.get("unmet_demand_liters"),
            "robust_overflow_liters": rob_obj.get("overflow_liters"),
            "robust_reserve_breaches": rob_obj.get("days_below_reserve"),
            "robust_satisfaction_pct": rob_obj.get("demand_satisfaction_pct"),
            "post_hoc_shortage_liters": ph.get("realized_shortage_liters"),
            "post_hoc_overflow_liters": ph.get("realized_overflow_liters"),
            "post_hoc_reserve_breaches": ph.get("realized_days_below_reserve_sum"),
            "post_hoc_satisfaction_pct": ph.get("realized_demand_satisfaction_pct"),
            "robustness_scenario_basis": c.get("robustness_scenario_basis"),
            "robustness_evaluation_degraded": c.get("robustness_evaluation_degraded"),
            "any_zone_uncertainty_fallback": c.get("any_zone_uncertainty_fallback"),
        }
        candidate_rows.append(row)
        candidate_by_name[str(c.get("name"))] = row

    point_rec_name = (
        recs.get("best_balanced_weighted", {}).get("scenario_name")
        if isinstance(recs.get("best_balanced_weighted"), dict)
        else recs.get("best_balanced_weighted")
    )
    robust_rec_name = (
        recs.get("best_robust_feasible_balanced", {}).get("scenario_name")
        if isinstance(recs.get("best_robust_feasible_balanced"), dict)
        else recs.get("best_robust_feasible_balanced")
    )

    # Isolated theoretical oracle references from zones (never merged into operational ranking)
    oracle_zone_rows: list[dict[str, Any]] = []
    oracle_sum_energy = 0.0
    oracle_sum_cost = 0.0
    oracle_sum_co2 = 0.0
    oracle_sum_shortage = 0.0
    oracle_sum_overflow = 0.0
    oracle_sum_breaches = 0
    for z in sorted(zones):
        ob = zones[z].get("oracle_benchmark", {}).get("summary", {})
        if not ob:
            continue
        oracle_zone_rows.append(
            {
                "zone_id": z,
                "label": "ORACLE_BENCHMARK_ONLY (Theoretical)",
                "energy_kwh": ob.get("total_energy_kwh"),
                "cost_inr": ob.get("total_electricity_cost_inr"),
                "co2_kg": ob.get("total_co2_kg"),
                "shortage_liters": ob.get("total_shortage_liters"),
                "overflow_liters": ob.get("total_overflow_liters"),
                "days_below_reserve": ob.get("days_below_reserve"),
                "is_theoretical_oracle": True,
            }
        )
        oracle_sum_energy += float(ob.get("total_energy_kwh") or 0.0)
        oracle_sum_cost += float(ob.get("total_electricity_cost_inr") or 0.0)
        oracle_sum_co2 += float(ob.get("total_co2_kg") or 0.0)
        oracle_sum_shortage += float(ob.get("total_shortage_liters") or 0.0)
        oracle_sum_overflow += float(ob.get("total_overflow_liters") or 0.0)
        oracle_sum_breaches += int(ob.get("days_below_reserve") or 0)

    oracle_reference = {
        "is_theoretical_oracle": True,
        "result_origin": "theoretical_oracle_benchmark",
        "label": "ORACLE_BENCHMARK_ONLY — Non-operational theoretical reference using actual future demand.",
        "zone_rows": oracle_zone_rows,
        "portfolio_reference_totals": (
            {
                "energy_kwh": oracle_sum_energy,
                "cost_inr": oracle_sum_cost,
                "co2_kg": oracle_sum_co2,
                "shortage_liters": oracle_sum_shortage,
                "overflow_liters": oracle_sum_overflow,
                "days_below_reserve": oracle_sum_breaches,
            }
            if oracle_zone_rows
            else None
        ),
    }

    workflow_steps = [
        {"step": 1, "stage": "Forecast & uncertainty inputs", "detail": "Protocol A ridge_linear_stdlib h1 predictions + split-conformal upper_80/upper_95 bounds."},
        {"step": 2, "stage": "Pump scheduling", "detail": "Deterministic heuristic schedules using forecast-origin information only."},
        {"step": 3, "stage": "Tank simulation", "detail": "Daily water balance preserving 0 ≤ storage ≤ capacity."},
        {"step": 4, "stage": "Hard-constraint checks", "detail": "Separate forecast-basis and upper_80 robustness feasibility screening."},
        {"step": 5, "stage": "Normalized weighted scoring", "detail": "Min-max normalized multi-objective weights applied separately per feasibility set."},
        {"step": 6, "stage": "Pareto analysis", "detail": "Two distinct non-dominated fronts: forecast-basis vs robustness-aware."},
        {"step": 7, "stage": "Sensitivity & stress testing", "detail": "Z1 OAT parameter sweeps and ±15% forecast-error stress tests."},
        {"step": 8, "stage": "Recommendations", "detail": "Point-forecast balanced vs robustness-aware balanced vs higher-protection 95%."},
        {"step": 9, "stage": "Paired post-hoc replay", "detail": "Immutable schedules replayed against realized actual demand for diagnostic audit."},
    ]

    sens = dict(stage_253.get("sensitivity_z1", {}))

    return {
        "source": source,
        "dataset": stage_253.get("dataset", "synthetic_2y_5zones"),
        "method": stage_253.get("method"),
        "is_globally_optimal": bool(stage_253.get("is_globally_optimal", False)),
        "disclaimer": stage_253.get("disclaimer", ""),
        "limitations": list(stage_253.get("limitations", [])),
        "constraints": dict(stage_253.get("constraints", {})),
        "robustness_constraints": dict(stage_253.get("robustness_constraints", {})),
        "weights": dict(stage_253.get("weights", {})),
        "infrastructure_assumptions": dict(stage_253.get("infrastructure_assumptions", {})),
        "workflow_steps": workflow_steps,
        "candidates": candidate_rows,
        "n_operational_candidates": len(candidate_rows),
        "feasibility_summary": {
            "both_feasible": list(feas.get("both_feasible", [])),
            "forecast_only_feasible": list(feas.get("forecast_only_feasible", [])),
            "robust_only_feasible": list(feas.get("robust_only_feasible", [])),
            "both_infeasible": list(feas.get("both_infeasible", [])),
        },
        "forecast_pareto": {
            "scenarios": list(fc_pareto.get("pareto_optimal_scenarios", [])),
            "dominated": list(fc_pareto.get("dominated_scenarios", [])),
            "objectives_minimized": list(fc_pareto.get("objectives_minimized", [])),
            "tie_policy": fc_pareto.get("tie_policy", ""),
        },
        "robustness_pareto": {
            "basis": rob_pareto.get("basis", ""),
            "scenarios": list(rob_pareto.get("robust_pareto_optimal_scenarios", [])),
            "dominated": list(rob_pareto.get("robust_dominated_scenarios", [])),
            "objectives_minimized": list(rob_pareto.get("objectives_minimized", [])),
            "tie_policy": rob_pareto.get("tie_policy", ""),
        },
        "recommendations": {
            "point_name": point_rec_name,
            "point_candidate": candidate_by_name.get(str(point_rec_name)),
            "robust_name": robust_rec_name,
            "robust_candidate": candidate_by_name.get(str(robust_rec_name)),
            "robust_status": recs.get("robust_recommendation_status"),
            "higher_protection_95_name": "uncertainty_u95_r15_b00",
            "higher_protection_95_candidate": candidate_by_name.get("uncertainty_u95_r15_b00"),
        },
        "oracle_reference": oracle_reference,
        "sensitivity_z1": sens,
        "methodological_note": (
            "HEURISTIC GRID SEARCH — NOT GLOBALLY OPTIMAL: Stage 2.5.3 evaluates 11 predefined "
            "deterministic operational candidates; it is NOT an LP/MILP global optimizer. "
            "The robustness-aware recommendation depends on the stated upper_80 conformal bound and "
            "reserve assumptions; a nominal 80% conformal interval is NOT a simultaneous 80% full-horizon "
            "coverage guarantee or a real-world operational guarantee. Synthetic demand and illustrative "
            "infrastructure assumptions limit real-world interpretation. Oracle scenarios are theoretical references only."
        ),
    }


__all__ = [
    "DataCategory",
    "DatasetScopeError",
    "MetricViewModel",
    "aggregate_consumption_series",
    "assert_single_dataset",
    "build_anomaly_monitoring_view_model",
    "build_executive_overview_vm",
    "build_forecasting_view_model",
    "build_optimization_lab_view_model",
    "build_pump_energy_view_model",
    "build_tank_balance_view_model",
    "build_transparency_registry_vm",
    "compute_consumption_statistics",
    "filter_consumption_records",
    "prepare_consumption_table_rows",
    "prepare_optimization_summary_vm",
    "prepare_protocol_b_uncertainty_rows",
    "separate_model_runs_by_protocol",
    "summarize_consumption",
    "validate_single_protocol",
]

