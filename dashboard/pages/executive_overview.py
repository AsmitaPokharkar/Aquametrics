"""Page 1 — Executive Overview (Stage 3.1 Phase 3A).

Displays strictly separated original baseline vs synthetic summaries,
forecast/anomaly status, and validated Stage 2.5 operational findings without
rerunning optimization or presenting synthetic metrics as live campus data.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.charts import build_bar_figure, build_line_figure, render_chart_or_empty
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import (
    build_capabilities_strip_html,
    render_notice,
    render_section_header,
)
from dashboard.components.tables import render_table
from dashboard.services.view_models import build_executive_overview_vm
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_co2_kg,
    format_currency_inr,
    format_energy_kwh,
    format_liters,
    format_number,
    format_percent,
)


def render(
    *,
    baseline_rows: list[dict[str, Any]],
    synthetic_rows: list[dict[str, Any]],
    benchmark_status: dict[str, Any],
    anomaly_report: dict[str, Any],
    stage_251: dict[str, Any],
    stage_252: dict[str, Any],
    stage_253: dict[str, Any],
) -> None:
    """Render Executive Overview using pre-loaded validated read-only artifacts."""
    vm = build_executive_overview_vm(
        baseline_rows=baseline_rows,
        synthetic_rows=synthetic_rows,
        benchmark_status=benchmark_status,
        anomaly_report=anomaly_report,
        stage_251=stage_251,
        stage_252=stage_252,
        stage_253=stage_253,
    )
    base = vm["baseline"]
    syn = vm["synthetic"]
    fstat = vm["forecast_status"]
    anom = vm["anomaly_summary"]
    tank = vm["tank_summary"]
    pump = vm["pump_summary"]
    opt = vm["optimization"]

    import streamlit as st  # type: ignore[import-not-found]

    st.markdown(build_capabilities_strip_html(), unsafe_allow_html=True)

    render_notice(
        (
            "Data & Execution Notice: Original baseline contains 100 days (Hostel A, 95 missing rainfall rows). "
            "The 2-year, 5-zone dataset is synthetic (formula-generated, not real campus meters). "
            "Optional ML models (sklearn, XGBoost, retrained LSTM, Isolation Forest) remain pending local execution. "
            "This dashboard is an analytical prototype, not a live monitoring system."
        ),
        variant="warning",
    )

    # 1. Synthetic expanded dataset KPIs (never combined with baseline!)
    render_section_header(
        "Expanded Synthetic Dataset Summary (Z1–Z5)",
        caption=f"Source: water_intelligence.db:fact_consumption | synthetic_2y_5zones | {syn['date_range']}",
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Total Synthetic Consumption",
                format_liters(syn["total_liters"], include_unit=False),
                unit="L",
                context=f"5 zones × {syn['valid_days']} days ({syn['date_range']})",
                provenance="synthetic_2y_5zones · SQLite",
                status_label="Synthetic",
                status_tone="info",
                accent="ocean",
            ),
            build_kpi_spec(
                "Avg Daily Campus Demand",
                format_liters(syn["mean_daily_liters"], include_unit=False),
                unit="L/day",
                context="Sum across Z1–Z5 per day (synthetic)",
                provenance="synthetic_2y_5zones · SQLite",
                status_label="Synthetic",
                status_tone="info",
                accent="teal",
            ),
            build_kpi_spec(
                "Zones Covered",
                format_number(len(syn["zones"])),
                unit="zones",
                context=", ".join(syn["zones"]) if syn["zones"] else UNAVAILABLE_LABEL,
                provenance="dim_zone · Read-only",
                status_label="Active",
                status_tone="nominal",
                accent="navy",
            ),
            build_kpi_spec(
                "Forecast Models Executed",
                f"{fstat['executed_count']} / {fstat['executed_count'] + fstat['pending_count']}",
                unit="models",
                context=f"{fstat['pending_count']} pending optional dependencies",
                provenance="benchmark_status.json",
                status_label="Partial",
                status_tone="warning",
                accent="amber",
            ),
        ],
        columns_per_row=4,
    )

    # 2. Separate original baseline & anomaly summary KPIs
    render_section_header(
        "Original Baseline & Anomaly Status",
        caption="Kept strictly separate from synthetic_2y_5zones totals.",
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Baseline Total (Hostel A)",
                format_liters(base["total_liters"], include_unit=False),
                unit="L",
                context=f"Original 100d notebook extract ({base['date_range']})",
                provenance="baseline_100d · Preserved",
                status_label="Baseline",
                status_tone="neutral",
                accent="navy",
            ),
            build_kpi_spec(
                "Baseline Avg Daily",
                format_liters(base["mean_daily_liters"], include_unit=False),
                unit="L/day",
                context=f"Z1 only | {base['missing_rainfall_rows']} missing rainfall rows",
                provenance="baseline_100d · Preserved",
                status_label="Baseline",
                status_tone="neutral",
                accent="ocean",
            ),
            build_kpi_spec(
                "Injected Anomalies (Total / Test)",
                (
                    f"{anom['total_injected_all_splits']} / {anom['test_injected_positives']}"
                    if anom["test_injected_positives"] is not None
                    else UNAVAILABLE_LABEL
                ),
                unit="events",
                context="Synthetic ground-truth labels (not detector inputs)",
                provenance="anomaly_detection_report.json",
                status_label="Ground Truth",
                status_tone="info",
                accent="crimson",
            ),
            build_kpi_spec(
                "Test Flagged (Regime Robust Z)",
                format_number(anom["regime_detector_flagged_test"]),
                unit="flags",
                context=(
                    f"TP={anom['regime_detector_tp_test']}, FP={anom['regime_detector_fp_test']} "
                    "on 550 test zone-days (statistical candidates)"
                ),
                provenance="anomaly_detection_report.json",
                status_label="Review",
                status_tone="warning",
                accent="amber",
            ),
        ],
        columns_per_row=4,
    )

    # 3. Consumption overview charts (balanced side-by-side layout on desktop)
    render_section_header(
        "Consumption Overview (Synthetic 2-Year Campus Dataset)",
        caption="Daily total sums all 5 zones; bar chart compares per-zone daily means.",
    )
    daily_series = vm["synthetic_daily_series"]
    col_trend, col_zones = st.columns([3, 2])
    with col_trend:
        line_fig = build_line_figure(
            "Campus Daily Total Water Demand — Z1–Z5 Combined",
            x_values=[row["period"] for row in daily_series],
            series={"Daily Total (Z1–Z5)": [row["total_liters"] for row in daily_series]},
            x_title="Date",
            y_title="Demand (L/day)",
            y_zero_base=False,
        )
        render_chart_or_empty(
            line_fig,
            caption=(
                "Source: synthetic_2y_5zones (2024-01-01 to 2025-12-30). Daily sum across all 5 zones; "
                "represents synthetic calendar/weather/occupancy dynamics, not actual campus metering."
            ),
        )
    with col_zones:
        zone_fig = build_bar_figure(
            "Mean Daily Demand by Zone (Synthetic)",
            categories=[z["label"] for z in syn["zone_means"]],
            series={"Mean Daily Demand": [z["mean_daily_liters"] for z in syn["zone_means"]]},
            x_title="Campus Zone",
            y_title="Mean Demand (L/day)",
            height=380,
        )
        render_chart_or_empty(
            zone_fig,
            caption="Source: synthetic_2y_5zones. Per-zone daily means (not combined campus totals).",
        )

    # 4. Operational insights from validated Stage 2.5 JSON outputs
    render_section_header(
        "Validated Stage 2.5 Operational Insights (Illustrative 110-Day Test Horizon)",
        caption="All pump, tank, tariff, and CO₂ values use assumed parameters; oracle results are theoretical only.",
    )
    ff = pump["fixed_forecast"]
    rf = pump["responsive_forecast"]
    fp = pump["fixed_post_hoc"]
    rp = pump["responsive_post_hoc"]
    ob = pump["oracle_benchmark"]

    pump_rows = [
        {
            "scenario": "Fixed Baseline (forecast-basis)",
            "origin": "Operational schedule",
            "energy_kwh": format_energy_kwh(ff.get("energy")),
            "cost_inr": format_currency_inr(ff.get("cost")),
            "co2_kg": format_co2_kg(ff.get("co2")),
            "shortage_l": format_liters(ff.get("shortage")),
            "overflow_l": format_liters(ff.get("overflow")),
            "days_below_reserve": UNAVAILABLE_LABEL,
        },
        {
            "scenario": "Demand-Responsive 10% (forecast-basis)",
            "origin": "Operational schedule",
            "energy_kwh": format_energy_kwh(rf.get("energy")),
            "cost_inr": format_currency_inr(rf.get("cost")),
            "co2_kg": format_co2_kg(rf.get("co2")),
            "shortage_l": format_liters(rf.get("shortage")),
            "overflow_l": format_liters(rf.get("overflow")),
            "days_below_reserve": UNAVAILABLE_LABEL,
        },
        {
            "scenario": "Fixed Baseline (post-hoc realized replay)",
            "origin": "Post-hoc audit only",
            "energy_kwh": format_energy_kwh(fp.get("schedule_energy")),
            "cost_inr": format_currency_inr(fp.get("schedule_cost")),
            "co2_kg": format_co2_kg(fp.get("schedule_co2")),
            "shortage_l": format_liters(fp.get("realized_shortage")),
            "overflow_l": format_liters(fp.get("realized_overflow")),
            "days_below_reserve": format_number(fp.get("realized_days_below_reserve_sum")),
        },
        {
            "scenario": "Demand-Responsive 10% (post-hoc realized replay)",
            "origin": "Post-hoc audit only",
            "energy_kwh": format_energy_kwh(rp.get("schedule_energy")),
            "cost_inr": format_currency_inr(rp.get("schedule_cost")),
            "co2_kg": format_co2_kg(rp.get("schedule_co2")),
            "shortage_l": format_liters(rp.get("realized_shortage")),
            "overflow_l": format_liters(rp.get("realized_overflow")),
            "days_below_reserve": format_number(rp.get("realized_days_below_reserve_sum")),
        },
        {
            "scenario": "Oracle Benchmark (actual future demand)",
            "origin": "Theoretical benchmark only",
            "energy_kwh": format_energy_kwh(ob.get("energy")),
            "cost_inr": format_currency_inr(ob.get("cost")),
            "co2_kg": format_co2_kg(ob.get("co2")),
            "shortage_l": format_liters(ob.get("shortage")),
            "overflow_l": format_liters(ob.get("overflow")),
            "days_below_reserve": UNAVAILABLE_LABEL,
        },
    ]
    render_table(
        pump_rows,
        column_labels={
            "scenario": "Scenario",
            "origin": "Basis / Role",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
            "shortage_l": "Shortage (L)",
            "overflow_l": "Overflow (L)",
            "days_below_reserve": "Zone-Days < Reserve",
        },
        caption=(
            f"Stage 2.5.1 max daily mass-balance error across {tank['zone_count']} zones: "
            f"{format_liters(tank['max_mass_balance_error_liters'], decimals=6)}. "
            "Source: tank_water_balance_stage_251.json & pump_scheduling_stage_252.json."
        ),
    )

    energy_pct = format_percent(abs(pump["energy_delta_pct"])) if pump["energy_delta_pct"] is not None else UNAVAILABLE_LABEL
    render_notice(
        (
            f"Reliability Trade-Off: The demand-responsive schedule reduces planned energy by {energy_pct} "
            f"({format_energy_kwh(pump['energy_delta_kwh'])}), but this is NOT an unconditional operational saving. "
            f"In paired post-hoc replay against actual demand, it incurred "
            f"{format_liters(pump['post_hoc_shortage_delta_liters'])} of realized shortage and "
            f"{format_number(pump['post_hoc_days_below_reserve_delta'])} additional zone-days below the reserve floor "
            "relative to the fixed baseline."
        ),
        variant="warning",
    )

    # 5. Distinct Stage 2.5.3 optimization recommendations
    pt_cand = opt.get("point_candidate") or {}
    rb_cand = opt.get("robust_candidate") or {}
    pt_obj = pt_cand.get("objectives", {})
    rb_obj = rb_cand.get("objectives", {})
    pt_ph = pt_cand.get("post_hoc_realized", {})
    rb_ph = rb_cand.get("post_hoc_realized", {})

    render_kpi_row(
        [
            build_kpi_spec(
                "Point-Forecast Recommendation",
                opt["point_forecast_recommendation"].value,
                unit="",
                context=(
                    f"FC energy: {format_energy_kwh(pt_obj.get('energy_kwh'))} | "
                    f"Post-hoc shortage: {format_liters(pt_ph.get('realized_shortage_liters'))} "
                    f"({format_number(pt_ph.get('realized_days_below_reserve_sum'))} zone-days < reserve)"
                ),
                provenance="integrated_optimization_stage_253.json",
                status_label="Forecast-Only",
                status_tone="warning",
                accent="amber",
            ),
            build_kpi_spec(
                "Robustness-Aware Recommendation",
                opt["robust_balanced_recommendation"].value,
                unit="",
                context=(
                    f"FC energy: {format_energy_kwh(rb_obj.get('energy_kwh'))} | "
                    f"Post-hoc shortage: {format_liters(rb_ph.get('realized_shortage_liters'))} "
                    f"({format_number(rb_ph.get('realized_days_below_reserve_sum'))} zone-day < reserve) — "
                    "simulated, not a live guarantee"
                ),
                provenance="integrated_optimization_stage_253.json",
                status_label="Both Feasible",
                status_tone="nominal",
                accent="teal",
            ),
        ],
        columns_per_row=2,
    )
