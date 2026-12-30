"""Page 6 — Pump & Energy Analytics (Stage 3.1 Phase 3C).

Reads validated Stage 2.5.2 JSON outputs strictly read-only. Keeps forecast-basis
schedules, paired post-hoc actual-demand replay, and theoretical oracle results
strictly separated, and enforces mutual exclusivity between hydraulic-power and
rated-electrical-power methods.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.charts import build_bar_figure, render_chart_or_empty
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.services.view_models import build_pump_energy_view_model
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_co2_kg,
    format_currency_inr,
    format_energy_kwh,
    format_liters,
    format_number,
    format_percent,
)


def render(*, stage_252: dict[str, Any]) -> None:
    """Render Page 6 — Pump & Energy Analytics."""
    import streamlit as st  # type: ignore[import-not-found]

    available_scopes = ["PORTFOLIO"] + sorted(stage_252.get("zones", {}).keys())
    selected_scope = st.selectbox(
        "Analysis Scope",
        options=available_scopes,
        format_func=lambda s: "Portfolio Total (Z1–Z5)" if s == "PORTFOLIO" else f"Zone {s}",
        index=0,
        key="pe_scope",
    )

    vm = build_pump_energy_view_model(stage_252=stage_252, scope=selected_scope)

    # Persistent, NON-COLLAPSED reliability trade-off warning
    render_notice(vm["reliability_tradeoff_warning"], variant="warning")

    st.caption(
        f"Scope: {vm['selected_scope']} | Horizon: {vm['date_range']} | Source: {vm['source']} | "
        f"Power method active: rated_electrical_power"
    )

    # A. Mutually exclusive energy calculation methods
    render_section_header(
        "A. Energy Calculation Methods (Mutually Exclusive)",
        caption="Hydraulic and rated-electrical methods are NEVER combined or added together.",
    )
    render_table(
        vm["power_methods_registry"],
        column_labels={
            "method": "Method ID",
            "label": "Display Label",
            "formula": "Governing Formula",
            "status": "Artifact Status",
            "exclusivity_note": "Exclusivity / Data Note",
        },
        caption=vm["power_calculation_note"],
    )

    # B. Key Headline Trade-Off KPIs (deltas bound directly to validated Stage 2.5.2 JSON)
    d = vm["deltas"]
    ph_fb = vm["paired_replay"]["fixed_baseline"]
    ph_dr = vm["paired_replay"]["demand_responsive"]

    render_section_header(
        "B. Paired Post-Hoc Trade-Off Summary (Demand Responsive vs Fixed Baseline)",
        caption=(
            "Energy/cost/CO₂ belong to original forecast-basis schedules; delivered, shortage, "
            "overflow, and reserve-breach outcomes come from replaying those fixed inflows on actual demand."
        ),
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Energy Delta (Schedule)",
                format_percent(d["energy_pct"], decimals=2),
                context=f"{format_energy_kwh(d['energy_abs_kwh'])}",
                provenance="Forecast-basis schedule",
                status_label="Planned",
                status_tone="info",
                accent="ocean",
            ),
            build_kpi_spec(
                "Cost Delta (Schedule)",
                format_percent(d["cost_pct"], decimals=2),
                context=f"{format_currency_inr(d['cost_abs_inr'])}",
                provenance="Assumed TOU tariff",
                status_label="Planned",
                status_tone="info",
                accent="teal",
            ),
            build_kpi_spec(
                "CO₂ Delta (Schedule)",
                format_percent(d["co2_pct"], decimals=2),
                context=f"{format_co2_kg(d['co2_abs_kg'])}",
                provenance="Assumed 0.8 kg/kWh factor",
                status_label="Planned",
                status_tone="info",
                accent="navy",
            ),
            build_kpi_spec(
                "Realized Shortage Delta",
                format_liters(d["shortage_delta_liters"], decimals=1, include_unit=False),
                unit="L",
                context=f"Reserve breach delta: +{d['reserve_breach_delta']} zone-day(s)",
                provenance="post_hoc_realized_replay",
                status_label="Trade-Off",
                status_tone="critical",
                accent="crimson",
            ),
        ],
        columns_per_row=4,
    )

    # C. Forecast-Basis Schedule Comparison (strictly separated from post-hoc & oracle)
    render_section_header(
        "C. Forecast-Basis Schedule Results (Planned on Predicted Demand)",
        caption="Generated using forecast-origin demand only; does NOT observe future actual demand.",
    )
    render_table(
        [
            {
                "label": r["label"],
                "power_method": r["power_method"],
                "runtime_hours": format_number(r["runtime_hours"], decimals=2),
                "pumped_liters": format_liters(r["pumped_liters"], include_unit=False),
                "energy_kwh": format_energy_kwh(r["energy_kwh"], include_unit=False),
                "cost_inr": format_currency_inr(r["cost_inr"]),
                "co2_kg": format_co2_kg(r["co2_kg"], include_unit=False),
                "shortage_liters": format_liters(r["shortage_liters"], decimals=1, include_unit=False),
                "overflow_liters": format_liters(r["overflow_liters"], decimals=1, include_unit=False),
                "breaches": r["days_below_reserve"],
            }
            for r in vm["forecast_scenarios"]
        ],
        column_labels={
            "label": "Strategy (Forecast Basis)",
            "power_method": "Power Method",
            "runtime_hours": "Runtime (h)",
            "pumped_liters": "Pumped (L)",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
            "shortage_liters": "Shortage (L)",
            "overflow_liters": "Overflow (L)",
            "breaches": "Reserve Breaches",
        },
    )

    # D. Paired Post-Hoc Realized-Demand Replay (CRITICAL SECTION)
    render_section_header(
        "D. Paired Post-Hoc Replay on Actual Demand (Realized Reliability Trade-Off)",
        caption="Result origin: post_hoc_realized_replay. Both schedules replayed identically against realized demand.",
    )
    render_table(
        [
            {
                "label": r["label"],
                "power_method": r["power_method"],
                "delivered_liters": format_liters(r["delivered_liters"], decimals=1, include_unit=False),
                "shortage_liters": format_liters(r["realized_shortage_liters"], decimals=1, include_unit=False),
                "overflow_liters": format_liters(r["realized_overflow_liters"], decimals=1, include_unit=False),
                "breaches": r["realized_days_below_reserve"],
                "satisfaction": format_percent(r["demand_satisfaction_pct"], decimals=2),
                "energy_kwh": format_energy_kwh(r["schedule_energy_kwh"], include_unit=False),
                "cost_inr": format_currency_inr(r["schedule_cost_inr"]),
                "co2_kg": format_co2_kg(r["schedule_co2_kg"], include_unit=False),
            }
            for r in (ph_fb, ph_dr)
        ],
        column_labels={
            "label": "Strategy (Paired Actual Replay)",
            "power_method": "Power Method",
            "delivered_liters": "Delivered (L)",
            "shortage_liters": "Realized Shortage (L)",
            "overflow_liters": "Realized Overflow (L)",
            "breaches": "Breach Zone-Days",
            "satisfaction": "Demand Sat.",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
        },
    )

    # E. Visualizations (paired 2-column enterprise grid)
    render_section_header("E. Strategy & Trade-Off Visualizations")
    strat_labels = ["Fixed Baseline", "Demand Responsive"]
    col_ec, col_rel = st.columns(2)
    with col_ec:
        ec_fig = build_bar_figure(
            f"Energy, Cost & Emissions — {vm['selected_scope']} (Forecast-Basis)",
            categories=strat_labels,
            series={
                "Energy (kWh)": [r["energy_kwh"] for r in vm["forecast_scenarios"]],
                "Cost (INR)": [r["cost_inr"] for r in vm["forecast_scenarios"]],
                "CO₂ (kg)": [r["co2_kg"] for r in vm["forecast_scenarios"]],
            },
            x_title="Operational Strategy",
            y_title="Value (unit per series)",
            height=355,
        )
        render_chart_or_empty(
            ec_fig,
            caption="With constant emission factor (0.8 kg/kWh) and off-peak capacity, energy, cost, and CO₂ scale proportionally.",
        )
    with col_rel:
        rel_fig = build_bar_figure(
            f"Paired Post-Hoc Delivered vs Unmet Demand — {vm['selected_scope']}",
            categories=strat_labels,
            series={
                "Delivered (L)": [ph_fb["delivered_liters"], ph_dr["delivered_liters"]],
                "Realized Shortage (L)": [ph_fb["realized_shortage_liters"], ph_dr["realized_shortage_liters"]],
            },
            x_title="Operational Strategy (Post-Hoc Replay)",
            y_title="Volume (L)",
            height=355,
        )
        render_chart_or_empty(rel_fig)

    col_ov, col_hrs = st.columns(2)
    with col_ov:
        ov_fig = build_bar_figure(
            f"Paired Post-Hoc Overflow — {vm['selected_scope']}",
            categories=strat_labels,
            series={
                "Realized Overflow (L)": [ph_fb["realized_overflow_liters"], ph_dr["realized_overflow_liters"]],
            },
            x_title="Operational Strategy (Post-Hoc Replay)",
            y_title="Overflow Volume (L)",
            height=350,
        )
        render_chart_or_empty(
            ov_fig,
            caption=(
                f"Reserve-breach zone-days — Fixed Baseline: {ph_fb['realized_days_below_reserve']} | "
                f"Demand Responsive: {ph_dr['realized_days_below_reserve']}."
            ),
        )
    with col_hrs:
        z_rows = vm["zone_breakdown_rows"]
        hrs_fig = build_bar_figure(
            "Pump Operating Hours by Zone (Forecast-Basis Schedule)",
            categories=[r["zone_id"] for r in z_rows],
            series={
                "Fixed Baseline (h)": [r["fixed_runtime_hours"] for r in z_rows],
                "Demand Responsive (h)": [r["responsive_runtime_hours"] for r in z_rows],
            },
            x_title="Zone",
            y_title="Runtime (hours)",
            height=350,
        )
        render_chart_or_empty(hrs_fig)

    # Zone-specific TOU time windows & pump specs when zone is selected
    if vm["time_windows"]:
        render_section_header(
            f"F. Time-of-Use Tariff Windows — {vm['selected_scope']}",
            caption="Illustrative tariff assumptions from Stage 2.5.2 JSON.",
        )
        render_table(
            [
                {
                    "name": w.get("name"),
                    "hours": f"{w.get('start_hour'):02d}:00–{w.get('end_hour'):02d}:00",
                    "tariff": format_currency_inr(w.get("tariff_inr_per_kwh")),
                    "permitted": "Yes" if w.get("is_permitted") else "No",
                }
                for w in vm["time_windows"]
            ],
            column_labels={
                "name": "Window",
                "hours": "Hours",
                "tariff": "Tariff (INR/kWh)",
                "permitted": "Permitted",
            },
        )

    # G. Isolated Theoretical Oracle Reference
    render_section_header(
        "G. Theoretical Oracle Reference (Non-Operational Benchmark)",
        caption="Uses actual future demand — NOT deployable in operations and excluded from operational ranking.",
    )
    or_sc = vm["oracle_scenario"]
    render_table(
        [
            {
                "label": or_sc["label"],
                "power_method": or_sc["power_method"],
                "runtime_hours": format_number(or_sc["runtime_hours"], decimals=2),
                "energy_kwh": format_energy_kwh(or_sc["energy_kwh"], include_unit=False),
                "cost_inr": format_currency_inr(or_sc["cost_inr"]),
                "co2_kg": format_co2_kg(or_sc["co2_kg"], include_unit=False),
                "shortage_liters": format_liters(or_sc["shortage_liters"], decimals=1, include_unit=False),
                "overflow_liters": format_liters(or_sc["overflow_liters"], decimals=1, include_unit=False),
                "breaches": or_sc["days_below_reserve"],
            }
        ],
        column_labels={
            "label": "Reference",
            "power_method": "Power Method",
            "runtime_hours": "Runtime (h)",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
            "shortage_liters": "Shortage (L)",
            "overflow_liters": "Overflow (L)",
            "breaches": "Breaches",
        },
    )

    # Database note
    render_notice(
        f"{vm['db_pumping_plan_note']} Optimality status: {vm['optimality_note'] or UNAVAILABLE_LABEL}",
        variant="info",
    )
