"""Page 5 — Tank & Water Balance (Stage 3.1 Phase 3C).

Reuses validated Stage 2.5.1 outputs (``tank_water_balance_stage_251.json``)
and the side-effect-free ``simulation_adapter.run_interactive_tank_what_if``
engine strictly in memory for daily trajectories and ephemeral what-if runs.
Never writes to SQLite, JSON, or CSV artifacts.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.charts import (
    build_bar_figure,
    build_reference_line_figure,
    render_chart_or_empty,
)
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.services.simulation_adapter import (
    ResultOrigin,
    run_interactive_tank_what_if,
)
from dashboard.services.view_models import build_tank_balance_view_model
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_kiloliters,
    format_liters,
    format_number,
    format_percent,
)
from water_intelligence.analytics.optimization import SimulationMode, TankConfig

_MODE_LABELS: dict[str, str] = {
    "fixed_demand": "Fixed Demand (fixed_demand)",
    "forecast_driven": "Forecast Driven (forecast_driven)",
    "oracle_actual": "Oracle Actual — Theoretical Only (oracle_actual)",
}


def _fmt_residual(val: Any) -> str:
    """Format mass-balance residual exactly so nonzero values are never rounded away."""
    if val is None:
        return UNAVAILABLE_LABEL
    num = float(val)
    if num == 0.0:
        return "0.0 L (exact)"
    return f"{num:.6e} L"


def _run_ephemeral_trajectory(
    *,
    stage_251: dict[str, Any],
    zone_id: str,
    mode: str,
    forecast_rows: list[dict[str, Any]],
    capacity_override: float | None = None,
    inflow_override: float | None = None,
    reserve_ratio_override: float | None = None,
) -> dict[str, Any] | None:
    """Run an ephemeral in-memory Stage 2.5.1 simulation via simulation_adapter."""
    zone_blk = stage_251.get("zones", {}).get(zone_id, {})
    assumptions = zone_blk.get("assumptions", {})
    if not assumptions:
        return None

    cap = float(capacity_override if capacity_override is not None else assumptions["tank_capacity_liters"])
    init_s = min(float(assumptions["initial_storage_liters"]), cap)
    min_res = (
        round(cap * float(reserve_ratio_override), 2)
        if reserve_ratio_override is not None
        else float(assumptions["min_reserve_liters"])
    )
    min_res = min(min_res, cap)
    inflow = float(inflow_override if inflow_override is not None else assumptions["daily_inflow_liters"])
    n_days = int(assumptions["simulation_days"])
    enforce = bool(assumptions.get("enforce_reserve_floor", False))

    z_fc = [
        r
        for r in forecast_rows
        if r.get("dataset_name") == "synthetic_2y_5zones"
        and r.get("zone_id") == zone_id
        and r.get("model_name") == "ridge_linear_stdlib"
        and int(r.get("horizon_days", 1)) == 1
    ]
    z_fc.sort(key=lambda r: str(r.get("date", "")))

    if mode == "fixed_demand":
        fixed_d = float(assumptions.get("fixed_daily_demand_liters", inflow))
        demand: float | list[float] = fixed_d
        dates = [str(r["date"])[:10] for r in z_fc[:n_days]] if len(z_fc) >= n_days else None
        sim_mode = SimulationMode.FIXED_DEMAND
        d_src = f"fixed_constant_{fixed_d:.0f}L"
    elif mode == "forecast_driven":
        if not z_fc:
            return None
        demand = [float(r["predicted_liters"]) for r in z_fc if r.get("predicted_liters") is not None]
        dates = [str(r["date"])[:10] for r in z_fc if r.get("predicted_liters") is not None]
        if len(demand) != n_days:
            n_days = len(demand)
        sim_mode = SimulationMode.FORECAST_DRIVEN
        d_src = "synthetic_2y_5zones:ridge_linear_stdlib:h1_predicted"
    else:
        if not z_fc:
            return None
        demand = [float(r["actual_liters"]) for r in z_fc if r.get("actual_liters") is not None]
        dates = [str(r["date"])[:10] for r in z_fc if r.get("actual_liters") is not None]
        if len(demand) != n_days:
            n_days = len(demand)
        sim_mode = SimulationMode.ORACLE_ACTUAL
        d_src = "synthetic_2y_5zones:actual_future_demand_oracle_benchmark"

    cfg = TankConfig(
        tank_capacity_liters=cap,
        initial_storage_liters=init_s,
        min_reserve_liters=min_res,
        daily_inflow_liters=inflow,
        demand_source=d_src,
        simulation_days=n_days,
        enforce_reserve_floor=enforce,
        zone_id=zone_id,
    )
    return run_interactive_tank_what_if(cfg, demand, sim_mode, dates=dates)


def render(
    *,
    stage_251: dict[str, Any],
    forecast_rows: list[dict[str, Any]],
) -> None:
    """Render Page 5 — Tank & Water Balance."""
    import streamlit as st  # type: ignore[import-not-found]

    render_notice(
        "ILLUSTRATIVE SIMULATION ASSUMPTIONS: Tank capacities, initial storages, reserve levels, "
        "and daily inflow rates are configurable assumptions from Stage 2.5.1 — NOT measured "
        "campus infrastructure specifications.",
        variant="warning",
    )

    available_zones = sorted(stage_251.get("zones", {}).keys())
    col_z, col_m = st.columns([1, 2])
    with col_z:
        selected_zone = st.selectbox(
            "Zone",
            options=available_zones,
            index=0,
            key="twb_zone",
        )
    with col_m:
        selected_mode = st.radio(
            "Simulation Mode (strictly separated)",
            options=["forecast_driven", "fixed_demand", "oracle_actual"],
            format_func=lambda m: _MODE_LABELS[m],
            horizontal=True,
            key="twb_mode",
        )

    # Ephemeral in-memory trajectory matching validated Stage 2.5.1 assumptions
    ephemeral_run = _run_ephemeral_trajectory(
        stage_251=stage_251,
        zone_id=selected_zone,
        mode=selected_mode,
        forecast_rows=forecast_rows,
    )

    vm = build_tank_balance_view_model(
        stage_251=stage_251,
        zone_id=selected_zone,
        mode=selected_mode,
        daily_records=ephemeral_run["daily_records"] if ephemeral_run else None,
        result_origin=(
            ResultOrigin.THEORETICAL_ORACLE.value
            if selected_mode == "oracle_actual"
            else ResultOrigin.VALIDATED_HISTORICAL.value
        ),
        is_interactive=False,
    )

    if vm["is_theoretical_oracle"]:
        render_notice(
            "THEORETICAL ORACLE BENCHMARK ONLY — This mode uses actual future demand and is "
            "NOT deployable in real-time operations. Never use oracle outputs as an operational recommendation.",
            variant="warning",
        )
    else:
        render_notice(
            f"Active Mode: {vm['mode_label']} — {vm['mode_description']} | Demand source: {vm['demand_source']}",
            variant="info",
        )

    kpis = vm["kpis"]
    render_section_header(
        f"A. Validated Water-Balance KPIs — {vm['selected_zone']} ({vm['mode_label']})",
        caption=f"Horizon: {vm['date_range']} ({vm['n_days']} days) | Source: {vm['source']}",
    )
    mode_tone = "warning" if vm["is_theoretical_oracle"] else "info"
    mode_tag = "Oracle Only" if vm["is_theoretical_oracle"] else "Validated"
    render_kpi_row(
        [
            build_kpi_spec(
                "Tank Capacity / Starting Vol",
                f"{format_kiloliters(kpis['tank_capacity_liters'], include_unit=False)} / {format_kiloliters(kpis['initial_storage_liters'], include_unit=False)}",
                unit="kL",
                context=f"{format_liters(kpis['tank_capacity_liters'])} / {format_liters(kpis['initial_storage_liters'])}",
                provenance="Assumed Stage 2.5.1",
                status_label=mode_tag,
                status_tone=mode_tone,
                accent="navy",
            ),
            build_kpi_spec(
                "Total Inflow",
                format_kiloliters(kpis["total_inflow_liters"], include_unit=False),
                unit="kL",
                context=format_liters(kpis["total_inflow_liters"]),
                provenance="tank_water_balance_stage_251.json",
                accent="ocean",
            ),
            build_kpi_spec(
                "Total Demand (Scenario)",
                format_kiloliters(kpis["total_demand_liters"], include_unit=False),
                unit="kL",
                context=format_liters(kpis["total_demand_liters"]),
                provenance=str(vm["demand_source"]),
                accent="navy",
            ),
            build_kpi_spec(
                "Delivered Water",
                format_kiloliters(kpis["total_delivered_liters"], include_unit=False),
                unit="kL",
                context=format_liters(kpis["total_delivered_liters"]),
                provenance="tank_water_balance_stage_251.json",
                accent="teal",
            ),
        ],
        columns_per_row=4,
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Ending Tank Volume",
                format_kiloliters(kpis["final_storage_liters"], include_unit=False),
                unit="kL",
                context=format_liters(kpis["final_storage_liters"]),
                provenance="Stage 2.5.1 scenario",
                accent="ocean",
            ),
            build_kpi_spec(
                "Overflow",
                format_kiloliters(kpis["total_overflow_liters"], include_unit=False),
                unit="kL",
                context=f"{kpis['days_with_overflow']} day(s) with overflow",
                provenance="Stage 2.5.1 scenario",
                status_label="Loss" if (kpis["total_overflow_liters"] or 0) > 0 else "None",
                status_tone="warning" if (kpis["total_overflow_liters"] or 0) > 0 else "nominal",
                accent="amber" if (kpis["total_overflow_liters"] or 0) > 0 else "teal",
            ),
            build_kpi_spec(
                "Unmet Demand (Shortage)",
                format_kiloliters(kpis["total_shortage_liters"], include_unit=False),
                unit="kL",
                context=f"{kpis['days_with_shortage']} day(s) with shortage",
                provenance="Stage 2.5.1 scenario",
                status_label="Shortage" if (kpis["total_shortage_liters"] or 0) > 0 else "Zero",
                status_tone="critical" if (kpis["total_shortage_liters"] or 0) > 0 else "nominal",
                accent="crimson" if (kpis["total_shortage_liters"] or 0) > 0 else "teal",
            ),
            build_kpi_spec(
                "Demand Satisfaction",
                format_percent(kpis["demand_satisfaction_pct"], decimals=2),
                context=f"Reserve: {format_kiloliters(kpis['min_reserve_liters'])} | Breach days: {kpis['days_below_reserve']}",
                provenance="Stage 2.5.1 scenario",
                status_label="Check Breaches" if (kpis["days_below_reserve"] or 0) > 0 else "Nominal",
                status_tone="warning" if (kpis["days_below_reserve"] or 0) > 0 else "nominal",
                accent="teal" if (kpis["days_below_reserve"] or 0) == 0 else "amber",
            ),
        ],
        columns_per_row=4,
    )

    # B. Mass-balance verification (exact residual never rounded away)
    render_section_header(
        "B. Mass-Balance Equation & Verification",
        caption="Validated reconciliation from Stage 2.5.1 (nonzero residuals are never rounded to zero).",
    )
    st.code(str(vm["equation"]), language="text")
    render_kpi_row(
        [
            build_kpi_spec(
                "Max Daily Residual",
                _fmt_residual(kpis["max_daily_mass_balance_error_liters"]),
                context="0 ≤ Storage ≤ Capacity enforced daily",
                provenance="Floating-point audit",
                accent="teal",
            ),
            build_kpi_spec(
                "Cumulative Residual",
                _fmt_residual(kpis["cumulative_mass_balance_error_liters"]),
                context="Floating-point exact (no silent rounding)",
                provenance="Floating-point audit",
                accent="ocean",
            ),
            build_kpi_spec(
                "Reserve Threshold",
                format_liters(kpis["min_reserve_liters"], include_unit=False),
                unit="L",
                context=f"{format_kiloliters(kpis['min_reserve_liters'])} ({kpis['days_below_reserve']} breach day(s))",
                provenance="Assumed floor",
                accent="amber",
            ),
        ],
        columns_per_row=3,
    )

    # C. Daily Visualizations (in-memory replay via simulation_adapter; connectgaps=False)
    daily_rows = vm["daily_rows"]
    render_section_header(
        f"C. Daily Water-Balance Trajectories — {vm['selected_zone']} ({vm['mode_label']})",
        caption=(
            "Persisted Stage 2.5.1 JSON stores summary metrics only; daily curves below are "
            "replayed in memory via simulation_adapter using identical validated assumptions and "
            "read-only fact_forecast demand (zero disk/DB writes)."
        ),
    )
    if daily_rows:
        d_dates = [r["date"] for r in daily_rows]
        cap_val = float(kpis["tank_capacity_liters"]) if kpis["tank_capacity_liters"] is not None else None
        res_val = float(kpis["min_reserve_liters"]) if kpis["min_reserve_liters"] is not None else None
        refs: list[tuple[str, float, str]] = []
        if res_val is not None:
            refs.append(("Min Reserve Threshold (L)", res_val, "#E5A000"))
        if cap_val is not None:
            refs.append(("Tank Capacity (L)", cap_val, "#C83E4D"))

        vol_fig = build_reference_line_figure(
            f"Ending Tank Storage vs Reserve Threshold — {vm['selected_zone']} ({vm['mode']})",
            x_values=d_dates,
            series={"Ending Storage (L)": [r.get("ending_storage_liters") for r in daily_rows]},
            x_title="Date",
            y_title="Volume (L)",
            reference_lines=refs,
            y_zero_base=True,
        )
        render_chart_or_empty(vol_fig)

        col_flow, col_loss = st.columns(2)
        with col_flow:
            flow_fig = build_reference_line_figure(
                f"Daily Inflow vs Delivered — {vm['selected_zone']} ({vm['mode']})",
                x_values=d_dates,
                series={
                    "Inflow (L/day)": [r.get("inflow_liters") for r in daily_rows],
                    "Delivered (L/day)": [r.get("delivered_liters") for r in daily_rows],
                },
                x_title="Date",
                y_title="Volume (L/day)",
                y_zero_base=True,
                height=355,
            )
            render_chart_or_empty(flow_fig)
        with col_loss:
            loss_fig = build_bar_figure(
                f"Daily Overflow & Unmet Demand — {vm['selected_zone']} ({vm['mode']})",
                categories=d_dates,
                series={
                    "Overflow (L)": [r.get("overflow_liters") for r in daily_rows],
                    "Unmet Demand (L)": [r.get("unmet_demand_liters") for r in daily_rows],
                },
                x_title="Date",
                y_title="Volume (L)",
                height=355,
            )
            render_chart_or_empty(loss_fig)
    else:
        st.info("Daily trajectory data is unavailable for this zone/mode in read-only inputs.")

    # D. Mode comparison table
    render_section_header(
        f"D. Simulation Mode Comparison — {vm['selected_zone']}",
        caption="Validated Stage 2.5.1 summary metrics. oracle_actual is theoretical only.",
    )
    render_table(
        [
            {
                "mode": r["mode"],
                "classification": r["classification"],
                "demand_source": r["demand_source"],
                "inflow_kl": format_kiloliters(r["total_inflow_liters"], include_unit=False),
                "demand_kl": format_kiloliters(r["total_demand_liters"], include_unit=False),
                "delivered_kl": format_kiloliters(r["total_delivered_liters"], include_unit=False),
                "overflow_kl": format_kiloliters(r["total_overflow_liters"], include_unit=False),
                "shortage_kl": format_kiloliters(r["total_shortage_liters"], include_unit=False),
                "breach_days": r["days_below_reserve"],
                "satisfaction": format_percent(r["demand_satisfaction_pct"], decimals=2),
                "max_residual": _fmt_residual(r["max_daily_mass_balance_error_liters"]),
            }
            for r in vm["mode_comparison_rows"]
        ],
        column_labels={
            "mode": "Mode",
            "classification": "Classification",
            "demand_source": "Demand Source",
            "inflow_kl": "Inflow (kL)",
            "demand_kl": "Demand (kL)",
            "delivered_kl": "Delivered (kL)",
            "overflow_kl": "Overflow (kL)",
            "shortage_kl": "Unmet (kL)",
            "breach_days": "Reserve Breaches",
            "satisfaction": "Satisfaction",
            "max_residual": "Max Residual",
        },
    )

    # E. Ephemeral in-memory interactive what-if explorer (never persisted!)
    render_section_header(
        "E. Ephemeral Interactive What-If Scenario (In-Memory Only)",
        caption="Reuses Stage 2.5.1 simulation_adapter; never writes to SQLite, JSON, or CSV.",
    )
    with st.expander("Explore scaled tank capacity, inflow, or reserve ratio (non-persistent)"):
        st.caption(
            "Adjust multipliers relative to the validated illustrative assumptions for "
            f"{selected_zone}. Outputs are tagged '{ResultOrigin.INTERACTIVE_WHAT_IF.value}' "
            "and do NOT replace validated Stage 2.5.1 reports."
        )
        c1, c2, c3 = st.columns(3)
        base_a = vm["assumptions"]
        with c1:
            cap_mult = st.slider("Tank capacity multiplier", 0.5, 2.0, 1.0, 0.1, key="twb_wi_cap")
        with c2:
            inflow_mult = st.slider("Daily inflow multiplier", 0.5, 1.5, 1.0, 0.05, key="twb_wi_inf")
        with c3:
            res_ratio = st.slider("Min reserve ratio", 0.05, 0.40, 0.15, 0.05, key="twb_wi_res")

        wi_cap = float(base_a["tank_capacity_liters"]) * cap_mult
        wi_inflow = float(base_a["daily_inflow_liters"]) * inflow_mult
        wi_res = _run_ephemeral_trajectory(
            stage_251=stage_251,
            zone_id=selected_zone,
            mode=selected_mode,
            forecast_rows=forecast_rows,
            capacity_override=wi_cap,
            inflow_override=wi_inflow,
            reserve_ratio_override=res_ratio,
        )
        if wi_res is not None:
            wi_sum = wi_res["summary"]
            render_notice(
                f"INTERACTIVE SCENARIO ONLY ({wi_res['result_origin']}, persisted={wi_res['is_persisted']}). "
                + ("Theoretical oracle mode active." if wi_res["is_theoretical_oracle"] else ""),
                variant="info" if not wi_res["is_theoretical_oracle"] else "warning",
            )
            render_kpi_row(
                [
                    build_kpi_spec("Scenario Capacity", format_kiloliters(wi_cap, include_unit=False), unit="kL"),
                    build_kpi_spec("Scenario Overflow", format_kiloliters(wi_sum["total_overflow_liters"], include_unit=False), unit="kL"),
                    build_kpi_spec("Scenario Shortage", format_kiloliters(wi_sum["total_shortage_liters"], include_unit=False), unit="kL"),
                    build_kpi_spec("Scenario Satisfaction", format_percent(wi_sum["demand_satisfaction_pct"], decimals=2)),
                ],
                columns_per_row=4,
            )

    # F. Interpretation & Assumptions
    render_section_header("F. Operational Interpretation")
    for note in vm["interpretation_notes"]:
        st.markdown(f"- {note}")
