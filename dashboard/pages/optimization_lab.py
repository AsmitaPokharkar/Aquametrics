"""Page 7 — Optimization Lab (Stage 3.1 Phase 3C).

Presents validated Stage 2.5.3 integrated water-energy optimization outputs
read-only. Preserves exact distinction between:
    - Point-forecast balanced recommendation: ``reserve_pt_r15_b00``
    - Robustness-aware balanced recommendation: ``uncertainty_u80_r15_b00``
    - Higher-protection 95% scenario: ``uncertainty_u95_r15_b00``

Never runs a new optimization algorithm, never mixes oracle references into
operational rankings, and never claims global optimality.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.charts import (
    build_bar_figure,
    build_pareto_scatter_figure,
    render_chart_or_empty,
)
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.services.view_models import build_optimization_lab_view_model
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_co2_kg,
    format_currency_inr,
    format_energy_kwh,
    format_liters,
    format_number,
    format_percent,
)


def render(*, stage_253: dict[str, Any]) -> None:
    """Render Page 7 — Optimization Lab."""
    import streamlit as st  # type: ignore[import-not-found]

    vm = build_optimization_lab_view_model(stage_253=stage_253)

    # Persistent, NON-COLLAPSED methodological limitations banner
    render_notice(vm["methodological_note"], variant="warning")

    # A. 9-Step Optimization Workflow
    render_section_header(
        "A. Integrated Optimization Workflow (Stage 2.5.3)",
        caption=(
            f"Method: {vm['method']} | Globally optimal: {vm['is_globally_optimal']} | "
            f"Operational candidates: {vm['n_operational_candidates']}"
        ),
    )
    render_table(
        vm["workflow_steps"],
        column_labels={"step": "Step", "stage": "Workflow Stage", "detail": "Description"},
        caption=(
            "Feasibility checks screen hard constraints; objective scores rank feasible candidates via "
            "min-max normalized weights; Pareto dominance identifies non-dominated trade-offs; "
            "paired post-hoc replay audits immutable schedules on realized actual demand."
        ),
    )

    # B. Three Distinct Recommendations Comparison (NEVER conflated!)
    recs = vm["recommendations"]
    pt_c = recs["point_candidate"] or {}
    rb_c = recs["robust_candidate"] or {}
    p95_c = recs["higher_protection_95_candidate"] or {}

    render_section_header(
        "B. Key Recommendation Distinctions (Forecast-Basis vs Robust vs 95% Protection)",
        caption="All values read verbatim from validated data/processed/integrated_optimization_stage_253.json.",
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "1. Point-Forecast Balanced",
                str(recs["point_name"] or UNAVAILABLE_LABEL),
                context=f"{pt_c.get('feasibility_classification')} | Post-hoc shortage: {format_liters(pt_c.get('post_hoc_shortage_liters'))}",
                provenance="integrated_optimization_stage_253.json",
                status_label="Forecast-Only",
                status_tone="warning",
                accent="amber",
            ),
            build_kpi_spec(
                "2. Robustness-Aware Balanced",
                str(recs["robust_name"] or UNAVAILABLE_LABEL),
                context=f"{rb_c.get('feasibility_classification')} | Post-hoc shortage: {format_liters(rb_c.get('post_hoc_shortage_liters'))}",
                provenance="integrated_optimization_stage_253.json",
                status_label="Both Feasible",
                status_tone="nominal",
                accent="teal",
            ),
            build_kpi_spec(
                "3. Higher-Protection 95%",
                str(recs["higher_protection_95_name"] or UNAVAILABLE_LABEL),
                context=f"{p95_c.get('feasibility_classification')} | Post-hoc breaches: {p95_c.get('post_hoc_reserve_breaches')}",
                provenance="integrated_optimization_stage_253.json",
                status_label="95% Margin",
                status_tone="info",
                accent="ocean",
            ),
        ],
        columns_per_row=3,
    )

    rec_rows = []
    for role_label, cand in [
        ("Point-Forecast Balanced", pt_c),
        ("Robustness-Aware Balanced (80%)", rb_c),
        ("Higher-Protection 95% Scenario", p95_c),
    ]:
        if not cand:
            continue
        rec_rows.append(
            {
                "role": role_label,
                "name": cand.get("name"),
                "feasibility": cand.get("feasibility_classification"),
                "energy_kwh": format_energy_kwh(cand.get("energy_kwh"), include_unit=False),
                "cost_inr": format_currency_inr(cand.get("cost_inr")),
                "co2_kg": format_co2_kg(cand.get("co2_kg"), include_unit=False),
                "rob_shortage": format_liters(cand.get("robust_shortage_liters"), include_unit=False),
                "rob_overflow": format_liters(cand.get("robust_overflow_liters"), include_unit=False),
                "rob_breaches": cand.get("robust_reserve_breaches"),
                "ph_shortage": format_liters(cand.get("post_hoc_shortage_liters"), include_unit=False),
                "ph_overflow": format_liters(cand.get("post_hoc_overflow_liters"), include_unit=False),
                "ph_breaches": cand.get("post_hoc_reserve_breaches"),
                "ph_sat": format_percent(cand.get("post_hoc_satisfaction_pct"), decimals=2),
            }
        )
    render_table(
        rec_rows,
        column_labels={
            "role": "Category",
            "name": "Scenario ID",
            "feasibility": "Feasibility",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
            "rob_shortage": "Robust Shortage (L)",
            "rob_overflow": "Robust Overflow (L)",
            "rob_breaches": "Robust Breaches",
            "ph_shortage": "Post-Hoc Shortage (L)",
            "ph_overflow": "Post-Hoc Overflow (L)",
            "ph_breaches": "Post-Hoc Breaches",
            "ph_sat": "Post-Hoc Sat.",
        },
    )

    # C. Two Distinct Pareto Fronts
    fp = vm["forecast_pareto"]
    rp = vm["robustness_pareto"]
    render_section_header(
        "C. Dual Pareto Front Analysis (Strictly Separate)",
        caption="Forecast-basis and robustness-aware Pareto fronts are NOT merged into one ranking.",
    )
    render_table(
        [
            {
                "front": "Forecast-Basis Pareto Front",
                "basis": "Nominal point forecast (no forecast error margin)",
                "pareto_optimal": ", ".join(fp["scenarios"]) or UNAVAILABLE_LABEL,
                "dominated_count": len(fp["dominated"]),
                "tie_policy": fp["tie_policy"],
            },
            {
                "front": "Robustness-Aware Pareto Front",
                "basis": rp["basis"] or "upper_80 conformal scenario",
                "pareto_optimal": ", ".join(rp["scenarios"]) or UNAVAILABLE_LABEL,
                "dominated_count": len(rp["dominated"]),
                "tie_policy": rp["tie_policy"],
            },
        ],
        column_labels={
            "front": "Pareto Front",
            "basis": "Evaluation Basis",
            "pareto_optimal": "Non-Dominated Scenario(s)",
            "dominated_count": "Dominated Count",
            "tie_policy": "Tie Policy",
        },
    )

    highlight_ids = [
        str(recs["point_name"]),
        str(recs["robust_name"]),
        str(recs["higher_protection_95_name"]),
    ]
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        fc_pareto_fig = build_pareto_scatter_figure(
            "Forecast-Basis Front: Energy vs Nominal Overflow",
            points=vm["candidates"],
            x_key="energy_kwh",
            y_key="forecast_overflow_liters",
            x_title="Scheduled Energy (kWh)",
            y_title="Forecast-Basis Overflow (L)",
            highlight_names=highlight_ids,
            height=380,
        )
        render_chart_or_empty(
            fc_pareto_fig,
            caption="Nominal point-forecast basis only (no forecast error margin).",
        )
    with col_p2:
        rob_pareto_fig = build_pareto_scatter_figure(
            "Robustness-Aware Front: Energy vs upper_80 Shortage",
            points=vm["candidates"],
            x_key="energy_kwh",
            y_key="robust_shortage_liters",
            x_title="Scheduled Energy (kWh)",
            y_title="Robustness-Scenario Shortage (L)",
            highlight_names=highlight_ids,
            height=380,
        )
        render_chart_or_empty(
            rob_pareto_fig,
            caption="Evaluated against the upper_80 split-conformal demand scenario.",
        )

    basis_choice = st.radio(
        "Interactive scatter Y-axis outcome basis",
        options=["post_hoc", "robust", "forecast"],
        format_func=lambda k: {
            "post_hoc": "Paired Post-Hoc Realized Shortage (L)",
            "robust": "Robustness-Scenario (upper_80) Shortage (L)",
            "forecast": "Nominal Forecast-Basis Overflow (L)",
        }[k],
        horizontal=True,
        key="opt_scatter_basis",
    )
    y_map = {
        "post_hoc": ("post_hoc_shortage_liters", "Post-Hoc Realized Shortage (L)"),
        "robust": ("robust_shortage_liters", "Robustness-Scenario Shortage (L)"),
        "forecast": ("forecast_overflow_liters", "Forecast-Basis Overflow (L)"),
    }
    yk, yt = y_map[basis_choice]
    scatter_fig = build_pareto_scatter_figure(
        f"Candidate Trade-Off: Energy (kWh) vs {yt}",
        points=vm["candidates"],
        x_key="energy_kwh",
        y_key=yk,
        x_title="Scheduled Energy (kWh)",
        y_title=yt,
        highlight_names=highlight_ids,
    )
    render_chart_or_empty(
        scatter_fig,
        caption="Stars highlight the three reference scenarios; lowest energy does NOT guarantee reliable realized service.",
    )

    # D. Full Operational Candidate Comparison Table (Oracle excluded!)
    render_section_header(
        "D. Operational Candidates (11 Grid-Search Scenarios; Oracle Excluded)",
        caption="Source: data/processed/integrated_optimization_stage_253.json",
    )
    render_table(
        [
            {
                "name": c["name"],
                "family": c["family"],
                "uncertainty_bound": c["uncertainty_bound"] or "None (point)",
                "min_reserve_ratio": format_number(c["min_reserve_ratio"], decimals=2),
                "buffer_ratio": format_number(c["buffer_ratio"], decimals=2),
                "feasibility": c["feasibility_classification"],
                "fc_pareto": "Yes" if c["is_pareto_optimal"] else "No",
                "rob_pareto": "Yes" if c["is_robust_pareto_optimal"] else "No",
                "fc_score": format_number(c["weighted_score"], decimals=4) if c["weighted_score"] is not None else UNAVAILABLE_LABEL,
                "rob_score": format_number(c["robust_weighted_score"], decimals=4) if c["robust_weighted_score"] is not None else UNAVAILABLE_LABEL,
                "energy_kwh": format_number(c["energy_kwh"], decimals=1),
                "cost_inr": format_currency_inr(c["cost_inr"]),
                "co2_kg": format_number(c["co2_kg"], decimals=1),
                "ph_shortage": format_number(c["post_hoc_shortage_liters"], decimals=0),
                "ph_overflow": format_number(c["post_hoc_overflow_liters"], decimals=0),
                "ph_breaches": c["post_hoc_reserve_breaches"],
                "ph_sat": format_percent(c["post_hoc_satisfaction_pct"], decimals=2),
            }
            for c in vm["candidates"]
        ],
        column_labels={
            "name": "Candidate ID",
            "family": "Family",
            "uncertainty_bound": "Uncertainty",
            "min_reserve_ratio": "Reserve Ratio",
            "buffer_ratio": "Buffer Ratio",
            "feasibility": "Feasibility",
            "fc_pareto": "FC Pareto",
            "rob_pareto": "Rob. Pareto",
            "fc_score": "FC Score",
            "rob_score": "Rob. Score",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
            "ph_shortage": "PH Shortage (L)",
            "ph_overflow": "PH Overflow (L)",
            "ph_breaches": "PH Breaches",
            "ph_sat": "PH Sat.",
        },
    )

    # E. Sensitivity & Stress Testing (Z1)
    sens = vm["sensitivity_z1"]
    if sens:
        render_section_header(
            f"E. Sensitivity & Forecast-Error Stress Testing ({sens.get('zone_id', 'Z1')})",
            caption=sens.get("disclaimer", "Controlled synthetic stress tests are NOT probabilistic coverage guarantees."),
        )
        swing = sens.get("cost_swing_summary_inr", {})
        if swing:
            swing_fig = build_bar_figure(
                "Z1 OAT Cost Swing Summary (INR)",
                categories=list(swing.keys()),
                series={"Cost Swing (INR)": list(swing.values())},
                x_title="Perturbed Parameter",
                y_title="Cost Swing (INR)",
            )
            render_chart_or_empty(swing_fig)

        stress_rows = sens.get("forecast_error_stress_test", [])
        if stress_rows:
            render_table(
                [
                    {
                        "error_pct": format_percent(r.get("forecast_error_pct"), decimals=1),
                        "energy_kwh": format_number(r.get("energy_kwh"), decimals=2),
                        "cost_inr": format_currency_inr(r.get("electricity_cost_inr")),
                        "stress_shortage": format_liters(r.get("stress_shortage_liters"), decimals=1, include_unit=False),
                        "stress_overflow": format_liters(r.get("stress_overflow_liters"), decimals=1, include_unit=False),
                        "stress_breaches": r.get("stress_days_below_reserve"),
                        "stress_sat": r.get("stress_satisfaction_display"),
                        "stress_feasible": "Yes" if r.get("stress_is_feasible") else "No",
                    }
                    for r in stress_rows
                ],
                column_labels={
                    "error_pct": "Forecast Error",
                    "energy_kwh": "Energy (kWh)",
                    "cost_inr": "Cost (INR)",
                    "stress_shortage": "Stress Shortage (L)",
                    "stress_overflow": "Stress Overflow (L)",
                    "stress_breaches": "Stress Breaches",
                    "stress_sat": "Stress Sat.",
                    "stress_feasible": "Stress Feasible",
                },
                caption=(
                    "A nominal 80% conformal interval is NOT a simultaneous 80% full-horizon coverage "
                    "guarantee; these stress tests do NOT constitute real-world operational guarantees."
                ),
            )

    # F. Isolated Theoretical Oracle Reference (NEVER in operational ranking)
    or_ref = vm["oracle_reference"]
    render_section_header(
        "F. Isolated Theoretical Oracle Reference (Non-Operational)",
        caption=or_ref["label"],
    )
    render_table(
        [
            {
                "zone_id": r["zone_id"],
                "label": r["label"],
                "energy_kwh": format_number(r["energy_kwh"], decimals=2),
                "cost_inr": format_currency_inr(r["cost_inr"]),
                "co2_kg": format_number(r["co2_kg"], decimals=2),
                "shortage_liters": format_liters(r["shortage_liters"], decimals=1, include_unit=False),
                "overflow_liters": format_liters(r["overflow_liters"], decimals=1, include_unit=False),
                "breaches": r["days_below_reserve"],
            }
            for r in or_ref["zone_rows"]
        ],
        column_labels={
            "zone_id": "Zone",
            "label": "Classification",
            "energy_kwh": "Energy (kWh)",
            "cost_inr": "Cost (INR)",
            "co2_kg": "CO₂ (kg)",
            "shortage_liters": "Shortage (L)",
            "overflow_liters": "Overflow (L)",
            "breaches": "Breaches",
        },
    )

    # G. Documented Limitations
    render_section_header("G. Limitations & Assumptions")
    for lim in vm["limitations"]:
        st.markdown(f"- {lim}")
