"""Page 2 — Water Consumption (Stage 3.1 Phase 3A).

Provides isolated dataset exploration (baseline_100d vs synthetic_2y_5zones),
explicit date/zone/granularity filtering, gap-preserving time series,
zone-mean comparison (synthetic only), distribution histogram, and clean
filtered data table preserving missing values.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from dashboard.components.charts import (
    build_bar_figure,
    build_histogram_figure,
    build_line_figure,
    render_chart_or_empty,
)
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.services.view_models import (
    aggregate_consumption_series,
    compute_consumption_statistics,
    filter_consumption_records,
    prepare_consumption_table_rows,
)
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_date_range,
    format_liters,
    format_number,
)


def _dataset_display_label(dataset_name: str) -> str:
    if dataset_name == "baseline_100d":
        return "Original Baseline — 100-day Hostel A (Z1)"
    return "Expanded Synthetic — 2 years, 5 zones (Z1–Z5)"


def render(
    *,
    baseline_rows: list[dict[str, Any]],
    synthetic_rows: list[dict[str, Any]],
) -> None:
    """Render Water Consumption analytics page with strict single-dataset filtering."""
    import streamlit as st  # type: ignore[import-not-found]

    selected_dataset = st.radio(
        "Dataset (never combined)",
        options=["synthetic_2y_5zones", "baseline_100d"],
        format_func=_dataset_display_label,
        horizontal=True,
        key="wc_dataset_selector",
    )

    is_synthetic = selected_dataset == "synthetic_2y_5zones"
    source_rows = synthetic_rows if is_synthetic else baseline_rows

    if not source_rows:
        st.warning(f"No records available for {selected_dataset}.")
        return

    render_notice(
        (
            f"Active Dataset: {_dataset_display_label(selected_dataset)}. "
            + (
                "Values are formula-generated synthetic observations (seed 2026), not real campus meter readings."
                if is_synthetic
                else "Values come verbatim from the original 100-day Hostel A notebook extract (95 missing rainfall rows)."
            )
        ),
        variant="warning" if is_synthetic else "info",
    )

    all_dates = sorted({str(r["date"])[:10] for r in source_rows if r.get("date")})
    min_dt = date.fromisoformat(all_dates[0])
    max_dt = date.fromisoformat(all_dates[-1])
    available_zones = sorted({str(r["zone_id"]) for r in source_rows if r.get("zone_id")})

    col_d, col_z, col_g = st.columns([2, 2, 1])
    with col_d:
        date_selection = st.date_input(
            "Date range",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
            key=f"wc_dates_{selected_dataset}",
        )
    with col_z:
        selected_zones = st.multiselect(
            "Zones",
            options=available_zones,
            default=available_zones,
            key=f"wc_zones_{selected_dataset}",
        )
    with col_g:
        granularity = st.selectbox(
            "Aggregation",
            options=["daily", "weekly", "monthly"],
            index=0,
            key="wc_granularity",
        )

    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_str, end_str = date_selection[0].isoformat(), date_selection[1].isoformat()
    elif isinstance(date_selection, date):
        start_str = end_str = date_selection.isoformat()
    else:
        st.error("Please select a valid start and end date.")
        return

    if start_str > end_str:
        st.error("Invalid date range: start date must be on or before end date.")
        return

    if not selected_zones:
        st.info("Select at least one zone to view consumption metrics and charts.")
        return

    filtered = filter_consumption_records(
        source_rows,
        dataset_name=selected_dataset,
        zone_ids=selected_zones,
        start_date=start_str,
        end_date=end_str,
    )
    if not filtered:
        st.info("No records matched the selected date range and zones.")
        return

    stats = compute_consumption_statistics(filtered, dataset_name=selected_dataset)
    agg = aggregate_consumption_series(
        filtered, dataset_name=selected_dataset, granularity=granularity
    )

    render_section_header(
        "Descriptive Consumption KPIs",
        caption=(
            f"Dataset: {selected_dataset} | Zones: {', '.join(stats['zones'])} | "
            f"Range: {format_date_range(start_str, end_str)}"
        ),
    )
    prov_label = "synthetic_2y_5zones · SQLite" if is_synthetic else "baseline_100d · Preserved"
    tone_label = "Synthetic" if is_synthetic else "Baseline"
    tone_color = "info" if is_synthetic else "neutral"
    render_kpi_row(
        [
            build_kpi_spec(
                "Total Consumption",
                format_liters(stats["total_liters"], include_unit=False),
                unit="L",
                context=f"{stats['valid_observations']} valid zone-day observations",
                provenance=prov_label,
                status_label=tone_label,
                status_tone=tone_color,
                accent="ocean",
            ),
            build_kpi_spec(
                "Mean Daily Consumption",
                format_liters(stats["mean_daily_liters"], include_unit=False),
                unit="L/day",
                context=f"Across {stats['valid_days']} valid day(s)",
                provenance=prov_label,
                status_label=tone_label,
                status_tone=tone_color,
                accent="teal",
            ),
            build_kpi_spec(
                "Min / Max Daily",
                (
                    f"{format_number(stats['min_daily_liters'])} / {format_number(stats['max_daily_liters'])}"
                    if stats["min_daily_liters"] is not None
                    else UNAVAILABLE_LABEL
                ),
                unit="L/day",
                context="Combined selected zone daily total",
                provenance=prov_label,
                accent="navy",
            ),
            build_kpi_spec(
                "Daily Std Dev",
                format_liters(stats["std_daily_liters"], include_unit=False),
                unit="L/day",
                context=f"Missing date gaps: {stats['missing_date_gaps']} | Missing rainfall: {stats['missing_rainfall_rows']}",
                provenance=prov_label,
                accent="ocean",
            ),
        ],
        columns_per_row=4,
    )

    # A. Consumption Trend (connectgaps=False preserves missing intervals)
    render_section_header(
        f"A. Consumption Trend ({granularity.capitalize()})",
        caption="Missing calendar intervals remain visible as gaps; values are never zero-filled.",
    )
    y_vals = [
        row["total_liters"] if granularity == "daily" else row["mean_daily_liters"]
        for row in agg
    ]
    series_label = (
        "Daily Total (L/day)" if granularity == "daily" else f"{granularity.capitalize()} Mean Daily (L/day)"
    )
    trend_fig = build_line_figure(
        f"{_dataset_display_label(selected_dataset)} — {series_label}",
        x_values=[row["period"] for row in agg],
        series={series_label: y_vals},
        x_title="Period",
        y_title="Consumption (L/day)",
        y_zero_base=False,
    )
    render_chart_or_empty(
        trend_fig,
        caption=(
            "Source: water_intelligence.db:fact_consumption. Weekly buckets anchor to ISO Monday; "
            "monthly buckets anchor to day 01 (showing average daily total within each bucket)."
        ),
    )

    # B. Zone Comparison & C. Distribution (side-by-side for synthetic)
    if is_synthetic:
        render_section_header(
            "B. Zone Comparison & Daily Distribution (Synthetic Only)",
            caption="Zone means displayed strictly for synthetic_2y_5zones alongside combined daily totals histogram.",
        )
        col_zone_chart, col_dist_chart = st.columns(2)
        with col_zone_chart:
            zone_fig = build_bar_figure(
                "Mean Daily Water Consumption by Zone",
                categories=[z["label"] for z in stats["zone_means"]],
                series={"Mean Daily Demand": [z["mean_daily_liters"] for z in stats["zone_means"]]},
                x_title="Zone",
                y_title="Mean Demand (L/day)",
                height=360,
            )
            render_chart_or_empty(
                zone_fig,
                caption="Per-zone averages reflect synthetic generator parameters, not measured campus sub-metering.",
            )
        with col_dist_chart:
            hist_fig = build_histogram_figure(
                f"Distribution of Daily Totals — {selected_dataset}",
                values=stats["daily_totals"],
                x_title="Daily Total Demand (L/day)",
                y_title="Count (days)",
                height=360,
            )
            render_chart_or_empty(
                hist_fig,
                caption="No statistical significance claims are made; synthetic relationships are generator-defined.",
            )
    else:
        render_section_header(
            "B. Daily Consumption Distribution",
            caption=f"Histogram of combined daily totals across selected zones ({', '.join(stats['zones'])}).",
        )
        hist_fig = build_histogram_figure(
            f"Distribution of Daily Totals — {selected_dataset}",
            values=stats["daily_totals"],
            x_title="Daily Total Demand (L/day)",
            y_title="Count (days)",
        )
        render_chart_or_empty(
            hist_fig,
            caption="No statistical significance claims are made; only 100 days of Hostel A baseline observations exist.",
        )

    # D. Grounded observations
    top_zone = (
        max(stats["zone_means"], key=lambda z: z["mean_daily_liters"]) if stats["zone_means"] else None
    )
    if top_zone is not None:
        st.caption(
            f"Summary observation: Across the active filter ({stats['valid_days']} valid days), "
            f"{top_zone['label']} recorded the highest mean daily demand at "
            f"{format_liters(top_zone['mean_daily_liters'])}. "
            + (
                "Because this dataset is synthetic, observed patterns reflect configured generator rules rather than real-world campus causality."
                if is_synthetic
                else "Only 100 days of single-zone observations are present in the original baseline extract."
            )
        )

    # Filtered data table
    render_section_header(
        "Filtered Source Observations",
        caption="Missing observations (e.g., unrecorded baseline rainfall/humidity/occupancy) appear as 'Unavailable'.",
    )
    render_table(
        prepare_consumption_table_rows(filtered),
        column_labels={
            "date": "Date",
            "zone_id": "Zone",
            "zone_name": "Zone Name",
            "demand_liters": "Demand (L)",
            "temperature_c": "Temperature (°C)",
            "rainfall_mm": "Rainfall (mm)",
            "humidity_pct": "Humidity (%)",
            "occupancy_count": "Occupancy",
            "academic_period": "Academic Period",
        },
        caption=f"Showing {len(filtered)} read-only records from {selected_dataset}.",
    )
