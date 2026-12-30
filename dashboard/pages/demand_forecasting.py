"""Page 3 — Demand Forecasting (Stage 3.1 Phase 3B).

Strictly separates four incompatible evaluation contexts:
    1. Original 13-day notebook LSTM (archived subset)
    2. Corrected 20-day baseline — rolling 1-step (Protocol A)
    3. Synthetic 110-day test — rolling 1-step (Protocol A)
    4. Fixed-origin 7-day recursive multi-step (Protocol B)

Read-only over validated Stage 2 outputs; never trains models, never mixes
datasets/protocols, and never turns insufficient 95% conformal intervals into 0.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.charts import (
    build_bar_figure,
    build_forecast_with_band_figure,
    build_histogram_figure,
    build_line_figure,
    render_chart_or_empty,
)
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.services.view_models import build_forecasting_view_model
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_liters,
    format_number,
    format_percent,
)

_CONTEXT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("synthetic_110d_rolling", "Synthetic 110-day test — Rolling 1-step (Protocol A)"),
    ("baseline_20d_rolling", "Corrected 20-day baseline — Rolling 1-step (Protocol A)"),
    ("original_13d_lstm", "Original 13-day notebook LSTM — Archived subset"),
    ("fixed_origin_7d_recursive", "Fixed-origin 7-day recursive — Multi-step (Protocol B)"),
)
_CONTEXT_LABELS: dict[str, str] = dict(_CONTEXT_OPTIONS)


def _format_metric_display_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for r in rows:
        formatted.append(
            {
                "model_name": r.get("model_name"),
                "zone_scope": r.get("zone_scope"),
                "eval_window": r.get("eval_window"),
                "n": r.get("n"),
                "mae_liters": format_number(r.get("mae_liters"), decimals=2),
                "rmse_liters": format_number(r.get("rmse_liters"), decimals=2),
                "r2": format_number(r.get("r2"), decimals=4),
                "mape_percent": format_percent(r.get("mape_percent"), decimals=2),
                "smape_percent": format_percent(r.get("smape_percent"), decimals=2),
                "protocol": r.get("protocol"),
                "source": r.get("source"),
            }
        )
    return formatted


def render(
    *,
    protocol_a_report: dict[str, Any],
    protocol_b_report: dict[str, Any],
    benchmark_status: dict[str, Any],
    uncertainty_report: dict[str, Any],
    model_runs: list[dict[str, Any]],
    forecast_rows: list[dict[str, Any]],
    original_lstm_rows: list[dict[str, Any]] | None = None,
) -> None:
    """Render Page 3 — Demand Forecasting with strict protocol/dataset isolation."""
    import streamlit as st  # type: ignore[import-not-found]

    render_notice(
        "PROTOCOL ISOLATION NOTICE: The four evaluation contexts below use different datasets, "
        "sample sizes, or forecast horizons (13d archived LSTM vs 20d baseline vs 110d synthetic "
        "rolling 1-step vs 7d fixed-origin recursive). Metrics are NEVER compared across contexts.",
        variant="warning",
    )

    col_ctx, col_zone = st.columns([3, 2])
    with col_ctx:
        context_id = st.selectbox(
            "Evaluation context (strictly isolated)",
            options=[k for k, _ in _CONTEXT_OPTIONS],
            format_func=lambda k: _CONTEXT_LABELS[k],
            index=0,
            key="df_context_selector",
        )

    # Probe available zones for the chosen context before rendering zone selector
    probe_vm = build_forecasting_view_model(
        context_id=context_id,
        zone_id=None,
        protocol_a_report=protocol_a_report,
        protocol_b_report=protocol_b_report,
        benchmark_status=benchmark_status,
        uncertainty_report=uncertainty_report,
        model_runs=model_runs,
        forecast_rows=forecast_rows,
        original_lstm_rows=original_lstm_rows,
    )
    avail_zones = probe_vm["available_zones"]
    with col_zone:
        if len(avail_zones) == 1:
            selected_zone = avail_zones[0]
            st.selectbox(
                "Zone / Scope",
                options=avail_zones,
                index=0,
                disabled=True,
                key=f"df_zone_{context_id}",
            )
        else:
            default_idx = 1 if len(avail_zones) > 1 and avail_zones[0] in {"ALL_ZONES", "baseline_100d:Z1"} else 0
            selected_zone = st.selectbox(
                "Zone / Scope",
                options=avail_zones,
                index=default_idx,
                key=f"df_zone_{context_id}",
            )

    vm = build_forecasting_view_model(
        context_id=context_id,
        zone_id=selected_zone,
        protocol_a_report=protocol_a_report,
        protocol_b_report=protocol_b_report,
        benchmark_status=benchmark_status,
        uncertainty_report=uncertainty_report,
        model_runs=model_runs,
        forecast_rows=forecast_rows,
        original_lstm_rows=original_lstm_rows,
    )
    meta = vm["context_meta"]

    render_notice(meta["caveat"], variant="info")

    # Overview KPIs scoped strictly to active context
    metric_rows = vm["metric_rows"]
    primary_row = next(
        (r for r in metric_rows if r.get("model_name") == meta.get("series_model_name")),
        metric_rows[0] if metric_rows else None,
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Executed / Pending Models",
                f"{vm['executed_count']} / {vm['pending_count']}",
                context="Stdlib executed vs awaiting local ML libs",
                provenance="benchmark_status.json",
                status_label="Partial",
                status_tone="warning",
                accent="amber",
            ),
            build_kpi_spec(
                "Evaluation Window",
                str(meta.get("eval_window") or UNAVAILABLE_LABEL),
                context=f"Dataset: {meta['dataset_name']} | Horizon: {meta['horizon_days']}d",
                provenance=str(meta["dataset_name"]),
                status_label="Isolated",
                status_tone="info",
                accent="navy",
            ),
            build_kpi_spec(
                f"Reference MAE ({primary_row['model_name']})" if primary_row else "Reference MAE",
                format_number(primary_row.get("mae_liters"), decimals=2) if primary_row else None,
                unit="L",
                context=f"n = {primary_row.get('n')}" if primary_row else "",
                provenance=str(primary_row.get("source") or "Validated Stage 2") if primary_row else "",
                accent="ocean",
            ),
            build_kpi_spec(
                f"Reference RMSE ({primary_row['model_name']})" if primary_row else "Reference RMSE",
                format_number(primary_row.get("rmse_liters"), decimals=2) if primary_row else None,
                unit="L",
                context=f"R² = {format_number(primary_row.get('r2'), decimals=4)}" if primary_row else "",
                provenance=str(primary_row.get("source") or "Validated Stage 2") if primary_row else "",
                accent="teal",
            ),
        ],
        columns_per_row=4,
    )

    # A. Model execution registry (executed vs pending clearly separated)
    render_section_header(
        "A. Model Execution Registry",
        caption="Pending models require optional packages not installed in this environment and are never shown as evaluated.",
    )
    render_table(
        vm["execution_registry"],
        column_labels={
            "model_name": "Model",
            "execution_group": "Execution Status",
            "status_detail": "Detail",
        },
        caption="Source: data/processed/benchmark_status.json",
    )

    # B. Validated metrics table for the selected evaluation context ONLY
    render_section_header(
        f"B. Validated Metrics — {meta['title']}",
        caption=f"Scope: {meta['zone_scope']} | Window: {meta['eval_window']} | Horizon: {meta['horizon_days']}d",
    )
    render_table(
        _format_metric_display_rows(metric_rows),
        column_labels={
            "model_name": "Model",
            "zone_scope": "Zone Scope",
            "eval_window": "Evaluation Window",
            "n": "n",
            "mae_liters": "MAE (L)",
            "rmse_liters": "RMSE (L)",
            "r2": "R²",
            "mape_percent": "MAPE",
            "smape_percent": "sMAPE",
            "protocol": "Protocol",
            "source": "Source",
        },
        caption="Metrics are read verbatim from Stage 2 validated outputs (no silent recalculation).",
    )

    # C. Actual vs Predicted series chart (+ optional 80% conformal band where valid)
    render_section_header(
        f"C. Actual vs Predicted Series ({meta['series_model_name']})",
        caption=(
            "Shaded 80% split-conformal band shown only where validated per-zone bounds exist. "
            "Missing dates remain gaps (connectgaps=False)."
        ),
    )
    series = vm["series_rows"]
    dates = [r["date"] for r in series]
    actuals = [r.get("actual_liters") for r in series]
    preds = [r.get("predicted_liters") for r in series]
    low80 = [r.get("lower_80_liters") for r in series] if vm["has_uncertainty_band"] else None
    high80 = [r.get("upper_80_liters") for r in series] if vm["has_uncertainty_band"] else None
    series_fig = build_forecast_with_band_figure(
        f"{meta['title']} — {meta['zone_scope']}",
        dates=dates,
        actual_values=actuals,
        predicted_values=preds,
        lower_80_values=low80,
        upper_80_values=high80,
        predicted_label=f"Predicted ({meta['series_model_name']})",
    )
    render_chart_or_empty(
        series_fig,
        caption=(
            "Forecast series source: "
            + (
                "data/baseline/original_lstm_test_predictions.csv"
                if context_id == "original_13d_lstm"
                else "data/processed/benchmark_protocol_b_fixed_origin.json"
                if context_id == "fixed_origin_7d_recursive"
                else "water_intelligence.db:fact_forecast"
            )
        ),
    )

    # D. Protocol B specific: multi-model 7d path & horizon-wise MAE degradation (h1..h7)
    if context_id == "fixed_origin_7d_recursive" and vm["fixed_origin_predictions"]:
        render_section_header(
            "D. Fixed-Origin 7-Day Recursive Paths (All Executed Stdlib Models)",
            caption="All four models generated recursively from the same fixed origin with no future actuals.",
        )
        first_model_preds = next(iter(vm["fixed_origin_predictions"].values()), [])
        h_dates = [p["date"] for p in first_model_preds]
        path_series: dict[str, list[Any]] = {
            "Actual": [p.get("actual") for p in first_model_preds]
        }
        for m_name, p_list in vm["fixed_origin_predictions"].items():
            path_series[m_name] = [p.get("predicted") for p in p_list]
        path_fig = build_line_figure(
            f"Fixed-Origin 7d Forecast Comparison — {meta['dataset_name']} {meta['zone_scope']}",
            x_values=h_dates,
            series=path_series,
            x_title="Target Date (h1–h7)",
            y_title="Water Demand (L/day)",
        )
        render_chart_or_empty(path_fig)

        if vm["horizon_metric_rows"]:
            render_section_header(
                "E. Rolling-Origin Error by Horizon (h1–h7, n=15 origins)",
                caption="Source: benchmark_protocol_b_fixed_origin.json (synthetic zones only).",
            )
            by_model_h: dict[str, dict[str, float | None]] = {}
            for row in vm["horizon_metric_rows"]:
                by_model_h.setdefault(row["model_name"], {})[row["horizon"]] = row.get("mae_liters")
            horizons = ["h1", "h2", "h3", "h4", "h5", "h6", "h7"]
            h_bar_fig = build_bar_figure(
                f"MAE by Forecast Horizon (h1–h7) — {meta['zone_scope']}",
                categories=horizons,
                series={
                    m: [hmap.get(h) for h in horizons]
                    for m, hmap in sorted(by_model_h.items())
                },
                x_title="Horizon Step",
                y_title="MAE (L)",
            )
            render_chart_or_empty(h_bar_fig)
            render_table(
                [
                    {
                        "model_name": r["model_name"],
                        "horizon": r["horizon"],
                        "n_origins": r["n_origins"],
                        "mae_liters": format_number(r.get("mae_liters"), decimals=2),
                        "rmse_liters": format_number(r.get("rmse_liters"), decimals=2),
                        "r2": format_number(r.get("r2"), decimals=4),
                        "smape_percent": format_percent(r.get("smape_percent"), decimals=2),
                    }
                    for r in vm["horizon_metric_rows"]
                ],
                column_labels={
                    "model_name": "Model",
                    "horizon": "Horizon",
                    "n_origins": "n Origins",
                    "mae_liters": "MAE (L)",
                    "rmse_liters": "RMSE (L)",
                    "r2": "R²",
                    "smape_percent": "sMAPE",
                },
            )

    # Residual diagnostics (clearly labelled dashboard-derived)
    err = vm["error_summary"]
    render_section_header(
        "Residual Diagnostics (Dashboard-Derived)",
        caption=(
            "Computed read-only in the dashboard over non-null (actual − predicted) pairs "
            "for the active chart series above; separate from Stage 2 validated summary metrics."
        ),
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Residual Pairs",
                str(err["n_pairs"]),
                provenance="Dashboard-derived · Read-only",
                accent="navy",
            ),
            build_kpi_spec(
                "Mean Residual (Bias)",
                format_liters(err.get("mean_residual_liters"), decimals=1, include_unit=False),
                unit="L",
                provenance="Actual − Predicted",
                accent="ocean",
            ),
            build_kpi_spec(
                "Max |Residual|",
                format_liters(err.get("max_abs_error_liters"), decimals=1, include_unit=False),
                unit="L",
                provenance="Active chart series",
                accent="amber",
            ),
        ],
        columns_per_row=3,
    )
    res_hist = build_histogram_figure(
        f"Residual Distribution (Actual − Predicted) — {meta['zone_scope']}",
        values=err["residuals"],
        x_title="Residual (L)",
        y_title="Count (days)",
    )
    render_chart_or_empty(res_hist, empty_message="No non-null residual pairs available.")

    # Separate Uncertainty Quantification tables: Protocol A vs Protocol B
    render_section_header(
        "Split-Conformal Uncertainty — Protocol A (Rolling 1-Step, n_cal = 110/zone)",
        caption=(
            "Calibrated on validation split (synthetic_2y_5zones). "
            "Both 80% and 95% intervals meet finite distribution-free sample requirements."
        ),
    )
    render_table(
        [
            {
                "zone_id": r["zone_id"],
                "n_calibration": r["n_calibration"],
                "n_test_eval": r["n_test_eval"],
                "cal_cov_80": format_percent(r.get("calibration_coverage_80"), is_fraction=True),
                "test_cov_80": format_percent(r.get("test_coverage_80"), is_fraction=True),
                "half_width_80": format_liters(r.get("half_width_80_liters"), decimals=1),
                "status_95": r.get("status_95"),
                "test_cov_95": format_percent(r.get("test_coverage_95"), is_fraction=True),
                "half_width_95": format_liters(r.get("half_width_95_liters"), decimals=1),
            }
            for r in vm["uncertainty_proto_a_rows"]
        ],
        column_labels={
            "zone_id": "Zone",
            "n_calibration": "n_cal",
            "n_test_eval": "n_test",
            "cal_cov_80": "80% Calibration Cov (in-sample)",
            "test_cov_80": "80% Test Cov",
            "half_width_80": "±80% Half-Width",
            "status_95": "95% Status",
            "test_cov_95": "95% Test Cov",
            "half_width_95": "±95% Half-Width",
        },
        caption="Source: data/processed/uncertainty_intervals.json (Protocol A only).",
    )

    render_section_header(
        "Split-Conformal Uncertainty — Protocol B (Fixed-Origin Multi-Step, n_cal = 15/zone/horizon)",
        caption=(
            f"{vm['protocol_b_95_insufficient_count']}/{vm['protocol_b_total_cells']} cells have 95% status "
            "INSUFFICIENT_CALIBRATION_SAMPLE (n_cal = 15 < required 19). "
            "Unavailable 95% bounds are NEVER replaced with 0 or sample max."
        ),
    )
    render_table(
        [
            {
                "zone_id": r["zone_id"],
                "horizon": r["horizon"],
                "n_calibration": r["n_calibration"],
                "n_test_eval": r["n_test_eval"],
                "cal_cov_80": format_percent(r.get("calibration_coverage_80"), is_fraction=True),
                "test_cov_80": format_percent(r.get("test_coverage_80"), is_fraction=True),
                "half_width_80": format_liters(r.get("half_width_80_liters"), decimals=1),
                "status_95": r.get("status_95"),
                "half_width_95": (
                    format_liters(r.get("half_width_95_liters"), decimals=1)
                    if r.get("half_width_95_liters") is not None
                    else UNAVAILABLE_LABEL
                ),
            }
            for r in vm["uncertainty_proto_b_rows"]
        ],
        column_labels={
            "zone_id": "Zone",
            "horizon": "Horizon",
            "n_calibration": "n_cal",
            "n_test_eval": "n_test",
            "cal_cov_80": "80% Calibration Cov (in-sample)",
            "test_cov_80": "80% Test Cov",
            "half_width_80": "±80% Half-Width",
            "status_95": "95% Status",
            "half_width_95": "±95% Half-Width",
        },
        caption=(
            "Source: data/processed/uncertainty_intervals.json (Protocol B only). "
            "Notice '80% Calibration Cov (in-sample)' reflects calibration-set fit, NOT out-of-sample test coverage."
        ),
    )

    # Deferred interactive what-if forecasting notice
    render_section_header("Interactive What-If Forecasting (Deferred)")
    st.info(vm["what_if_status"])
