"""Page 8 — Data & Model Transparency (Stage 3.1 Phase 3A).

Makes data provenance, model execution status, separated forecast evaluation
windows, conformal calibration limits (including all 35 unavailable Protocol B
95% entries), small-sample anomaly caveats, and simulation assumptions auditable.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.config import RELEASE_READINESS_STATUS
from dashboard.services.view_models import build_transparency_registry_vm
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_liters,
    format_number,
    format_percent,
)


def render(
    *,
    baseline_meta: dict[str, Any],
    synthetic_meta: dict[str, Any],
    features_baseline_meta: dict[str, Any] | None,
    features_synthetic_meta: dict[str, Any] | None,
    validation_report: dict[str, Any],
    benchmark_status: dict[str, Any],
    model_runs: list[dict[str, Any]],
    anomaly_report: dict[str, Any],
    uncertainty_report: dict[str, Any],
    stage_251: dict[str, Any],
    stage_252: dict[str, Any],
    stage_253: dict[str, Any],
    db_row_counts: dict[str, int],
) -> None:
    """Render auditable Data & Model Transparency page."""
    import streamlit as st  # type: ignore[import-not-found]

    vm = build_transparency_registry_vm(
        baseline_meta=baseline_meta,
        synthetic_meta=synthetic_meta,
        features_baseline_meta=features_baseline_meta,
        features_synthetic_meta=features_synthetic_meta,
        validation_report=validation_report,
        benchmark_status=benchmark_status,
        model_runs=model_runs,
        anomaly_report=anomaly_report,
        uncertainty_report=uncertainty_report,
        stage_251=stage_251,
        stage_252=stage_252,
        stage_253=stage_253,
        db_row_counts=db_row_counts,
    )

    render_notice(
        (
            f"Release-Readiness Baseline (Stage 2.6): {RELEASE_READINESS_STATUS}. "
            "Validation report all_passed="
            f"{vm['validation_passed']}. All multi-zone datasets and operational parameters are "
            "synthetic or assumed illustrative inputs — no real-world campus meter records exist."
        ),
        variant="info",
    )

    unavailable_95_count = sum(
        1 for r in vm["uncertainty_proto_b_rows"] if r.get("half_width_95_liters") is None
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Registered Datasets",
                str(len(vm["dataset_registry"])),
                context="Baseline, synthetic & Stage 2 artifacts",
                provenance="ARTIFACT_REGISTRY",
                status_label="Audited",
                status_tone="nominal",
                accent="navy",
            ),
            build_kpi_spec(
                "Separated Protocols",
                str(len(vm["model_runs_by_protocol"])),
                context="Never pooled across windows or horizons",
                provenance="fact_model_runs · SQLite",
                status_label="Isolated",
                status_tone="info",
                accent="ocean",
            ),
            build_kpi_spec(
                "Protocol B 95% Unavailable",
                f"{unavailable_95_count} / {len(vm['uncertainty_proto_b_rows'])}",
                context="INSUFFICIENT_CALIBRATION_SAMPLE (n_cal = 15)",
                provenance="uncertainty_intervals.json",
                status_label="Limit Noted",
                status_tone="warning",
                accent="amber",
            ),
            build_kpi_spec(
                "Validation Gate",
                "Passed" if vm["validation_passed"] else "Review",
                context="Stage 1 raw dataset integrity check",
                provenance="data_validation_report.json",
                status_label="Nominal" if vm["validation_passed"] else "Check",
                status_tone="nominal" if vm["validation_passed"] else "warning",
                accent="teal" if vm["validation_passed"] else "amber",
            ),
        ],
        columns_per_row=4,
    )

    # 1. Dataset Registry & Provenance
    render_section_header(
        "Dataset Registry & Provenance",
        caption="Distinguishes original project baseline, synthetic data, derived features, and assumption-based outputs.",
    )
    render_table(
        vm["dataset_registry"],
        column_labels={
            "dataset_id": "Dataset / Artifact",
            "classification": "Classification",
            "source": "Source File / Table",
            "date_range": "Date Coverage",
            "records": "Records",
            "zones": "Zones",
            "caveats": "Caveats",
        },
    )

    # 2. Model & Detector Execution Registry
    render_section_header(
        "Model, Detector & Simulation Execution Registry",
        caption="Populated directly from benchmark_status.json and anomaly_detection_report.json.",
    )
    render_table(
        vm["execution_registry"],
        column_labels={
            "component": "Model / Component",
            "category": "Category",
            "execution_group": "Execution Status",
            "status_detail": "Exact Status Detail",
        },
        caption=(
            "Optional Python package availability: "
            + ", ".join(
                f"{pkg}={'installed' if ok else 'not installed'}"
                for pkg, ok in vm["ml_package_availability"].items()
            )
        ),
    )

    # 3. Separated Forecast Metric Tables (never mix evaluation windows!)
    render_section_header(
        "Forecast Metric Transparency (Separated by Protocol & Window)",
        caption="Metrics from different datasets, horizons, or test periods are never pooled or ranked together.",
    )
    for (ds, split_lbl, horizon), rows in sorted(vm["model_runs_by_protocol"].items()):
        st.markdown(f"**{ds} · `{split_lbl}` · Horizon `h={horizon}d`**")
        formatted_rows = [
            {
                "model_name": r.get("model_name"),
                "zone_scope": r.get("zone_scope"),
                "n_samples": r.get("n_samples"),
                "mae": format_liters(r.get("mae_liters"), decimals=2),
                "rmse": format_liters(r.get("rmse_liters"), decimals=2),
                "r2": format_number(r.get("r2"), decimals=4),
                "mape": format_percent(r.get("mape_percent")),
                "smape": format_percent(r.get("smape_percent")),
            }
            for r in rows
        ]
        render_table(
            formatted_rows,
            column_labels={
                "model_name": "Model",
                "zone_scope": "Zone Scope",
                "n_samples": "n",
                "mae": "MAE",
                "rmse": "RMSE",
                "r2": "R²",
                "mape": "MAPE",
                "smape": "sMAPE",
            },
        )

    # 4. Uncertainty & Calibration Transparency
    render_section_header(
        "Uncertainty & Conformal Calibration Transparency",
        caption=(
            f"Minimum split-conformal calibration sample sizes: "
            f"80% -> n_cal >= {vm['uncertainty_min_n_cal'].get('80_percent')}, "
            f"95% -> n_cal >= {vm['uncertainty_min_n_cal'].get('95_percent')}."
        ),
    )
    st.markdown("**Protocol A (Rolling 1-Step, n_cal = 110 per zone)**")
    pa_formatted = [
        {
            "zone_id": r["zone_id"],
            "n_cal": r["n_calibration"],
            "n_test": r["n_test_eval"],
            "cal_cov_80": format_percent(r["cal_cov_80"], is_fraction=True),
            "test_cov_80": format_percent(r["test_cov_80"], is_fraction=True),
            "hw_80": format_liters(r["half_width_80_liters"], decimals=2),
            "status_95": r["status_95"],
            "test_cov_95": format_percent(r["test_cov_95"], is_fraction=True),
            "hw_95": format_liters(r["half_width_95_liters"], decimals=2),
        }
        for r in vm["uncertainty_proto_a_rows"]
    ]
    render_table(
        pa_formatted,
        column_labels={
            "zone_id": "Zone",
            "n_cal": "n_cal",
            "n_test": "n_test",
            "cal_cov_80": "80% Calibration Cov (in-sample)",
            "test_cov_80": "80% Test Cov",
            "hw_80": "80% Half-Width",
            "status_95": "95% Status",
            "test_cov_95": "95% Test Cov",
            "hw_95": "95% Half-Width",
        },
    )

    st.markdown("**Protocol B (Fixed-Origin Recursive h=1..7, n_cal = 15 weekly origins)**")
    render_notice(
        (
            "All 35 Protocol B 95% conformal intervals are unavailable (INSUFFICIENT_CALIBRATION_SAMPLE): "
            "exact finite-sample rank requires 16 ordered calibration residuals, while only 15 are available. "
            "Values are never clamped to a sample maximum. '80% Calibration Cov (in-sample)' reflects the "
            "calibration fit itself, NOT independent validation performance."
        ),
        variant="warning",
    )
    pb_formatted = [
        {
            "zone_id": r["zone_id"],
            "horizon": r["horizon"],
            "n_cal": r["n_calibration"],
            "n_test": r["n_test_eval"],
            "cal_cov_80": format_percent(r["calibration_coverage_80"], is_fraction=True),
            "test_cov_80": format_percent(r["test_coverage_80"], is_fraction=True),
            "avg_width_80": format_liters(r["avg_width_80_liters"], decimals=2),
            "status_95": r["status_95"],
            "hw_95": (
                UNAVAILABLE_LABEL
                if r["half_width_95_liters"] is None
                else format_liters(r["half_width_95_liters"], decimals=2)
            ),
        }
        for r in vm["uncertainty_proto_b_rows"]
    ]
    render_table(
        pb_formatted,
        column_labels={
            "zone_id": "Zone",
            "horizon": "Horizon",
            "n_cal": "n_cal",
            "n_test": "n_test",
            "cal_cov_80": "80% Calibration Cov (in-sample)",
            "test_cov_80": "80% Test Cov",
            "avg_width_80": "Avg 80% Width",
            "status_95": "95% Status",
            "hw_95": "95% Half-Width",
        },
        caption="Small-sample warning applies to all 35 cells (n_test = 15). Intervals do not guarantee simultaneous full-horizon coverage.",
    )

    # 5. Anomaly Detection Transparency
    render_section_header(
        "Anomaly Detection Transparency (Primary Test Split)",
        caption="Anomaly labels are stripped before detector execution; full-dataset metrics remain descriptive only.",
    )
    anom_formatted = [
        {
            "detector": r["detector"],
            "dataset": r["dataset"],
            "split": r["split"],
            "n_eval": r["n_evaluated"],
            "pos_truth": r["positive_truth"],
            "flagged": r["flagged"],
            "precision": format_number(r["precision"], decimals=4),
            "recall": format_number(r["recall"], decimals=4),
            "f1": format_number(r["f1_score"], decimals=4),
            "fpr": format_number(r["fpr"], decimals=4),
        }
        for r in vm["anomaly_test_rows"]
    ]
    render_table(
        anom_formatted,
        column_labels={
            "detector": "Detector",
            "dataset": "Dataset",
            "split": "Evaluation Split",
            "n_eval": "n_eval",
            "pos_truth": "Injected Positives",
            "flagged": "Flagged",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "fpr": "FPR",
        },
        caption=(
            f"Sample-size caveat: {vm['anomaly_sample_warning']} "
            "Synthetic anomaly performance must not be generalized to real campus incidents."
        ),
    )

    # 6. Simulation & Optimization Provenance
    render_section_header(
        "Simulation & Optimization Provenance",
        caption="All infrastructure, tariff, and emission values are illustrative assumptions; optimization is heuristic, not globally optimal.",
    )
    sp = vm["simulation_provenance"]
    opt_vm = vm["optimization_summary"]
    prov_rows = [
        {"item": "Tank Water Balance Equation", "value": sp["tank_equation"]},
        {"item": "Pump Power Calculation", "value": sp["pump_power_note"]},
        {"item": "Optimization Method", "value": sp["opt_method"]},
        {"item": "Global Optimality Claimed?", "value": "No (finite deterministic grid search)"},
        {"item": "Point-Forecast Recommendation", "value": opt_vm["point_forecast_recommendation"].value},
        {"item": "Robustness-Aware Recommendation", "value": opt_vm["robust_balanced_recommendation"].value},
        {"item": "Oracle Benchmark Isolation", "value": "Excluded from candidate pool, Pareto fronts, and recommendations"},
        {"item": "SQLite fact_pumping_plan rows", "value": str(sp["db_row_counts"].get("fact_pumping_plan", 0)) + " (Stages 2.5.1–2.5.3 persisted in JSON)"},
    ]
    render_table(prov_rows, column_labels={"item": "Provenance Item", "value": "Validated Specification"})
