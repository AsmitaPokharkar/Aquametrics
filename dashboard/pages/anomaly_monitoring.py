"""Page 4 — Anomaly Monitoring (Stage 3.1 Phase 3B).

Strictly separates:
    - ``synthetic_2y_5zones`` (injected ground-truth labels; test split n=550, pos=5)
    - ``baseline_100d`` (NO ground-truth labels; statistical review candidates only)

Maintains a persistent, non-collapsed methodological caveat banner reminding
users that detectors perform binary flagging only (never anomaly-type
classification) and that single test-split events shift recall/precision sharply.
"""

from __future__ import annotations

from typing import Any

from dashboard.components.charts import (
    build_anomaly_timeline_figure,
    build_bar_figure,
    render_chart_or_empty,
)
from dashboard.components.kpi import build_kpi_spec, render_kpi_row
from dashboard.components.layout import render_notice, render_section_header
from dashboard.components.tables import render_table
from dashboard.services.view_models import build_anomaly_monitoring_view_model
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_liters,
    format_number,
    format_percent,
)


def _dataset_label(ds: str) -> str:
    if ds == "baseline_100d":
        return "Original Baseline — 100-day Hostel A (No Ground Truth)"
    return "Expanded Synthetic — 2 years, 5 zones (Injected Labels)"


def render(
    *,
    baseline_consumption: list[dict[str, Any]],
    synthetic_consumption: list[dict[str, Any]],
    baseline_anomalies: list[dict[str, Any]],
    synthetic_anomalies: list[dict[str, Any]],
    anomaly_report: dict[str, Any],
) -> None:
    """Render Page 4 — Anomaly Monitoring with strict dataset isolation."""
    import streamlit as st  # type: ignore[import-not-found]

    # Persistent, NON-COLLAPSED methodological caveat banner
    render_notice(
        "METHODOLOGICAL CAVEAT: Statistical detectors perform binary anomaly flagging only — "
        "they do NOT classify anomaly types (pipe_leak, valve_burst, meter_spike, supply_drop). "
        "On synthetic_2y_5zones, the independent test split contains only 5 injected positives "
        "across 550 zone-days (single missed/false events shift precision/recall substantially). "
        "On baseline_100d, NO ground-truth anomaly labels exist.",
        variant="warning",
    )

    dataset_name = st.radio(
        "Dataset (never combined)",
        options=["synthetic_2y_5zones", "baseline_100d"],
        format_func=_dataset_label,
        horizontal=True,
        key="am_dataset_selector",
    )
    is_synthetic = dataset_name == "synthetic_2y_5zones"
    cons_rows = synthetic_consumption if is_synthetic else baseline_consumption
    anom_rows = synthetic_anomalies if is_synthetic else baseline_anomalies

    executed_detectors = [
        name
        for name, status in anomaly_report.get("detector_status", {}).items()
        if str(status).startswith("EXECUTED")
    ]
    available_zones = sorted({str(r["zone_id"]) for r in cons_rows if r.get("zone_id")}) or ["Z1"]

    col_det, col_zone, col_split = st.columns([2, 1, 1])
    with col_det:
        detector_name = st.selectbox(
            "Detector (executed stdlib only)",
            options=executed_detectors,
            index=executed_detectors.index("regime_conditioned_robust_z")
            if "regime_conditioned_robust_z" in executed_detectors
            else 0,
            key=f"am_detector_{dataset_name}",
        )
    with col_zone:
        zone_id = st.selectbox(
            "Zone (timeline & event log)",
            options=available_zones,
            index=0,
            disabled=len(available_zones) == 1,
            key=f"am_zone_{dataset_name}",
        )
    with col_split:
        split_scope = (
            st.selectbox(
                "Timeline split",
                options=["test", "validation", "train", "full_descriptive"],
                index=0,
                key="am_split_scope",
            )
            if is_synthetic
            else "full_100d_unlabelled"
        )
        if not is_synthetic:
            st.selectbox(
                "Timeline split",
                options=["full_100d_unlabelled"],
                index=0,
                disabled=True,
                key="am_split_base",
            )

    vm = build_anomaly_monitoring_view_model(
        dataset_name=dataset_name,
        detector_name=detector_name,
        zone_id=zone_id,
        split_scope=split_scope,
        consumption_rows=cons_rows,
        anomaly_rows=anom_rows,
        anomaly_report=anomaly_report,
    )

    if not vm["has_ground_truth"]:
        render_notice(vm["ground_truth_notice"], variant="info")

    # A. Detector execution status registry (explicitly flags Isolation Forest as pending)
    render_section_header(
        "A. Detector Execution Status Registry",
        caption="Pending detectors (e.g., Isolation Forest) require scikit-learn and are NOT evaluated here.",
    )
    render_table(
        vm["detector_registry"],
        column_labels={
            "detector_name": "Detector",
            "execution_group": "Execution Status",
            "status_detail": "Detail / Parameters",
        },
        caption="Source: data/processed/anomaly_detection_report.json",
    )

    # B. KPIs (strictly distinct: records, detector flags, ground truth, metrics)
    kpis = vm["kpis"]
    render_section_header(
        "B. Evaluation KPIs"
        + (
            " — Independent Test Split (Z1–Z5, 2025-09-12 to 2025-12-30)"
            if is_synthetic
            else " — Unlabelled Baseline Candidates (Z1)"
        ),
        caption=(
            f"Active detector: {vm['active_detector']} | "
            + (
                f"Row-level confusion matrix cross-check vs report: "
                f"{'EXACT MATCH' if vm['row_level_cm_match'] else 'MISMATCH'}"
                if is_synthetic
                else "No ground truth exists for precision/recall calculation."
            )
        ),
    )
    render_kpi_row(
        [
            build_kpi_spec(
                "Evaluated Records",
                str(kpis["evaluated_records"]),
                provenance=dataset_name,
                accent="navy",
            ),
            build_kpi_spec(
                "Detector Flags (Binary)",
                str(kpis["detector_flags"]),
                provenance=vm["active_detector"],
                status_label="Binary Flag",
                status_tone="warning",
                accent="amber",
            ),
            build_kpi_spec(
                "Injected Ground Truth",
                str(kpis["injected_ground_truth"]) if kpis["injected_ground_truth"] is not None else None,
                context="n=5 positives on test split" if is_synthetic else "Not recorded in baseline",
                provenance="anomaly_detection_report.json",
                accent="crimson" if is_synthetic else "amber",
            ),
            build_kpi_spec(
                "FPR",
                format_percent(kpis["false_positive_rate"], is_fraction=True)
                if kpis["false_positive_rate"] is not None
                else None,
                context="False Positive Rate" if is_synthetic else "No ground truth",
                provenance="anomaly_detection_report.json",
                accent="ocean",
            ),
        ],
        columns_per_row=4,
    )
    if is_synthetic:
        cm = kpis["confusion_matrix"] or {}
        render_kpi_row(
            [
                build_kpi_spec(
                    "TP / FP / FN / TN",
                    f"{cm.get('tp')} / {cm.get('fp')} / {cm.get('fn')} / {cm.get('tn')}",
                    context="Row-level verified across 550 test zone-days",
                    provenance="Verified match" if vm["row_level_cm_match"] else "Check mismatch",
                    status_label="Exact Match" if vm["row_level_cm_match"] else "Mismatch",
                    status_tone="nominal" if vm["row_level_cm_match"] else "critical",
                    accent="teal" if vm["row_level_cm_match"] else "crimson",
                ),
                build_kpi_spec(
                    "Precision",
                    format_percent(kpis["precision"], is_fraction=True),
                    context="TP / (TP + FP)",
                    provenance="Test split · n=5 positives",
                    accent="ocean",
                ),
                build_kpi_spec(
                    "Recall",
                    format_percent(kpis["recall"], is_fraction=True),
                    context="TP / (TP + FN), n=5 positives",
                    provenance="Test split · n=5 positives",
                    accent="teal",
                ),
                build_kpi_spec(
                    "F1 Score",
                    format_number(kpis["f1_score"], decimals=4),
                    context="Small-sample sensitive (n=5)",
                    provenance="Test split · n=5 positives",
                    status_label="Small n",
                    status_tone="warning",
                    accent="amber",
                ),
            ],
            columns_per_row=4,
        )
        col_cm_viz, col_cm_note = st.columns([2, 3])
        with col_cm_viz:
            st.markdown(
                (
                    '<div class="am-cm-grid">'
                    f'<div class="am-cm-cell tp"><div class="am-cm-title">True Positives (TP)</div>'
                    f'<div class="am-cm-value">{cm.get("tp")}</div><div class="am-cm-note">Injected &amp; flagged</div></div>'
                    f'<div class="am-cm-cell fp"><div class="am-cm-title">False Positives (FP)</div>'
                    f'<div class="am-cm-value">{cm.get("fp")}</div><div class="am-cm-note">Normal flagged</div></div>'
                    f'<div class="am-cm-cell fn"><div class="am-cm-title">False Negatives (FN)</div>'
                    f'<div class="am-cm-value">{cm.get("fn")}</div><div class="am-cm-note">Injected &amp; missed</div></div>'
                    f'<div class="am-cm-cell tn"><div class="am-cm-title">True Negatives (TN)</div>'
                    f'<div class="am-cm-value">{cm.get("tn")}</div><div class="am-cm-note">Normal unflagged</div></div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
        with col_cm_note:
            st.caption(
                "Visual confusion matrix for the active binary detector across 550 independent test zone-days "
                "(2025-09-12 to 2025-12-30). Because only 5 synthetic positives appear in the test split, "
                "a single missed or falsely flagged event swings recall and precision sharply."
            )

    # C. Gap-preserving timeline with distinct markers for observed, binary flag, and truth
    render_section_header(
        f"C. Zone Anomaly Timeline — {vm['selected_zone']} ({vm['split_scope']})",
        caption="Observed demand line preserves missing intervals (connectgaps=False); markers distinguish binary flags vs injected truth.",
    )
    t_rows = vm["timeline_rows"]
    t_dates = [r["date"] for r in t_rows]
    t_vals = [r["demand_liters"] for r in t_rows]
    flag_pts = [(r["date"], r["demand_liters"]) for r in t_rows if r["is_flagged"] == 1 and r["demand_liters"] is not None]
    truth_pts = [(r["date"], r["demand_liters"]) for r in t_rows if r.get("is_injected_anomaly") == 1 and r["demand_liters"] is not None]
    t_fig = build_anomaly_timeline_figure(
        f"{vm['selected_zone']} Demand with {vm['active_detector']} Flags"
        + (" & Injected Truth" if is_synthetic else " (Unlabelled Candidates)"),
        dates=t_dates,
        demand_values=t_vals,
        flagged_dates=[p[0] for p in flag_pts],
        flagged_values=[p[1] for p in flag_pts],
        truth_dates=[p[0] for p in truth_pts] if is_synthetic else (),
        truth_values=[p[1] for p in truth_pts] if is_synthetic else (),
    )
    render_chart_or_empty(
        t_fig,
        caption="Source: water_intelligence.db (fact_consumption + fact_anomaly, read-only).",
    )

    if is_synthetic:
        # D. Detector comparison table (test split only)
        render_section_header(
            "D. Detector Comparison — Independent Test Split (550 zone-days, 5 positives)",
            caption="Source: data/processed/anomaly_detection_report.json.",
        )
        render_table(
            [
                {
                    "detector": r["detector"],
                    "flagged_count": r["flagged_count"],
                    "tp": r["tp"],
                    "fp": r["fp"],
                    "fn": r["fn"],
                    "tn": r["tn"],
                    "precision": format_percent(r["precision"], is_fraction=True),
                    "recall": format_percent(r["recall"], is_fraction=True),
                    "f1_score": format_number(r["f1_score"], decimals=4),
                    "fpr": format_percent(r["false_positive_rate"], is_fraction=True),
                }
                for r in vm["detector_comparison_rows"]
            ],
            column_labels={
                "detector": "Detector",
                "flagged_count": "Flags",
                "tp": "TP",
                "fp": "FP",
                "fn": "FN",
                "tn": "TN",
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1",
                "fpr": "FPR",
            },
        )

        # E. Injected ground-truth category distribution DISTINCT from per-category binary recall
        render_section_header(
            "E. Injected Synthetic Category Distribution (Ground Truth Only)",
            caption=(
                "Counts of synthetic events injected by the data generator across splits. "
                "Statistical detectors do NOT classify anomaly types."
            ),
        )
        dist_rows = vm["injected_distribution_rows"]
        dist_fig = build_bar_figure(
            "Injected Synthetic Anomaly Counts by Split and Category",
            categories=[r["anomaly_type"] for r in dist_rows],
            series={
                "Train (14)": [r["train_count"] for r in dist_rows],
                "Validation (5)": [r["validation_count"] for r in dist_rows],
                "Test (5)": [r["test_count"] for r in dist_rows],
            },
            x_title="Injected Category (Generator Label)",
            y_title="Event Count (zone-days)",
        )
        render_chart_or_empty(dist_fig)
        render_table(
            dist_rows,
            column_labels={
                "anomaly_type": "Injected Category",
                "train_count": "Train",
                "validation_count": "Validation",
                "test_count": "Test",
                "total_count": "Total",
            },
        )

        render_section_header(
            f"F. Binary Flag Coverage by Injected Category — {vm['active_detector']} (Test Split)",
            caption=(
                "Shows whether the detector's binary flag fired on each injected test event category. "
                "This does NOT mean the detector predicted or classified the category name."
            ),
        )
        render_table(
            [
                {
                    "anomaly_type": r["anomaly_type"],
                    "test_total": r["test_total"],
                    "detected_by_binary_flag": r["detected_by_binary_flag"],
                    "recall": format_percent(r["recall"], is_fraction=True),
                    "note": r["note"],
                }
                for r in vm["per_category_recall_rows"]
            ],
            column_labels={
                "anomaly_type": "Injected Category",
                "test_total": "Test Positives",
                "detected_by_binary_flag": "Flagged (Binary)",
                "recall": "Category Recall",
                "note": "Scope Note",
            },
        )
    else:
        render_section_header(
            "D. Baseline Candidate Counts by Detector (Unlabelled)",
            caption="Counts only — baseline_100d has no ground-truth anomaly labels.",
        )
        render_table(
            [
                {"detector": det, "candidate_count": cnt}
                for det, cnt in vm["candidate_counts_by_detector"].items()
            ],
            column_labels={
                "detector": "Detector",
                "candidate_count": "Candidate Flags",
            },
        )

    # Event log table for active zone & split
    render_section_header(
        f"Flagged & Ground-Truth Events — {vm['selected_zone']} ({vm['split_scope']})",
        caption="Missing values appear as 'Unavailable'; ground-truth columns stay unlabelled on baseline_100d.",
    )
    event_cols = (
        {
            "date": "Date",
            "outcome": "Outcome",
            "demand_liters": "Demand (L)",
            "expected_liters": "Expected (L)",
            "score": "Score",
            "severity": "Severity",
            "anomaly_type": "Injected Category",
            "reason": "Detector Reason",
        }
        if is_synthetic
        else {
            "date": "Date",
            "demand_liters": "Demand (L)",
            "expected_liters": "Expected (L)",
            "score": "Score",
            "severity": "Severity",
            "reason": "Detector Reason",
        }
    )
    display_events = [
        {
            **r,
            "demand_liters": format_liters(r.get("demand_liters"), include_unit=False),
            "expected_liters": format_liters(r.get("expected_liters"), include_unit=False),
            "score": format_number(r.get("score"), decimals=3) if r.get("score") is not None else UNAVAILABLE_LABEL,
        }
        for r in vm["flagged_table_rows"]
    ]
    render_table(
        display_events,
        column_labels=event_cols,
        empty_message="No flagged or injected events in the selected zone and split.",
    )
