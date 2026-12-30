"""AquaMetric — Data-driven Water Resource Intelligence (Streamlit entrypoint).

All eight functional analytical pages are preserved and wired read-only:
    1. Executive Overview (Overview)
    2. Water Consumption (Analytics)
    3. Demand Forecasting (Analytics)
    4. Anomaly Monitoring (Analytics)
    5. Tank & Water Balance (Operations)
    6. Pump & Energy Analytics (Operations)
    7. Optimization Lab (Operations)
    8. Data & Model Transparency (Governance)

Run locally after installing ``requirements.txt``:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import html
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dashboard.components.layout import (  # noqa: E402
    inject_styles,
    render_app_header,
    render_notice,
    render_section_header,
    render_sidebar_navigation,
)
from dashboard.config import (  # noqa: E402
    BRAND_NAME,
    BRAND_TAGLINE,
    PROJECT_DESCRIPTION,
    RELEASE_READINESS_STATUS,
    check_artifacts,
    get_artifact_spec,
)
from dashboard.pages import (  # noqa: E402
    anomaly_monitoring,
    data_model_transparency,
    demand_forecasting,
    executive_overview,
    optimization_lab,
    pump_energy_analytics,
    tank_water_balance,
    water_consumption,
)
from dashboard.services.data_loader import (  # noqa: E402
    ArtifactError,
    CacheKey,
    compute_file_cache_key,
    get_sqlite_table_row_counts,
    load_anomalies,
    load_consumption_rows,
    load_csv_file,
    load_forecasts,
    load_json_file,
    load_model_runs,
)


def _render_placeholder(page: Any) -> None:
    import streamlit as st  # type: ignore[import-not-found]

    render_section_header(
        page.label,
        caption=f"Planned implementation target: {page.phase}",
    )
    st.markdown(
        (
            '<div class="scwi-placeholder">'
            "<p><strong>Placeholder Page — Not Yet Implemented</strong></p>"
            f"<p>{html.escape(page.description)}</p>"
            "<p>This analytical workflow is intentionally deferred to "
            f"<strong>{html.escape(page.phase)}</strong>.</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the AquaMetric Streamlit dashboard with all 8 pages wired read-only."""
    import streamlit as st  # type: ignore[import-not-found]

    @st.cache_data(show_spinner=False)
    def _cached_json(cache_key: CacheKey) -> dict[str, Any]:
        return load_json_file(Path(cache_key[0]))

    @st.cache_data(show_spinner=False)
    def _cached_csv(
        cache_key: CacheKey,
        numeric_columns: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        return load_csv_file(Path(cache_key[0]), numeric_columns=numeric_columns)

    @st.cache_data(show_spinner=False)
    def _cached_consumption(cache_key: CacheKey, dataset_name: str) -> list[dict[str, Any]]:
        return load_consumption_rows(dataset_name, db_path=Path(cache_key[0]))

    @st.cache_data(show_spinner=False)
    def _cached_model_runs(cache_key: CacheKey) -> list[dict[str, Any]]:
        return load_model_runs(db_path=Path(cache_key[0]))

    @st.cache_data(show_spinner=False)
    def _cached_forecasts(cache_key: CacheKey, dataset_name: str) -> list[dict[str, Any]]:
        return load_forecasts(dataset_name, db_path=Path(cache_key[0]))

    @st.cache_data(show_spinner=False)
    def _cached_anomalies(cache_key: CacheKey, dataset_name: str) -> list[dict[str, Any]]:
        return load_anomalies(dataset_name, db_path=Path(cache_key[0]))

    @st.cache_data(show_spinner=False)
    def _cached_row_counts(cache_key: CacheKey) -> dict[str, int]:
        return get_sqlite_table_row_counts(db_path=Path(cache_key[0]))

    def _safe_json(artifact_key: str, *, required: bool = True) -> dict[str, Any] | None:
        spec = get_artifact_spec(artifact_key)
        try:
            return _cached_json(compute_file_cache_key(spec.path))
        except ArtifactError as exc:
            if required:
                st.error(f"Could not load required artifact '{artifact_key}': {exc}")
            return None

    def _safe_csv(
        artifact_key: str,
        *,
        numeric_columns: tuple[str, ...] = (),
    ) -> list[dict[str, Any]] | None:
        spec = get_artifact_spec(artifact_key)
        try:
            return _cached_csv(compute_file_cache_key(spec.path), numeric_columns=numeric_columns)
        except ArtifactError:
            return None

    st.set_page_config(
        page_title=f"{BRAND_NAME} — {BRAND_TAGLINE}",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    selected_page = render_sidebar_navigation()
    render_app_header()

    artifact_status = check_artifacts()
    if not artifact_status["all_required_present"]:
        st.error(
            f"Missing required artifacts: {', '.join(artifact_status['missing_required'])}. "
            "No substitute data has been loaded."
        )
        return

    db_key = compute_file_cache_key(get_artifact_spec("sqlite_db").path)

    if selected_page.page_id == "executive_overview":
        render_section_header(
            "Executive Overview",
            caption=f"Release baseline: {RELEASE_READINESS_STATUS} | {PROJECT_DESCRIPTION}",
            eyebrow="OVERVIEW",
        )
        with st.spinner("Loading validated Stage 2 artifacts..."):
            b_status = _safe_json("benchmark_status")
            anom_rep = _safe_json("anomaly_report")
            s251 = _safe_json("stage_251_tank")
            s252 = _safe_json("stage_252_pump")
            s253 = _safe_json("stage_253_optimization")
            if None in (b_status, anom_rep, s251, s252, s253):
                return
            executive_overview.render(
                baseline_rows=_cached_consumption(db_key, "baseline_100d"),
                synthetic_rows=_cached_consumption(db_key, "synthetic_2y_5zones"),
                benchmark_status=b_status,
                anomaly_report=anom_rep,
                stage_251=s251,
                stage_252=s252,
                stage_253=s253,
            )
        return

    if selected_page.page_id == "water_consumption":
        render_section_header(
            "Water Consumption",
            caption="Isolated historical baseline and synthetic campus consumption exploration.",
            eyebrow="ANALYTICS",
        )
        with st.spinner("Loading consumption records..."):
            water_consumption.render(
                baseline_rows=_cached_consumption(db_key, "baseline_100d"),
                synthetic_rows=_cached_consumption(db_key, "synthetic_2y_5zones"),
            )
        return

    if selected_page.page_id == "demand_forecasting":
        render_section_header(
            "Demand Forecasting",
            caption="Strictly separated evaluation contexts, execution status, and split-conformal uncertainty.",
            eyebrow="ANALYTICS",
        )
        with st.spinner("Loading forecasting benchmarks..."):
            pa_rep = _safe_json("benchmark_protocol_a")
            pb_rep = _safe_json("benchmark_protocol_b")
            b_status = _safe_json("benchmark_status")
            unc_rep = _safe_json("uncertainty_report")
            if None in (pa_rep, pb_rep, b_status, unc_rep):
                return
            combined_forecasts = (
                _cached_forecasts(db_key, "baseline_100d")
                + _cached_forecasts(db_key, "synthetic_2y_5zones")
            )
            lstm_rows = _safe_csv(
                "original_lstm_preds",
                numeric_columns=("actual_liters", "predicted_liters", "residual_liters"),
            )
            demand_forecasting.render(
                protocol_a_report=pa_rep,
                protocol_b_report=pb_rep,
                benchmark_status=b_status,
                uncertainty_report=unc_rep,
                model_runs=_cached_model_runs(db_key),
                forecast_rows=combined_forecasts,
                original_lstm_rows=lstm_rows,
            )
        return

    if selected_page.page_id == "anomaly_monitoring":
        render_section_header(
            "Anomaly Monitoring",
            caption="Binary statistical anomaly flags vs injected synthetic ground-truth events.",
            eyebrow="ANALYTICS",
        )
        with st.spinner("Loading anomaly detection records..."):
            anom_rep = _safe_json("anomaly_report")
            if anom_rep is None:
                return
            anomaly_monitoring.render(
                baseline_consumption=_cached_consumption(db_key, "baseline_100d"),
                synthetic_consumption=_cached_consumption(db_key, "synthetic_2y_5zones"),
                baseline_anomalies=_cached_anomalies(db_key, "baseline_100d"),
                synthetic_anomalies=_cached_anomalies(db_key, "synthetic_2y_5zones"),
                anomaly_report=anom_rep,
            )
        return

    if selected_page.page_id == "tank_water_balance":
        render_section_header(
            "Tank & Water Balance",
            caption="Validated Stage 2.5.1 storage mass balance, reserve thresholds, and ephemeral what-if replay.",
            eyebrow="OPERATIONS",
        )
        with st.spinner("Loading water-balance simulation..."):
            s251 = _safe_json("stage_251_tank")
            if s251 is None:
                return
            tank_water_balance.render(
                stage_251=s251,
                forecast_rows=_cached_forecasts(db_key, "synthetic_2y_5zones"),
            )
        return

    if selected_page.page_id == "pump_energy":
        render_section_header(
            "Pump & Energy Analytics",
            caption="Validated Stage 2.5.2 TOU scheduling, mutually exclusive power methods, and paired post-hoc replay.",
            eyebrow="OPERATIONS",
        )
        with st.spinner("Loading pump and energy analytics..."):
            s252 = _safe_json("stage_252_pump")
            if s252 is None:
                return
            pump_energy_analytics.render(stage_252=s252)
        return

    if selected_page.page_id == "optimization_lab":
        render_section_header(
            "Optimization Lab",
            caption="Validated Stage 2.5.3 dual Pareto fronts, recommendations, and robustness stress tests.",
            eyebrow="OPERATIONS",
        )
        with st.spinner("Loading optimization scenarios..."):
            s253 = _safe_json("stage_253_optimization")
            if s253 is None:
                return
            optimization_lab.render(stage_253=s253)
        return

    if selected_page.page_id == "data_transparency":
        render_section_header(
            "Data & Model Transparency",
            caption="Dataset provenance, execution status, calibration limits, and assumptions audit.",
            eyebrow="GOVERNANCE",
        )
        with st.spinner("Loading provenance and governance audit..."):
            base_meta = _safe_json("baseline_meta")
            syn_meta = _safe_json("synthetic_meta")
            val_rep = _safe_json("data_validation")
            b_status = _safe_json("benchmark_status")
            anom_rep = _safe_json("anomaly_report")
            unc_rep = _safe_json("uncertainty_report")
            s251 = _safe_json("stage_251_tank")
            s252 = _safe_json("stage_252_pump")
            s253 = _safe_json("stage_253_optimization")
            if None in (base_meta, syn_meta, val_rep, b_status, anom_rep, unc_rep, s251, s252, s253):
                return
            data_model_transparency.render(
                baseline_meta=base_meta,
                synthetic_meta=syn_meta,
                features_baseline_meta=_safe_json("features_baseline_meta", required=False),
                features_synthetic_meta=_safe_json("features_synthetic_meta", required=False),
                validation_report=val_rep,
                benchmark_status=b_status,
                model_runs=_cached_model_runs(db_key),
                anomaly_report=anom_rep,
                uncertainty_report=unc_rep,
                stage_251=s251,
                stage_252=s252,
                stage_253=s253,
                db_row_counts=_cached_row_counts(db_key),
            )
        return

    render_notice(
        f"{selected_page.label} is unavailable.",
        variant="info",
    )
    _render_placeholder(selected_page)


if __name__ == "__main__":
    main()
