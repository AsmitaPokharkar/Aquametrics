"""Centralized dashboard configuration, artifact registry, and presentation defaults.

Pure Python standard library module (no Streamlit, Pandas, or Plotly imports).
All filesystem paths resolve relative to the repository root derived from this
file's location, never from the caller's current working directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from water_intelligence.config import (
    BASELINE_DIR,
    DATA_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_OPERATIONS,
    DEFAULT_ZONES,
    PROCESSED_DIR,
    ROOT_DIR,
    SYNTHETIC_DIR,
)

DASHBOARD_DIR: Path = Path(__file__).resolve().parent
STYLES_CSS_PATH: Path = DASHBOARD_DIR / "styles" / "main.css"
ORIGINAL_CHECKSUMS_PATH: Path = ROOT_DIR / "docs" / "ORIGINAL_CHECKSUMS.sha256"
STAGE_2_6_REPORT_PATH: Path = ROOT_DIR / "docs" / "STAGE_2_6_VALIDATION_REPORT.md"

BRAND_NAME: str = "AquaMetrics"
BRAND_TAGLINE: str = "AI-Based Water Demand Forecasting"
BRAND_VERSION: str = "v1.0 · Read-Only Prototype"

PROJECT_TITLE: str = "AquaMetrics"
PROJECT_SUBTITLE: str = "AI-Based Water Demand Forecasting"
PROJECT_DESCRIPTION: str = (
    "An AI-powered campus water intelligence platform for demand forecasting, "
    "anomaly detection, consumption analytics, tank management, pump-energy "
    "analysis, and resource optimization. Original Hostel A baseline and "
    "expanded 5-zone synthetic data are strictly separated and explicitly labelled."
)
DATA_DISCLAIMER: str = (
    "ILLUSTRATIVE / PORTFOLIO DATA ONLY — Combines the original 100-day Hostel A "
    "notebook baseline and a synthetic 2-year, 5-zone dataset with assumed "
    "infrastructure, tariff, and emission parameters. Contains no real-world "
    "campus meter measurements."
)
RELEASE_READINESS_STATUS: str = "READY WITH DOCUMENTED LIMITATIONS"

CURRENCY_SYMBOL: str = "₹"
CURRENCY_CODE: str = "INR"

PALETTE: dict[str, str] = {
    "navy": "#0B1F33",
    "navy_mid": "#132D47",
    "steel_blue": "#176B87",
    "ocean": "#176B87",
    "teal": "#13B8A6",
    "teal_text": "#0F766E",
    "ice": "#EAF4F7",
    "amber": "#E5A000",
    "amber_text": "#9A6700",
    "crimson": "#C83E4D",
    "bg": "#F5F8FA",
    "surface": "#FFFFFF",
    "border": "#DCE6EC",
    "border_strong": "#C4D3DC",
    "text_primary": "#172B3A",
    "text_muted": "#718096",
    "grid": "#E6EEF2",
}

NAV_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("OVERVIEW", ("executive_overview",)),
    ("ANALYTICS", ("water_consumption", "demand_forecasting", "anomaly_monitoring")),
    ("OPERATIONS", ("tank_water_balance", "pump_energy", "optimization_lab")),
    ("GOVERNANCE", ("data_transparency",)),
)

DISPLAY_DEFAULTS: dict[str, Any] = {
    "default_dataset": "synthetic_2y_5zones",
    "liters_decimals": 0,
    "kiloliters_decimals": 2,
    "energy_decimals": 2,
    "currency_decimals": 2,
    "co2_decimals": 2,
    "percent_decimals": 2,
    "date_format": "%Y-%m-%d",
    "unavailable_label": "Unavailable",
    "unrecorded_label": "Not recorded",
}


@dataclass(frozen=True)
class ArtifactSpec:
    """Metadata descriptor for a validated repository artifact."""

    key: str
    path: Path
    kind: str  # "sqlite" | "json" | "csv" | "markdown" | "css"
    required: bool
    description: str


@dataclass(frozen=True)
class PageSpec:
    """Registry entry for a planned dashboard navigation page."""

    page_id: str
    label: str
    order: int
    description: str
    phase: str


ARTIFACT_REGISTRY: dict[str, ArtifactSpec] = {
    "sqlite_db": ArtifactSpec(
        key="sqlite_db",
        path=DEFAULT_DB_PATH,
        kind="sqlite",
        required=True,
        description="Read-only SQLite star-schema analytical database.",
    ),
    "baseline_csv": ArtifactSpec(
        key="baseline_csv",
        path=BASELINE_DIR / "hostel_a_baseline_100d.csv",
        kind="csv",
        required=True,
        description="Original 100-day Hostel A (Z1) baseline dataset.",
    ),
    "baseline_meta": ArtifactSpec(
        key="baseline_meta",
        path=BASELINE_DIR / "baseline_metadata.json",
        kind="json",
        required=True,
        description="Baseline extraction provenance and summary metadata.",
    ),
    "original_lstm_preds": ArtifactSpec(
        key="original_lstm_preds",
        path=BASELINE_DIR / "original_lstm_test_predictions.csv",
        kind="csv",
        required=False,
        description="Archived 13-day original notebook LSTM test predictions.",
    ),
    "synthetic_csv": ArtifactSpec(
        key="synthetic_csv",
        path=SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv",
        kind="csv",
        required=True,
        description="Expanded 2-year, 5-zone synthetic consumption dataset.",
    ),
    "synthetic_meta": ArtifactSpec(
        key="synthetic_meta",
        path=SYNTHETIC_DIR / "synthetic_metadata.json",
        kind="json",
        required=True,
        description="Synthetic generator seed, assumptions, and anomaly metadata.",
    ),
    "data_validation": ArtifactSpec(
        key="data_validation",
        path=PROCESSED_DIR / "data_validation_report.json",
        kind="json",
        required=True,
        description="Stage 1 raw dataset validation report.",
    ),
    "eda_baseline": ArtifactSpec(
        key="eda_baseline",
        path=PROCESSED_DIR / "eda_baseline_100d.json",
        kind="json",
        required=True,
        description="Stage 2.1 EDA summary for baseline_100d.",
    ),
    "eda_synthetic": ArtifactSpec(
        key="eda_synthetic",
        path=PROCESSED_DIR / "eda_synthetic_2y_5zones.json",
        kind="json",
        required=True,
        description="Stage 2.1 EDA summary for synthetic_2y_5zones.",
    ),
    "features_baseline_meta": ArtifactSpec(
        key="features_baseline_meta",
        path=PROCESSED_DIR / "features_baseline_100d_meta.json",
        kind="json",
        required=False,
        description="Stage 2.2 feature metadata for baseline_100d.",
    ),
    "features_synthetic_meta": ArtifactSpec(
        key="features_synthetic_meta",
        path=PROCESSED_DIR / "features_synthetic_2y_5zones_meta.json",
        kind="json",
        required=False,
        description="Stage 2.2 feature metadata for synthetic_2y_5zones.",
    ),
    "benchmark_protocol_a": ArtifactSpec(
        key="benchmark_protocol_a",
        path=PROCESSED_DIR / "benchmark_protocol_a_rolling_1step.json",
        kind="json",
        required=True,
        description="Stage 2.3 Protocol A (rolling one-step-ahead) benchmark report.",
    ),
    "benchmark_protocol_b": ArtifactSpec(
        key="benchmark_protocol_b",
        path=PROCESSED_DIR / "benchmark_protocol_b_fixed_origin.json",
        kind="json",
        required=True,
        description="Stage 2.3 Protocol B (fixed-origin multi-step) benchmark report.",
    ),
    "benchmark_status": ArtifactSpec(
        key="benchmark_status",
        path=PROCESSED_DIR / "benchmark_status.json",
        kind="json",
        required=True,
        description="Model execution and optional ML dependency status.",
    ),
    "anomaly_report": ArtifactSpec(
        key="anomaly_report",
        path=PROCESSED_DIR / "anomaly_detection_report.json",
        kind="json",
        required=True,
        description="Stage 2.4 zone-isolated anomaly detection report.",
    ),
    "uncertainty_report": ArtifactSpec(
        key="uncertainty_report",
        path=PROCESSED_DIR / "uncertainty_intervals.json",
        kind="json",
        required=True,
        description="Stage 2.4 split-conformal forecast uncertainty report.",
    ),
    "stage_251_tank": ArtifactSpec(
        key="stage_251_tank",
        path=PROCESSED_DIR / "tank_water_balance_stage_251.json",
        kind="json",
        required=True,
        description="Stage 2.5.1 tank capacity and daily water-balance report.",
    ),
    "stage_252_pump": ArtifactSpec(
        key="stage_252_pump",
        path=PROCESSED_DIR / "pump_scheduling_stage_252.json",
        kind="json",
        required=True,
        description="Stage 2.5.2 pump scheduling, energy, cost, and CO2 report.",
    ),
    "stage_253_optimization": ArtifactSpec(
        key="stage_253_optimization",
        path=PROCESSED_DIR / "integrated_optimization_stage_253.json",
        kind="json",
        required=True,
        description="Stage 2.5.3 integrated optimization and robustness report.",
    ),
    "stage_2_6_report": ArtifactSpec(
        key="stage_2_6_report",
        path=STAGE_2_6_REPORT_PATH,
        kind="markdown",
        required=False,
        description="Stage 2.6 end-to-end validation and release-readiness report.",
    ),
    "styles_css": ArtifactSpec(
        key="styles_css",
        path=STYLES_CSS_PATH,
        kind="css",
        required=False,
        description="Dashboard stylesheet.",
    ),
}

PLANNED_PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        page_id="executive_overview",
        label="Executive Overview",
        order=1,
        description="High-level water, forecast, anomaly, energy, and optimization summary.",
        phase="Phase 3A",
    ),
    PageSpec(
        page_id="water_consumption",
        label="Water Consumption",
        order=2,
        description="Daily/weekly/monthly trends, calendar patterns, and zone comparisons.",
        phase="Phase 3A",
    ),
    PageSpec(
        page_id="demand_forecasting",
        label="Demand Forecasting",
        order=3,
        description="Protocol A vs Protocol B benchmarks, archived 13d LSTM, and uncertainty bands.",
        phase="Phase 3B",
    ),
    PageSpec(
        page_id="anomaly_monitoring",
        label="Anomaly Monitoring",
        order=4,
        description="Statistical anomaly candidates vs injected synthetic test-split events.",
        phase="Phase 3B",
    ),
    PageSpec(
        page_id="tank_water_balance",
        label="Tank & Water Balance",
        order=5,
        description="Daily storage mass balance, reserve floor, overflow, and unmet demand.",
        phase="Phase 3C",
    ),
    PageSpec(
        page_id="pump_energy",
        label="Pump & Energy Analytics",
        order=6,
        description="TOU pump scheduling, kWh/INR/CO2, and paired post-hoc replay trade-offs.",
        phase="Phase 3C",
    ),
    PageSpec(
        page_id="optimization_lab",
        label="Optimization Lab",
        order=7,
        description="Dual Pareto fronts, feasibility classes, and robustness-aware recommendation.",
        phase="Phase 3C",
    ),
    PageSpec(
        page_id="data_transparency",
        label="Data & Model Transparency",
        order=8,
        description="Provenance, missingness, dependency status, calibration limits, and caveats.",
        phase="Phase 3A",
    ),
)

SUPPORTED_DATASETS: tuple[str, ...] = ("synthetic_2y_5zones", "baseline_100d")
ZONE_IDS: tuple[str, ...] = tuple(z.zone_id for z in DEFAULT_ZONES)
ZONE_LABELS: dict[str, str] = {z.zone_id: f"{z.zone_id} — {z.zone_name}" for z in DEFAULT_ZONES}


def get_artifact_spec(key: str) -> ArtifactSpec:
    """Return the registered ArtifactSpec for ``key`` or raise KeyError."""
    if key not in ARTIFACT_REGISTRY:
        raise KeyError(f"Unknown artifact key: {key!r}. Registered keys: {sorted(ARTIFACT_REGISTRY)}")
    return ARTIFACT_REGISTRY[key]


def check_artifacts(
    registry: dict[str, ArtifactSpec] | None = None,
) -> dict[str, Any]:
    """Validate existence of registered artifacts without modifying any files."""
    specs = registry if registry is not None else ARTIFACT_REGISTRY
    present: list[str] = []
    missing_required: list[str] = []
    missing_optional: list[str] = []

    for key, spec in specs.items():
        if spec.path.is_file():
            present.append(key)
        elif spec.required:
            missing_required.append(key)
        else:
            missing_optional.append(key)

    return {
        "root_dir": str(ROOT_DIR),
        "data_dir": str(DATA_DIR),
        "all_required_present": len(missing_required) == 0,
        "present": present,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
    }


__all__ = [
    "ARTIFACT_REGISTRY",
    "ArtifactSpec",
    "BASELINE_DIR",
    "BRAND_NAME",
    "BRAND_TAGLINE",
    "BRAND_VERSION",
    "CURRENCY_CODE",
    "CURRENCY_SYMBOL",
    "DASHBOARD_DIR",
    "DATA_DIR",
    "DATA_DISCLAIMER",
    "DEFAULT_DB_PATH",
    "DEFAULT_OPERATIONS",
    "DEFAULT_ZONES",
    "DISPLAY_DEFAULTS",
    "NAV_GROUPS",
    "ORIGINAL_CHECKSUMS_PATH",
    "PALETTE",
    "PLANNED_PAGES",
    "PROCESSED_DIR",
    "PROJECT_DESCRIPTION",
    "PROJECT_SUBTITLE",
    "PROJECT_TITLE",
    "PageSpec",
    "RELEASE_READINESS_STATUS",
    "ROOT_DIR",
    "STAGE_2_6_REPORT_PATH",
    "STYLES_CSS_PATH",
    "SUPPORTED_DATASETS",
    "SYNTHETIC_DIR",
    "ZONE_IDS",
    "ZONE_LABELS",
    "check_artifacts",
    "get_artifact_spec",
]
