"""Stage 3.1 Phase 2 foundation unit tests (pure Python stdlib).

Validates configuration, read-only data access, cache keys, view-model
provenance/scope guards, Indian number formatting, simulation adapter safety,
dependency isolation, and graceful empty/unavailable component states.

Note: Does NOT claim live Streamlit browser or Plotly chart rendering because
``streamlit``, ``pandas``, and ``plotly`` are not installed in this runtime.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

from dashboard.components.charts import build_bar_figure, build_base_layout, build_line_figure
from dashboard.components.kpi import build_kpi_card_html, build_kpi_spec
from dashboard.components.layout import build_notice_html, load_stylesheet_text
from dashboard.components.tables import prepare_table_rows
from dashboard.config import (
    ARTIFACT_REGISTRY,
    ArtifactSpec,
    DEFAULT_DB_PATH,
    DEFAULT_OPERATIONS,
    DEFAULT_ZONES,
    PLANNED_PAGES,
    ROOT_DIR,
    STYLES_CSS_PATH,
    check_artifacts,
)
from dashboard.services.data_loader import (
    ArtifactNotFoundError,
    ArtifactValidationError,
    build_sqlite_readonly_uri,
    compute_file_cache_key,
    connect_sqlite_readonly,
    get_sqlite_table_row_counts,
    load_anomalies,
    load_consumption_rows,
    load_csv_file,
    load_forecasts,
    load_json_artifact,
    load_json_file,
    load_model_runs,
    query_sqlite_rows,
)
from dashboard.services.simulation_adapter import (
    ResultOrigin,
    get_validated_optimization_report,
    get_validated_pump_report,
    get_validated_tank_report,
    run_interactive_optimization_what_if,
    run_interactive_pump_what_if,
    run_interactive_tank_what_if,
)
from dashboard.services.view_models import (
    DataCategory,
    DatasetScopeError,
    filter_consumption_records,
    prepare_optimization_summary_vm,
    prepare_protocol_b_uncertainty_rows,
    separate_model_runs_by_protocol,
    summarize_consumption,
    validate_single_protocol,
)
from dashboard.utils.formatting import (
    UNAVAILABLE_LABEL,
    format_co2_kg,
    format_currency_inr,
    format_date,
    format_date_range,
    format_energy_kwh,
    format_indian_grouping,
    format_kiloliters,
    format_liters,
    format_percent,
)
from water_intelligence.analytics.integrated_optimization import load_zone_inputs_from_artifacts
from water_intelligence.analytics.optimization import SimulationMode, TankConfig
from water_intelligence.analytics.pump_optimization import (
    PowerMethod,
    PumpScheduleConfig,
    PumpUnit,
    ScheduleStrategy,
    make_default_tou_windows,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestDashboardConfig(unittest.TestCase):
    def test_paths_resolve_independently_of_cwd(self) -> None:
        orig_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            status = check_artifacts()
            self.assertTrue(status["all_required_present"])
            self.assertEqual(status["missing_required"], [])
            self.assertEqual(Path(status["root_dir"]), ROOT_DIR)
        finally:
            os.chdir(orig_cwd)

    def test_required_vs_optional_artifact_reporting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            req_missing = Path(td) / "must_exist.json"
            opt_missing = Path(td) / "nice_to_have.json"
            present = Path(td) / "ok.json"
            present.write_text("{}", encoding="utf-8")
            custom = {
                "ok": ArtifactSpec("ok", present, "json", True, "present"),
                "req": ArtifactSpec("req", req_missing, "json", True, "required missing"),
                "opt": ArtifactSpec("opt", opt_missing, "json", False, "optional missing"),
            }
            status = check_artifacts(custom)
            self.assertFalse(status["all_required_present"])
            self.assertEqual(status["present"], ["ok"])
            self.assertEqual(status["missing_required"], ["req"])
            self.assertEqual(status["missing_optional"], ["opt"])

    def test_planned_pages_match_eight_phase_architecture(self) -> None:
        expected = [
            "Executive Overview",
            "Water Consumption",
            "Demand Forecasting",
            "Anomaly Monitoring",
            "Tank & Water Balance",
            "Pump & Energy Analytics",
            "Optimization Lab",
            "Data & Model Transparency",
        ]
        self.assertEqual([p.label for p in PLANNED_PAGES], expected)
        self.assertIn("sqlite_db", ARTIFACT_REGISTRY)


class TestDataLoaderReadOnly(unittest.TestCase):
    def test_sqlite_readonly_uri_handles_spaces_and_never_creates_missing_db(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_db = Path(td) / "does not exist.db"
            with self.assertRaises(ArtifactNotFoundError):
                build_sqlite_readonly_uri(missing_db)
            self.assertFalse(missing_db.exists())

            spaced_dir = Path(td) / "folder with spaces"
            spaced_dir.mkdir()
            copied_db = spaced_dir / "water #1.db"
            shutil.copy2(DEFAULT_DB_PATH, copied_db)
            uri = build_sqlite_readonly_uri(copied_db)
            self.assertIn("mode=ro", uri)
            self.assertIn("%20", uri)
            self.assertIn("%23", uri)
            counts = get_sqlite_table_row_counts(copied_db)
            self.assertEqual(counts["dim_zone"], 5)

    def test_sqlite_readonly_blocks_writes_and_preserves_hash(self) -> None:
        before_hash = _sha256(DEFAULT_DB_PATH)
        with connect_sqlite_readonly(DEFAULT_DB_PATH) as conn:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("CREATE TABLE should_fail (id INTEGER)")
        # Connection must be closed after exiting context
        with self.assertRaises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")

        # Mutating SQL rejected before execution
        with self.assertRaises(ArtifactValidationError):
            query_sqlite_rows("DELETE FROM dim_zone")

        rows = load_consumption_rows("synthetic_2y_5zones", zone_ids=["Z1"], start_date="2025-12-01")
        self.assertEqual(len(rows), 30)
        self.assertEqual(len(load_model_runs(split_label="original_test_13d")), 3)
        self.assertEqual(len(load_forecasts("synthetic_2y_5zones", zone_ids=["Z1"])), 110)
        self.assertGreater(len(load_anomalies("synthetic_2y_5zones", flagged_only=True)), 0)
        self.assertEqual(_sha256(DEFAULT_DB_PATH), before_hash)

    def test_json_csv_null_preservation_malformed_and_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_json = Path(td) / "bad.json"
            bad_json.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ArtifactValidationError):
                load_json_file(bad_json)

            good_json = Path(td) / "good.json"
            good_json.write_text('{"a": 1}', encoding="utf-8")
            key1 = compute_file_cache_key(good_json)
            with self.assertRaises(ArtifactValidationError):
                load_json_file(good_json, required_keys=("a", "b"))
            good_json.write_text('{"a": 100}', encoding="utf-8")
            key2 = compute_file_cache_key(good_json)
            self.assertNotEqual(key1, key2)  # Size/mtime_ns invalidated cache key

            csv_path = Path(td) / "sample.csv"
            csv_path.write_text("date,demand_liters,rainfall_mm\n2026-01-01,0,0\n2026-01-02,150,\n", encoding="utf-8")
            rows = load_csv_file(
                csv_path,
                required_columns=("date", "demand_liters", "rainfall_mm"),
                numeric_columns=("demand_liters", "rainfall_mm"),
            )
            self.assertEqual(rows[0]["demand_liters"], 0.0)
            self.assertEqual(rows[0]["rainfall_mm"], 0.0)
            self.assertIsNone(rows[1]["rainfall_mm"])  # Blank stays None, never 0

            bad_csv = Path(td) / "bad.csv"
            bad_csv.write_text("date,demand_liters\n2026-01-01,abc\n", encoding="utf-8")
            with self.assertRaises(ArtifactValidationError):
                load_csv_file(bad_csv, numeric_columns=("demand_liters",))


class TestViewModelsAndFormatting(unittest.TestCase):
    def test_indian_formatting_and_unavailable_vs_zero(self) -> None:
        self.assertEqual(format_indian_grouping("117529407"), "11,75,29,407")
        self.assertEqual(format_liters(17797310), "1,77,97,310 L")
        self.assertEqual(format_liters(0), "0 L")
        self.assertEqual(format_liters(None), UNAVAILABLE_LABEL)
        self.assertEqual(format_liters(math.nan), UNAVAILABLE_LABEL)
        self.assertEqual(format_kiloliters(25000), "25.00 kL")
        self.assertEqual(format_energy_kwh(12127.5), "12,127.50 kWh")
        self.assertEqual(format_currency_inr(78828.75), "₹78,828.75")
        self.assertEqual(format_currency_inr(-1500.5), "-₹1,500.50")
        self.assertEqual(format_currency_inr(0), "₹0.00")
        self.assertEqual(format_currency_inr(None), UNAVAILABLE_LABEL)
        self.assertEqual(format_co2_kg(9702.0), "9,702.00 kg CO₂")
        self.assertEqual(format_percent(0.8667, is_fraction=True), "86.67%")
        self.assertEqual(format_percent(None), UNAVAILABLE_LABEL)
        self.assertEqual(format_date("2025-12-30"), "2025-12-30")
        self.assertEqual(format_date_range("2025-09-12", "2025-12-30"), "2025-09-12 to 2025-12-30")
        self.assertEqual(format_date_range("2025-09-12", None), UNAVAILABLE_LABEL)

    def test_view_models_block_mixed_datasets_and_protocols(self) -> None:
        base_rows = load_consumption_rows("baseline_100d")
        syn_rows = load_consumption_rows("synthetic_2y_5zones", zone_ids=["Z1"], start_date="2025-12-20")
        with self.assertRaises(DatasetScopeError):
            summarize_consumption(base_rows + syn_rows)

        filtered = filter_consumption_records(
            base_rows + syn_rows,
            dataset_name="baseline_100d",
            start_date="2026-01-01",
            end_date="2026-01-10",
        )
        summary = summarize_consumption(filtered)
        self.assertEqual(summary["total_demand_liters"].unit, "L")
        self.assertEqual(summary["total_demand_liters"].data_category, DataCategory.BASELINE)
        self.assertEqual(summary["highest_zone"].value, "Z1")

        # Empty input yields unavailable KPIs, never zero
        empty_summary = summarize_consumption([])
        self.assertIsNone(empty_summary["total_demand_liters"].value)
        self.assertFalse(empty_summary["total_demand_liters"].is_available)

        # Mixed forecast evaluation windows rejected
        runs = load_model_runs()
        with self.assertRaises(DatasetScopeError):
            validate_single_protocol(runs)
        buckets = separate_model_runs_by_protocol(runs)
        self.assertEqual(len(buckets), 4)

    def test_protocol_b_calibration_rename_and_opt_summary(self) -> None:
        unc = load_json_artifact("uncertainty_report")
        pb_rows = prepare_protocol_b_uncertainty_rows(unc)
        self.assertEqual(len(pb_rows), 35)
        self.assertTrue(
            all(
                r["status_95"] == "INSUFFICIENT_CALIBRATION_SAMPLE"
                and r["half_width_95_liters"] is None
                and r["calibration_coverage_80_label"] == "80% Calibration Cov (in-sample)"
                for r in pb_rows
            )
        )

        s253 = load_json_artifact("stage_253_optimization")
        opt_vm = prepare_optimization_summary_vm(s253)
        self.assertEqual(opt_vm["point_forecast_recommendation"].value, "reserve_pt_r15_b00")
        self.assertEqual(opt_vm["robust_balanced_recommendation"].value, "uncertainty_u80_r15_b00")
        self.assertEqual(opt_vm["forecast_pareto_front"], ["reserve_pt_r15_b00"])
        self.assertEqual(opt_vm["robustness_pareto_front"], ["uncertainty_u80_r15_b00"])


class TestSimulationAdapterAndIsolation(unittest.TestCase):
    def test_simulation_adapter_is_readonly_and_tags_origins(self) -> None:
        db_before = _sha256(DEFAULT_DB_PATH)
        s251 = get_validated_tank_report()
        s252 = get_validated_pump_report()
        s253 = get_validated_optimization_report()
        self.assertEqual(s251["result_origin"], ResultOrigin.VALIDATED_HISTORICAL.value)
        self.assertEqual(s252["result_origin"], ResultOrigin.VALIDATED_HISTORICAL.value)
        self.assertEqual(s253["result_origin"], ResultOrigin.VALIDATED_HISTORICAL.value)

        z1 = DEFAULT_ZONES[0]
        fc_input, actuals = load_zone_inputs_from_artifacts("Z1")
        tank_cfg = TankConfig(
            tank_capacity_liters=z1.tank_capacity_liters,
            initial_storage_liters=z1.tank_capacity_liters * 0.50,
            min_reserve_liters=z1.tank_capacity_liters * DEFAULT_OPERATIONS["min_tank_reserve_ratio"],
            daily_inflow_liters=z1.pump_rate_lph * z1.fixed_hours_per_day,
            demand_source="what_if_demo",
            simulation_days=len(fc_input.point_forecasts),
            zone_id="Z1",
        )
        tank_what_if = run_interactive_tank_what_if(
            tank_cfg, fc_input.point_forecasts, SimulationMode.FORECAST_DRIVEN, dates=fc_input.dates
        )
        self.assertEqual(tank_what_if["result_origin"], ResultOrigin.INTERACTIVE_WHAT_IF.value)
        self.assertFalse(tank_what_if["is_persisted"])

        tank_oracle = run_interactive_tank_what_if(
            tank_cfg, actuals, SimulationMode.ORACLE_ACTUAL, dates=fc_input.dates
        )
        self.assertEqual(tank_oracle["result_origin"], ResultOrigin.THEORETICAL_ORACLE.value)
        self.assertTrue(tank_oracle["is_theoretical_oracle"])

        pump_cfg = PumpScheduleConfig(
            pumps=(
                PumpUnit(
                    pump_id="P1",
                    capacity_lph=z1.pump_rate_lph,
                    power_method=PowerMethod.RATED_ELECTRICAL,
                    rated_electrical_power_kw=z1.pump_power_kw,
                    max_hours_per_day=12.0,
                ),
            ),
            time_windows=make_default_tou_windows(
                off_peak_tariff_inr_per_kwh=DEFAULT_OPERATIONS["off_peak_tariff_inr_per_kwh"],
                peak_tariff_inr_per_kwh=DEFAULT_OPERATIONS["peak_tariff_inr_per_kwh"],
            ),
            grid_co2_kg_per_kwh=DEFAULT_OPERATIONS["grid_co2_kg_per_kwh"],
            fixed_baseline_hours_per_day=z1.fixed_hours_per_day,
            target_reserve_buffer_ratio=DEFAULT_OPERATIONS["safety_buffer_ratio"],
        )
        pump_what_if = run_interactive_pump_what_if(
            tank_cfg,
            pump_cfg,
            fc_input.point_forecasts,
            ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            SimulationMode.FORECAST_DRIVEN,
            dates=fc_input.dates,
            post_hoc_actual_demand=actuals,
        )
        self.assertEqual(pump_what_if["result_origin"], ResultOrigin.INTERACTIVE_WHAT_IF.value)
        self.assertEqual(
            pump_what_if["post_hoc_replay"]["result_origin"], ResultOrigin.POST_HOC_REPLAY.value
        )

        opt_what_if = run_interactive_optimization_what_if(
            fc_input,
            tank_capacity_liters=z1.tank_capacity_liters,
            initial_storage_liters=z1.tank_capacity_liters * 0.50,
            base_pump_config=pump_cfg,
            actual_demand=actuals,
        )
        self.assertEqual(opt_what_if["result_origin"], ResultOrigin.INTERACTIVE_WHAT_IF.value)
        self.assertFalse(opt_what_if["is_persisted"])
        self.assertEqual(_sha256(DEFAULT_DB_PATH), db_before)

    def test_service_layer_has_no_ui_dependency_imports(self) -> None:
        forbidden = {"streamlit", "pandas", "plotly"}
        service_files = [
            ROOT_DIR / "dashboard" / "config.py",
            ROOT_DIR / "dashboard" / "utils" / "formatting.py",
            ROOT_DIR / "dashboard" / "services" / "data_loader.py",
            ROOT_DIR / "dashboard" / "services" / "view_models.py",
            ROOT_DIR / "dashboard" / "services" / "simulation_adapter.py",
        ]
        for path in service_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, forbidden, msg=f"{path} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden, msg=f"{path} imports from {node.module}")

    def test_component_helpers_handle_empty_and_escape_html(self) -> None:
        self.assertIn("scwi-navy", load_stylesheet_text(STYLES_CSS_PATH))
        self.assertIn("&lt;script&gt;", build_notice_html("<script>alert(1)</script>"))

        unavail_spec = build_kpi_spec("Missing Metric", None, unit="L", context="No data")
        self.assertTrue(unavail_spec.is_unavailable)
        card_html = build_kpi_card_html(unavail_spec)
        self.assertIn(UNAVAILABLE_LABEL, card_html)
        self.assertNotIn(">0<", card_html)

        layout = build_base_layout("Demo", "Date", "Demand (L)", y_zero_base=True)
        self.assertEqual(layout["yaxis"]["rangemode"], "tozero")
        self.assertIsNone(build_line_figure("Empty", [], {}, x_title="Date", y_title="L"))
        self.assertIsNone(build_bar_figure("Empty", [], {}, x_title="Zone", y_title="L"))

        prepared = prepare_table_rows(
            [{"zone": "Z1", "val": None}, {"zone": "Z2", "val": 10.0}, {"zone": "Z3", "val": 0.0}],
            column_labels={"zone": "Zone", "val": "Demand (L)"},
            sort_by="val",
            descending=True,
        )
        self.assertEqual([r["Zone"] for r in prepared], ["Z2", "Z3", "Z1"])
        self.assertEqual(prepared[1]["Demand (L)"], 0.0)
        self.assertEqual(prepared[2]["Demand (L)"], UNAVAILABLE_LABEL)


if __name__ == "__main__":
    unittest.main()
