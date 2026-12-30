"""Stage 3.1 Phase 3A tests for Pages 1, 2, and 8 view models and imports.

Pure Python stdlib tests verifying exact artifact fidelity, dataset/protocol
separation, missing-date gap preservation, aggregations, transparency labels,
and clean module imports without requiring Streamlit/Pandas/Plotly.
"""

from __future__ import annotations

import statistics
import unittest

from dashboard.components.charts import build_histogram_figure
from dashboard.services.data_loader import (
    get_sqlite_table_row_counts,
    load_consumption_rows,
    load_json_artifact,
    load_model_runs,
)
from dashboard.services.view_models import (
    DatasetScopeError,
    aggregate_consumption_series,
    build_executive_overview_vm,
    build_transparency_registry_vm,
    compute_consumption_statistics,
    filter_consumption_records,
    prepare_consumption_table_rows,
)


class TestPhase3AExecutiveOverview(unittest.TestCase):
    def test_executive_overview_reconciles_artifacts_and_separates_recommendations(self) -> None:
        base_rows = load_consumption_rows("baseline_100d")
        syn_rows = load_consumption_rows("synthetic_2y_5zones")
        vm = build_executive_overview_vm(
            baseline_rows=base_rows,
            synthetic_rows=syn_rows,
            benchmark_status=load_json_artifact("benchmark_status"),
            anomaly_report=load_json_artifact("anomaly_report"),
            stage_251=load_json_artifact("stage_251_tank"),
            stage_252=load_json_artifact("stage_252_pump"),
            stage_253=load_json_artifact("stage_253_optimization"),
        )

        # Baseline & synthetic remain strictly separated
        self.assertAlmostEqual(vm["baseline"]["total_liters"], 4633510.0, places=2)
        self.assertEqual(vm["baseline"]["valid_days"], 100)
        self.assertEqual(vm["baseline"]["missing_rainfall_rows"], 95)

        self.assertAlmostEqual(vm["synthetic"]["total_liters"], 117529407.0, places=2)
        self.assertEqual(vm["synthetic"]["valid_days"], 730)
        self.assertEqual(len(vm["synthetic"]["zones"]), 5)

        # Model & anomaly statuses match validated reports
        self.assertEqual(vm["forecast_status"]["executed_count"], 4)
        self.assertEqual(vm["forecast_status"]["pending_count"], 4)
        self.assertEqual(vm["anomaly_summary"]["total_injected_all_splits"], 24)
        self.assertEqual(vm["anomaly_summary"]["test_injected_positives"], 5)
        self.assertEqual(vm["anomaly_summary"]["regime_detector_flagged_test"], 12)

        # Stage 2.5.1, 2.5.2, 2.5.3 exact fidelity
        self.assertEqual(vm["tank_summary"]["max_mass_balance_error_liters"], 0.0)
        self.assertAlmostEqual(vm["pump_summary"]["energy_delta_pct"], -30.2853, places=3)
        self.assertAlmostEqual(vm["pump_summary"]["post_hoc_shortage_delta_liters"], 247233.90, places=1)
        self.assertEqual(vm["pump_summary"]["post_hoc_days_below_reserve_delta"], 303)

        self.assertEqual(vm["optimization"]["point_forecast_recommendation"].value, "reserve_pt_r15_b00")
        self.assertEqual(vm["optimization"]["robust_balanced_recommendation"].value, "uncertainty_u80_r15_b00")
        self.assertTrue(vm["optimization"]["point_candidate"] is not None)
        self.assertTrue(vm["optimization"]["robust_candidate"] is not None)


class TestPhase3AWaterConsumption(unittest.TestCase):
    def test_filters_aggregations_stats_and_missing_gaps(self) -> None:
        # Synthetic gap test: missing 2026-01-02 must stay None (never 0)
        gapped_rows = [
            {"dataset_name": "baseline_100d", "date": "2026-01-01", "zone_id": "Z1", "zone_name": "Hostel A", "demand_liters": 100.0, "rainfall_mm": 0.0},
            {"dataset_name": "baseline_100d", "date": "2026-01-03", "zone_id": "Z1", "zone_name": "Hostel A", "demand_liters": 200.0, "rainfall_mm": None},
            {"dataset_name": "baseline_100d", "date": "2026-01-04", "zone_id": "Z1", "zone_name": "Hostel A", "demand_liters": 300.0, "rainfall_mm": None},
        ]
        daily = aggregate_consumption_series(gapped_rows, dataset_name="baseline_100d", granularity="daily")
        self.assertEqual(len(daily), 4)
        self.assertEqual(daily[0]["total_liters"], 100.0)
        self.assertIsNone(daily[1]["total_liters"])  # Gap preserved!
        self.assertEqual(daily[1]["observation_count"], 0)

        weekly = aggregate_consumption_series(gapped_rows, dataset_name="baseline_100d", granularity="weekly")
        self.assertEqual(len(weekly), 1)
        self.assertAlmostEqual(weekly[0]["total_liters"], 600.0)
        self.assertAlmostEqual(weekly[0]["mean_daily_liters"], 200.0)  # Mean across 3 valid days

        stats = compute_consumption_statistics(gapped_rows, dataset_name="baseline_100d")
        self.assertAlmostEqual(stats["total_liters"], 600.0)
        self.assertAlmostEqual(stats["mean_daily_liters"], 200.0)
        self.assertAlmostEqual(stats["min_daily_liters"], 100.0)
        self.assertAlmostEqual(stats["max_daily_liters"], 300.0)
        self.assertAlmostEqual(stats["std_daily_liters"], statistics.stdev([100.0, 200.0, 300.0]))
        self.assertEqual(stats["missing_date_gaps"], 1)
        self.assertEqual(stats["missing_rainfall_rows"], 2)

        # Dataset mismatch / mixing rejected
        with self.assertRaises(DatasetScopeError):
            compute_consumption_statistics(gapped_rows, dataset_name="synthetic_2y_5zones")
        with self.assertRaises(DatasetScopeError):
            aggregate_consumption_series(
                gapped_rows
                + [{"dataset_name": "synthetic_2y_5zones", "date": "2025-01-01", "zone_id": "Z1", "demand_liters": 50.0}],
                dataset_name="baseline_100d",
            )

        # Empty selection yields None KPIs
        empty_stats = compute_consumption_statistics([], dataset_name="baseline_100d")
        self.assertIsNone(empty_stats["total_liters"])
        self.assertIsNone(empty_stats["std_daily_liters"])
        self.assertEqual(aggregate_consumption_series([], dataset_name="baseline_100d"), [])

        # Monthly aggregation on real synthetic Z1
        syn_z1 = filter_consumption_records(
            load_consumption_rows("synthetic_2y_5zones"),
            dataset_name="synthetic_2y_5zones",
            zone_ids=["Z1"],
            start_date="2024-01-01",
            end_date="2024-03-31",
        )
        monthly = aggregate_consumption_series(syn_z1, dataset_name="synthetic_2y_5zones", granularity="monthly")
        self.assertEqual([m["period"] for m in monthly], ["2024-01-01", "2024-02-01", "2024-03-01"])
        self.assertEqual(monthly[1]["valid_days"], 29)  # 2024 leap year

        # Table prep preserves actual 0 and None distinctly
        table_rows = prepare_consumption_table_rows(gapped_rows)
        self.assertEqual(table_rows[0]["rainfall_mm"], 0.0)
        self.assertIsNone(table_rows[1]["rainfall_mm"])
        self.assertNotIn("is_injected_anomaly", table_rows[0])


class TestPhase3ATransparencyAndImports(unittest.TestCase):
    def test_transparency_registry_exact_statuses_and_calibration_caveats(self) -> None:
        vm = build_transparency_registry_vm(
            baseline_meta=load_json_artifact("baseline_meta"),
            synthetic_meta=load_json_artifact("synthetic_meta"),
            features_baseline_meta=load_json_artifact("features_baseline_meta"),
            features_synthetic_meta=load_json_artifact("features_synthetic_meta"),
            validation_report=load_json_artifact("data_validation"),
            benchmark_status=load_json_artifact("benchmark_status"),
            model_runs=load_model_runs(),
            anomaly_report=load_json_artifact("anomaly_report"),
            uncertainty_report=load_json_artifact("uncertainty_report"),
            stage_251=load_json_artifact("stage_251_tank"),
            stage_252=load_json_artifact("stage_252_pump"),
            stage_253=load_json_artifact("stage_253_optimization"),
            db_row_counts=get_sqlite_table_row_counts(),
        )

        self.assertTrue(vm["validation_passed"])
        self.assertEqual(len(vm["dataset_registry"]), 7)
        self.assertEqual(len(vm["model_runs_by_protocol"]), 4)

        exec_map = {r["component"]: r["execution_group"] for r in vm["execution_registry"]}
        self.assertEqual(exec_map["ridge_linear_stdlib"], "Executed (stdlib)")
        self.assertEqual(exec_map["xgboost_regressor"], "Pending local execution")
        self.assertEqual(exec_map["preserved_lstm_retrained_20d"], "Pending local execution")
        self.assertEqual(exec_map["isolation_forest_optional"], "Pending local execution")
        self.assertEqual(exec_map["tank_balance_simulation"], "Executed (stdlib)")
        self.assertEqual(exec_map["integrated_optimization_grid_search"], "Executed (stdlib)")

        # Protocol B: all 35 95% entries unavailable + exact calibration label
        pb = vm["uncertainty_proto_b_rows"]
        self.assertEqual(len(pb), 35)
        self.assertTrue(
            all(
                r["status_95"] == "INSUFFICIENT_CALIBRATION_SAMPLE"
                and r["half_width_95_liters"] is None
                and r["calibration_coverage_80_label"] == "80% Calibration Cov (in-sample)"
                for r in pb
            )
        )

        # Anomaly test split has 5 positives
        self.assertTrue(all(r["positive_truth"] == 5 for r in vm["anomaly_test_rows"]))
        self.assertFalse(vm["simulation_provenance"]["is_globally_optimal"])
        self.assertEqual(vm["simulation_provenance"]["db_row_counts"]["fact_pumping_plan"], 0)

    def test_pages_and_empty_histogram_import_cleanly_without_ui_libs(self) -> None:
        import dashboard.app as _app  # noqa: F401
        import dashboard.pages.data_model_transparency as _p8  # noqa: F401
        import dashboard.pages.executive_overview as _p1  # noqa: F401
        import dashboard.pages.water_consumption as _p2  # noqa: F401

        self.assertIsNone(build_histogram_figure("Empty", [], x_title="L"))
        self.assertIsNone(build_histogram_figure("AllNone", [None, None], x_title="L"))


if __name__ == "__main__":
    unittest.main()
