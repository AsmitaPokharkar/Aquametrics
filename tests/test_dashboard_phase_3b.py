"""Unit and integration verification tests for Stage 3.1 Phase 3B (Pages 3 & 4)."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest

from dashboard.components.charts import (
    build_anomaly_timeline_figure,
    build_forecast_with_band_figure,
)
from dashboard.config import PLANNED_PAGES, get_artifact_spec
from dashboard.services.data_loader import (
    load_anomalies,
    load_consumption_rows,
    load_csv_artifact,
    load_forecasts,
    load_json_artifact,
    load_model_runs,
)
from dashboard.services.view_models import (
    DatasetScopeError,
    build_anomaly_monitoring_view_model,
    build_forecasting_view_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhase3BDemandForecasting(unittest.TestCase):
    """Verify Page 3 view-model integrity, isolation, and uncertainty semantics."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pa_rep = load_json_artifact("benchmark_protocol_a")
        cls.pb_rep = load_json_artifact("benchmark_protocol_b")
        cls.b_status = load_json_artifact("benchmark_status")
        cls.unc_rep = load_json_artifact("uncertainty_report")
        cls.model_runs = load_model_runs()
        cls.forecasts = (
            load_forecasts("baseline_100d") + load_forecasts("synthetic_2y_5zones")
        )
        cls.lstm_rows = load_csv_artifact(
            "original_lstm_preds",
            numeric_columns=("actual_liters", "predicted_liters", "residual_liters"),
        )

    def _build(self, context_id: str, zone_id: str | None = None) -> dict:
        return build_forecasting_view_model(
            context_id=context_id,
            zone_id=zone_id,
            protocol_a_report=self.pa_rep,
            protocol_b_report=self.pb_rep,
            benchmark_status=self.b_status,
            uncertainty_report=self.unc_rep,
            model_runs=self.model_runs,
            forecast_rows=self.forecasts,
            original_lstm_rows=self.lstm_rows,
        )

    def test_invalid_context_rejected(self) -> None:
        with self.assertRaises(DatasetScopeError):
            self._build("combined_all_protocols")

    def test_execution_registry_separates_executed_vs_pending(self) -> None:
        vm = self._build("synthetic_110d_rolling", "Z1")
        self.assertEqual(vm["executed_count"], 4)
        self.assertEqual(vm["pending_count"], 4)
        executed = {r["model_name"] for r in vm["execution_registry"] if r["is_executed"]}
        pending = {r["model_name"] for r in vm["execution_registry"] if not r["is_executed"]}
        self.assertEqual(
            executed,
            {"naive_lag_1", "seasonal_naive_lag_7", "train_mean", "ridge_linear_stdlib"},
        )
        self.assertIn("xgboost_regressor", pending)
        self.assertIn("preserved_lstm_retrained_20d", pending)
        # Pending models must never appear in validated metric rows
        metric_models = {r["model_name"] for r in vm["metric_rows"]}
        self.assertTrue(metric_models.isdisjoint(pending))

    def test_original_13d_lstm_context_isolated(self) -> None:
        vm = self._build("original_13d_lstm")
        self.assertEqual(vm["context_meta"]["dataset_name"], "baseline_100d")
        self.assertEqual(vm["context_meta"]["n_dates"], 13)
        self.assertEqual(len(vm["series_rows"]), 13)
        self.assertFalse(vm["has_uncertainty_band"])
        self.assertTrue(all(r["lower_80_liters"] is None for r in vm["series_rows"]))
        model_names = [r["model_name"] for r in vm["metric_rows"]]
        self.assertIn("Original LSTM (Notebook)", model_names)

    def test_baseline_20d_rolling_context_isolated(self) -> None:
        vm = self._build("baseline_20d_rolling")
        self.assertEqual(vm["context_meta"]["dataset_name"], "baseline_100d")
        self.assertEqual(vm["context_meta"]["n_dates"], 20)
        self.assertEqual(len(vm["series_rows"]), 20)
        self.assertEqual(vm["series_rows"][0]["date"], "2026-03-22")
        self.assertEqual(vm["series_rows"][-1]["date"], "2026-04-10")
        self.assertFalse(vm["has_uncertainty_band"])

    def test_synthetic_110d_rolling_zone_vs_pooled(self) -> None:
        vm_z1 = self._build("synthetic_110d_rolling", "Z1")
        self.assertEqual(vm_z1["context_meta"]["n_dates"], 110)
        self.assertEqual(len(vm_z1["series_rows"]), 110)
        self.assertTrue(vm_z1["has_uncertainty_band"])
        self.assertTrue(
            all(
                r["lower_80_liters"] is not None and r["upper_80_liters"] is not None
                for r in vm_z1["series_rows"]
            )
        )

        vm_all = self._build("synthetic_110d_rolling", "ALL_ZONES")
        self.assertEqual(len(vm_all["series_rows"]), 110)
        # Marginal conformal bands must NOT be summed into pooled ALL_ZONES
        self.assertFalse(vm_all["has_uncertainty_band"])
        self.assertTrue(all(r["lower_80_liters"] is None for r in vm_all["series_rows"]))

    def test_fixed_origin_7d_recursive_separates_datasets_and_horizons(self) -> None:
        vm_base = self._build("fixed_origin_7d_recursive", "baseline_100d:Z1")
        self.assertEqual(vm_base["context_meta"]["dataset_name"], "baseline_100d")
        self.assertEqual(vm_base["context_meta"]["horizon_days"], 7)
        self.assertEqual(len(vm_base["series_rows"]), 7)
        self.assertEqual(len(vm_base["horizon_metric_rows"]), 0)

        vm_syn = self._build("fixed_origin_7d_recursive", "synthetic_2y_5zones:Z3")
        self.assertEqual(vm_syn["context_meta"]["dataset_name"], "synthetic_2y_5zones")
        self.assertEqual(vm_syn["context_meta"]["zone_scope"], "Z3")
        self.assertEqual(len(vm_syn["series_rows"]), 7)
        # 4 stdlib models x 7 horizons = 28 horizon metric rows
        self.assertEqual(len(vm_syn["horizon_metric_rows"]), 28)
        horizons = {r["horizon"] for r in vm_syn["horizon_metric_rows"]}
        self.assertEqual(horizons, {f"h{i}" for i in range(1, 8)})

    def test_protocol_a_and_b_uncertainty_strictly_separated_and_honest(self) -> None:
        vm = self._build("synthetic_110d_rolling", "Z1")
        pa_rows = vm["uncertainty_proto_a_rows"]
        pb_rows = vm["uncertainty_proto_b_rows"]
        self.assertEqual(len(pa_rows), 5)
        self.assertEqual(len(pb_rows), 35)  # 5 zones x 7 horizons
        self.assertEqual(vm["protocol_b_total_cells"], 35)
        self.assertEqual(vm["protocol_b_95_insufficient_count"], 35)

        for r in pa_rows:
            self.assertEqual(r["n_calibration"], 110)
            self.assertEqual(r["status_95"], "VALID_CONFORMAL")
            self.assertIsNotNone(r["half_width_95_liters"])
            self.assertEqual(r["calibration_coverage_80_label"], "80% Calibration Cov (in-sample)")

        for r in pb_rows:
            self.assertEqual(r["n_calibration"], 15)
            self.assertEqual(r["calibration_coverage_80_label"], "80% Calibration Cov (in-sample)")
            self.assertEqual(r["status_95"], "INSUFFICIENT_CALIBRATION_SAMPLE")
            self.assertIsNone(r["half_width_95_liters"])

    def test_forecast_gap_preservation_and_deferred_what_if(self) -> None:
        sparse_rows = [
            {
                "dataset_name": "baseline_100d",
                "model_name": "ridge_linear_stdlib",
                "horizon_days": 1,
                "date": "2026-03-22",
                "actual_liters": 45000.0,
                "predicted_liters": 44000.0,
                "residual_liters": 1000.0,
            },
            {
                "dataset_name": "baseline_100d",
                "model_name": "ridge_linear_stdlib",
                "horizon_days": 1,
                "date": "2026-03-24",
                "actual_liters": 47000.0,
                "predicted_liters": 46500.0,
                "residual_liters": 500.0,
            },
        ]
        vm = build_forecasting_view_model(
            context_id="baseline_20d_rolling",
            protocol_a_report=self.pa_rep,
            protocol_b_report=self.pb_rep,
            benchmark_status=self.b_status,
            uncertainty_report=self.unc_rep,
            model_runs=self.model_runs,
            forecast_rows=sparse_rows,
        )
        self.assertEqual([r["date"] for r in vm["series_rows"]], ["2026-03-22", "2026-03-23", "2026-03-24"])
        self.assertIsNone(vm["series_rows"][1]["actual_liters"])
        self.assertIsNone(vm["series_rows"][1]["predicted_liters"])
        self.assertEqual(vm["error_summary"]["n_pairs"], 2)
        self.assertTrue(vm["what_if_status"].startswith("DEFERRED"))


class TestPhase3BAnomalyMonitoring(unittest.TestCase):
    """Verify Page 4 dataset isolation, CM fidelity, and caveat enforcement."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.anom_rep = load_json_artifact("anomaly_report")
        cls.base_cons = load_consumption_rows("baseline_100d")
        cls.syn_cons = load_consumption_rows("synthetic_2y_5zones")
        cls.base_anom = load_anomalies("baseline_100d")
        cls.syn_anom = load_anomalies("synthetic_2y_5zones")

    def test_refuses_mixed_datasets(self) -> None:
        with self.assertRaises(DatasetScopeError):
            build_anomaly_monitoring_view_model(
                dataset_name="synthetic_2y_5zones",
                detector_name="regime_conditioned_robust_z",
                zone_id="Z1",
                consumption_rows=self.base_cons + self.syn_cons[:5],
                anomaly_rows=self.syn_anom,
                anomaly_report=self.anom_rep,
            )

    def test_isolation_forest_marked_pending_and_not_executed(self) -> None:
        vm = build_anomaly_monitoring_view_model(
            dataset_name="synthetic_2y_5zones",
            detector_name="isolation_forest_optional",
            zone_id="Z1",
            consumption_rows=self.syn_cons,
            anomaly_rows=self.syn_anom,
            anomaly_report=self.anom_rep,
        )
        reg = {r["detector_name"]: r for r in vm["detector_registry"]}
        self.assertFalse(reg["isolation_forest_optional"]["is_executed"])
        self.assertEqual(reg["isolation_forest_optional"]["execution_group"], "Pending local execution")
        # Attempting to select pending detector falls back cleanly to an executed one
        self.assertNotEqual(vm["active_detector"], "isolation_forest_optional")

    def test_baseline_has_no_ground_truth_or_precision_recall(self) -> None:
        vm = build_anomaly_monitoring_view_model(
            dataset_name="baseline_100d",
            detector_name="rolling_zscore",
            zone_id="Z1",
            consumption_rows=self.base_cons,
            anomaly_rows=self.base_anom,
            anomaly_report=self.anom_rep,
        )
        self.assertFalse(vm["has_ground_truth"])
        self.assertIn("No ground-truth anomaly labels", vm["ground_truth_notice"])
        self.assertEqual(vm["kpis"]["detector_flags"], 2)
        self.assertIsNone(vm["kpis"]["injected_ground_truth"])
        self.assertIsNone(vm["kpis"]["precision"])
        self.assertIsNone(vm["kpis"]["recall"])
        self.assertIsNone(vm["kpis"]["f1_score"])
        self.assertIsNone(vm["kpis"]["false_positive_rate"])
        self.assertIsNone(vm["kpis"]["confusion_matrix"])
        self.assertEqual(vm["candidate_counts_by_detector"]["rolling_zscore"], 2)

    def test_row_level_confusion_matrix_matches_report_for_all_detectors(self) -> None:
        for det in ("rolling_zscore", "rolling_iqr", "regime_conditioned_robust_z"):
            with self.subTest(detector=det):
                vm = build_anomaly_monitoring_view_model(
                    dataset_name="synthetic_2y_5zones",
                    detector_name=det,
                    zone_id="Z1",
                    split_scope="test",
                    consumption_rows=self.syn_cons,
                    anomaly_rows=self.syn_anom,
                    anomaly_report=self.anom_rep,
                )
                self.assertTrue(vm["has_ground_truth"])
                self.assertTrue(vm["row_level_cm_match"])
                self.assertEqual(vm["kpis"]["evaluated_records"], 550)
                self.assertEqual(vm["kpis"]["injected_ground_truth"], 5)
                expected_cm = self.anom_rep["synthetic_2y_5zones"]["metrics_test_split"][det]["confusion_matrix"]
                self.assertEqual(vm["row_level_cm"], expected_cm)

    def test_injected_distribution_separate_from_binary_recall_and_caveat_present(self) -> None:
        vm = build_anomaly_monitoring_view_model(
            dataset_name="synthetic_2y_5zones",
            detector_name="rolling_iqr",
            zone_id="Z1",
            split_scope="test",
            consumption_rows=self.syn_cons,
            anomaly_rows=self.syn_anom,
            anomaly_report=self.anom_rep,
        )
        self.assertEqual(sum(r["train_count"] for r in vm["injected_distribution_rows"]), 14)
        self.assertEqual(sum(r["validation_count"] for r in vm["injected_distribution_rows"]), 5)
        self.assertEqual(sum(r["test_count"] for r in vm["injected_distribution_rows"]), 5)
        self.assertEqual(sum(r["total_count"] for r in vm["injected_distribution_rows"]), 24)
        # rolling_iqr missed the single supply_drop in test split
        recall_map = {r["anomaly_type"]: r for r in vm["per_category_recall_rows"]}
        self.assertEqual(recall_map["supply_drop"]["detected_by_binary_flag"], 0)
        self.assertEqual(recall_map["supply_drop"]["recall"], 0.0)
        self.assertIn("does not classify type", recall_map["supply_drop"]["note"].lower())
        self.assertIn("5 injected positive", vm["caveat_banner"])
        self.assertIn("binary anomaly flagging only", vm["caveat_banner"].lower())

    def test_anomaly_gap_preservation(self) -> None:
        sparse_cons = [
            {"dataset_name": "baseline_100d", "date": "2026-01-01", "zone_id": "Z1", "demand_liters": 40000.0},
            {"dataset_name": "baseline_100d", "date": "2026-01-03", "zone_id": "Z1", "demand_liters": 42000.0},
        ]
        vm = build_anomaly_monitoring_view_model(
            dataset_name="baseline_100d",
            detector_name="rolling_zscore",
            zone_id="Z1",
            consumption_rows=sparse_cons,
            anomaly_rows=[],
            anomaly_report=self.anom_rep,
        )
        self.assertEqual([r["date"] for r in vm["timeline_rows"]], ["2026-01-01", "2026-01-02", "2026-01-03"])
        self.assertIsNone(vm["timeline_rows"][1]["demand_liters"])


class TestPhase3BArchitectureAndEmptyCharts(unittest.TestCase):
    """Verify UI-free service imports, lazy chart helpers, and page wiring."""

    def test_empty_chart_helpers_return_none(self) -> None:
        self.assertIsNone(build_forecast_with_band_figure("Empty", [], [], []))
        self.assertIsNone(build_forecast_with_band_figure("AllNone", ["2026-01-01"], [None], [None]))
        self.assertIsNone(build_anomaly_timeline_figure("Empty", [], []))
        self.assertIsNone(build_anomaly_timeline_figure("AllNone", ["2026-01-01"], [None]))

    def test_page_modules_import_without_streamlit(self) -> None:
        from dashboard.pages import anomaly_monitoring, demand_forecasting

        self.assertTrue(callable(demand_forecasting.render))
        self.assertTrue(callable(anomaly_monitoring.render))

    def test_service_layer_has_no_ui_dependency_imports(self) -> None:
        forbidden = {"streamlit", "pandas", "plotly"}
        for py_file in (REPO_ROOT / "dashboard" / "services").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden, str(py_file))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden, str(py_file))

    def test_app_routes_phase_3b_pages(self) -> None:
        app_src = (REPO_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        self.assertIn('selected_page.page_id == "demand_forecasting"', app_src)
        self.assertIn('selected_page.page_id == "anomaly_monitoring"', app_src)
        # Ensure original LSTM artifact spec exists
        self.assertTrue(get_artifact_spec("original_lstm_preds").path.is_file())
        self.assertEqual(len(PLANNED_PAGES), 8)


if __name__ == "__main__":
    unittest.main()
