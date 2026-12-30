"""Unit and integration verification tests for Stage 3.1 Phase 3C (Pages 5–7)."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import unittest

from dashboard.components.charts import (
    build_pareto_scatter_figure,
    build_reference_line_figure,
)
from dashboard.config import PLANNED_PAGES, get_artifact_spec
from dashboard.pages.tank_water_balance import _fmt_residual, _run_ephemeral_trajectory
from dashboard.services.data_loader import load_forecasts, load_json_artifact
from dashboard.services.view_models import (
    DatasetScopeError,
    build_optimization_lab_view_model,
    build_pump_energy_view_model,
    build_tank_balance_view_model,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestPhase3CTankWaterBalance(unittest.TestCase):
    """Verify Page 5 mode isolation, mass-balance fidelity, and read-only replay."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.stage_251 = load_json_artifact("stage_251_tank")
        cls.forecasts_syn = load_forecasts("synthetic_2y_5zones")

    def test_invalid_mode_rejected(self) -> None:
        with self.assertRaises(DatasetScopeError):
            build_tank_balance_view_model(
                stage_251=self.stage_251,
                zone_id="Z1",
                mode="combined_modes",
            )

    def test_all_three_modes_isolated_and_oracle_marked_theoretical(self) -> None:
        for mode, expected_oracle in (
            ("fixed_demand", False),
            ("forecast_driven", False),
            ("oracle_actual", True),
        ):
            with self.subTest(mode=mode):
                vm = build_tank_balance_view_model(
                    stage_251=self.stage_251,
                    zone_id="Z1",
                    mode=mode,
                )
                self.assertEqual(vm["mode"], mode)
                self.assertEqual(vm["is_theoretical_oracle"], expected_oracle)
                self.assertEqual(len(vm["mode_comparison_rows"]), 3)
                oracle_rows = [r for r in vm["mode_comparison_rows"] if r["mode"] == "oracle_actual"]
                self.assertEqual(len(oracle_rows), 1)
                self.assertTrue(oracle_rows[0]["is_theoretical_oracle"])

    def test_validated_stage_251_values_and_nonzero_residual_preserved(self) -> None:
        vm = build_tank_balance_view_model(
            stage_251=self.stage_251,
            zone_id="Z1",
            mode="forecast_driven",
        )
        expected = self.stage_251["zones"]["Z1"]["scenarios"]["forecast_driven"]
        self.assertEqual(vm["kpis"]["total_delivered_liters"], expected["total_delivered_liters"])
        self.assertEqual(vm["kpis"]["total_overflow_liters"], expected["total_overflow_liters"])
        self.assertEqual(
            vm["kpis"]["cumulative_mass_balance_error_liters"],
            expected["cumulative_mass_balance_error_liters"],
        )
        # Nonzero floating-point residual must NOT be rounded to zero string
        res_val = expected["cumulative_mass_balance_error_liters"]
        if res_val != 0.0:
            self.assertNotEqual(_fmt_residual(res_val), "0.0 L (exact)")
            self.assertIn("e-", _fmt_residual(res_val).lower())
        self.assertEqual(_fmt_residual(None), "Unavailable")

    def test_missing_values_stay_none_not_zero(self) -> None:
        sparse_report = {
            "equation": "Ending Volume = Starting Volume + Inflow - Delivered Volume - Overflow",
            "zones": {
                "Z1": {
                    "date_range": ["2025-09-12", "2025-09-13"],
                    "n_days": 2,
                    "assumptions": {},
                    "scenarios": {
                        "forecast_driven": {
                            "total_overflow_liters": None,
                            "total_shortage_liters": None,
                            "demand_satisfaction_pct": None,
                        }
                    },
                }
            },
        }
        vm = build_tank_balance_view_model(
            stage_251=sparse_report,
            zone_id="Z1",
            mode="forecast_driven",
        )
        self.assertIsNone(vm["kpis"]["total_overflow_liters"])
        self.assertIsNone(vm["kpis"]["total_shortage_liters"])
        self.assertIsNone(vm["kpis"]["demand_satisfaction_pct"])

    def test_gap_preservation_on_daily_records(self) -> None:
        sparse_daily = [
            {"date": "2025-09-12", "ending_storage_liters": 40000.0},
            {"date": "2025-09-14", "ending_storage_liters": 45000.0},
        ]
        vm = build_tank_balance_view_model(
            stage_251=self.stage_251,
            zone_id="Z1",
            mode="forecast_driven",
            daily_records=sparse_daily,
        )
        self.assertEqual([r["date"] for r in vm["daily_rows"]], ["2025-09-12", "2025-09-13", "2025-09-14"])
        self.assertIsNone(vm["daily_rows"][1]["ending_storage_liters"])

    def test_ephemeral_interactive_simulation_does_not_modify_artifacts(self) -> None:
        db_path = get_artifact_spec("sqlite_db").path
        s251_path = get_artifact_spec("stage_251_tank").path
        before_db = _sha256(db_path)
        before_json = _sha256(s251_path)

        res = _run_ephemeral_trajectory(
            stage_251=self.stage_251,
            zone_id="Z1",
            mode="forecast_driven",
            forecast_rows=self.forecasts_syn,
            capacity_override=90000.0,
            inflow_override=52000.0,
            reserve_ratio_override=0.20,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertFalse(res["is_persisted"])
        self.assertEqual(res["result_origin"], "interactive_what_if_simulation")
        self.assertFalse(res["is_theoretical_oracle"])

        self.assertEqual(_sha256(db_path), before_db)
        self.assertEqual(_sha256(s251_path), before_json)


class TestPhase3CPumpEnergyAnalytics(unittest.TestCase):
    """Verify Page 6 method exclusivity, paired replay separation, and trade-off honesty."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.stage_252 = load_json_artifact("stage_252_pump")

    def test_portfolio_strategies_and_paired_replay_separated(self) -> None:
        vm = build_pump_energy_view_model(stage_252=self.stage_252, scope="PORTFOLIO")
        self.assertEqual(len(vm["forecast_scenarios"]), 2)
        self.assertTrue(all(not s["is_theoretical_oracle"] for s in vm["forecast_scenarios"]))
        self.assertTrue(vm["oracle_scenario"]["is_theoretical_oracle"])
        self.assertEqual(vm["oracle_scenario"]["result_origin"], "theoretical_oracle_benchmark")

        ph_fb = vm["paired_replay"]["fixed_baseline"]
        ph_dr = vm["paired_replay"]["demand_responsive"]
        self.assertEqual(ph_fb["result_origin"], "post_hoc_realized_replay")
        self.assertEqual(ph_dr["result_origin"], "post_hoc_realized_replay")

        # Verify exact binding to validated Stage 2.5.2 JSON values
        ref_fb = self.stage_252["portfolio_post_hoc_realized_totals"]["fixed_baseline_replay"]
        ref_dr = self.stage_252["portfolio_post_hoc_realized_totals"]["demand_responsive_replay"]
        self.assertEqual(ph_fb["delivered_liters"], ref_fb["delivered"])
        self.assertEqual(ph_fb["realized_shortage_liters"], ref_fb["realized_shortage"])
        self.assertEqual(ph_fb["realized_overflow_liters"], ref_fb["realized_overflow"])
        self.assertEqual(ph_dr["delivered_liters"], ref_dr["delivered"])
        self.assertEqual(ph_dr["realized_shortage_liters"], ref_dr["realized_shortage"])
        self.assertEqual(ph_dr["realized_days_below_reserve"], ref_dr["realized_days_below_reserve_sum"])
        self.assertEqual(ph_dr["demand_satisfaction_pct"], ref_dr["demand_satisfaction_pct"])

    def test_power_methods_mutually_exclusive_and_hydraulic_unavailable(self) -> None:
        vm = build_pump_energy_view_model(stage_252=self.stage_252, scope="PORTFOLIO")
        methods = {m["method"]: m for m in vm["power_methods_registry"]}
        self.assertEqual(methods["rated_electrical_power"]["status"], "ACTIVE_IN_REPORT")
        self.assertEqual(
            methods["hydraulic_power"]["status"],
            "UNAVAILABLE_MISSING_HEAD_EFFICIENCY",
        )
        self.assertIn("never combined", methods["rated_electrical_power"]["exclusivity_note"].lower())

    def test_reliability_tradeoff_warning_and_zone_scope(self) -> None:
        vm_z1 = build_pump_energy_view_model(stage_252=self.stage_252, scope="Z1")
        self.assertEqual(vm_z1["selected_scope"], "Z1")
        self.assertTrue(len(vm_z1["time_windows"]) > 0)
        self.assertIn("not an unconditional operational saving", vm_z1["reliability_tradeoff_warning"].lower())
        self.assertIn("fact_pumping_plan", vm_z1["db_pumping_plan_note"])
        self.assertEqual(len(vm_z1["zone_breakdown_rows"]), 5)


class TestPhase3COptimizationLab(unittest.TestCase):
    """Verify Page 7 candidate provenance, dual Pareto fronts, and oracle isolation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.stage_253 = load_json_artifact("stage_253_optimization")

    def test_operational_candidates_exclude_oracle_and_match_artifact(self) -> None:
        vm = build_optimization_lab_view_model(stage_253=self.stage_253)
        self.assertEqual(vm["n_operational_candidates"], 11)
        names = [c["name"] for c in vm["candidates"]]
        self.assertTrue(all("oracle" not in str(n).lower() for n in names))
        self.assertTrue(vm["oracle_reference"]["is_theoretical_oracle"])
        self.assertEqual(len(vm["oracle_reference"]["zone_rows"]), 5)

    def test_three_recommendation_distinctions_and_dual_pareto_fronts(self) -> None:
        vm = build_optimization_lab_view_model(stage_253=self.stage_253)
        recs = vm["recommendations"]
        self.assertEqual(recs["point_name"], "reserve_pt_r15_b00")
        self.assertEqual(recs["robust_name"], "uncertainty_u80_r15_b00")
        self.assertEqual(recs["higher_protection_95_name"], "uncertainty_u95_r15_b00")

        self.assertEqual(recs["point_candidate"]["feasibility_classification"], "FORECAST_ONLY_FEASIBLE")
        self.assertEqual(recs["robust_candidate"]["feasibility_classification"], "BOTH_FEASIBLE")
        self.assertEqual(recs["higher_protection_95_candidate"]["feasibility_classification"], "BOTH_FEASIBLE")

        # Separate Pareto fronts
        self.assertEqual(vm["forecast_pareto"]["scenarios"], ["reserve_pt_r15_b00"])
        self.assertEqual(vm["robustness_pareto"]["scenarios"], ["uncertainty_u80_r15_b00"])
        self.assertNotEqual(
            vm["forecast_pareto"]["scenarios"],
            vm["robustness_pareto"]["scenarios"],
        )

        # Bindings match JSON exactly (no hardcoded literals)
        self.assertAlmostEqual(recs["point_candidate"]["post_hoc_shortage_liters"], 261516.3, places=1)
        self.assertEqual(recs["point_candidate"]["post_hoc_reserve_breaches"], 320)
        self.assertAlmostEqual(recs["robust_candidate"]["post_hoc_shortage_liters"], 0.0, places=1)
        self.assertEqual(recs["robust_candidate"]["post_hoc_reserve_breaches"], 1)
        self.assertAlmostEqual(recs["higher_protection_95_candidate"]["robust_overflow_liters"], 866387.67, places=1)
        self.assertEqual(recs["higher_protection_95_candidate"]["post_hoc_reserve_breaches"], 0)

    def test_no_global_optimality_claim_and_stress_test_present(self) -> None:
        vm = build_optimization_lab_view_model(stage_253=self.stage_253)
        self.assertFalse(vm["is_globally_optimal"])
        self.assertIn("not globally optimal", vm["methodological_note"].lower())
        self.assertIn("not a simultaneous 80% full-horizon", vm["methodological_note"].lower())
        self.assertIn("forecast_error_stress_test", vm["sensitivity_z1"])
        self.assertEqual(len(vm["workflow_steps"]), 9)

    def test_missing_candidate_fields_stay_none(self) -> None:
        minimal = {
            "is_globally_optimal": False,
            "portfolio": {
                "candidates": [
                    {
                        "name": "cand_x",
                        "parameters": {},
                        "objectives": {"energy_kwh": None},
                        "robust_objectives": {},
                        "post_hoc_realized": {},
                    }
                ],
                "recommendations": {},
                "pareto_analysis": {},
                "robustness_pareto_analysis": {},
                "feasibility_summary": {},
            },
            "zones": {},
        }
        vm = build_optimization_lab_view_model(stage_253=minimal)
        self.assertIsNone(vm["candidates"][0]["energy_kwh"])
        self.assertIsNone(vm["candidates"][0]["weighted_score"])
        self.assertIsNone(vm["oracle_reference"]["portfolio_reference_totals"])


class TestPhase3CArchitectureAndEmptyCharts(unittest.TestCase):
    """Verify UI-free service layer, empty chart helpers, and full 8-page wiring."""

    def test_empty_chart_helpers_return_none(self) -> None:
        self.assertIsNone(build_reference_line_figure("Empty", [], {}, x_title="x", y_title="y"))
        self.assertIsNone(
            build_reference_line_figure("AllNone", ["2025-09-12"], {"S": [None]}, x_title="x", y_title="y")
        )
        self.assertIsNone(
            build_pareto_scatter_figure("Empty", [], x_key="x", y_key="y", x_title="x", y_title="y")
        )
        self.assertIsNone(
            build_pareto_scatter_figure("AllNone", [{"x": None, "y": 1}], x_key="x", y_key="y", x_title="x", y_title="y")
        )

    def test_page_modules_import_without_streamlit(self) -> None:
        from dashboard.pages import (
            optimization_lab,
            pump_energy_analytics,
            tank_water_balance,
        )

        self.assertTrue(callable(tank_water_balance.render))
        self.assertTrue(callable(pump_energy_analytics.render))
        self.assertTrue(callable(optimization_lab.render))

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

    def test_app_routes_all_eight_pages(self) -> None:
        app_src = (REPO_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
        for page in PLANNED_PAGES:
            self.assertIn(f'selected_page.page_id == "{page.page_id}"', app_src)


if __name__ == "__main__":
    unittest.main()
