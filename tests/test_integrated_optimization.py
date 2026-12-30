"""Unit tests for Stage 2.5.3 integrated water-energy multi-objective evaluation."""

from __future__ import annotations

import json
import unittest

from water_intelligence.analytics.integrated_optimization import (
    NO_FEASIBLE_STATUS,
    NO_ROBUST_FEASIBLE_STATUS,
    CandidateSpec,
    ObjectiveWeights,
    OperationalConstraints,
    RobustnessConstraints,
    build_default_candidate_grid,
    compute_pareto_front,
    compute_robustness_pareto_front,
    evaluate_constraints,
    evaluate_robustness_constraints,
    generate_recommendations,
    load_zone_inputs_from_artifacts,
    normalize_and_score_feasible,
    prepare_forecast_input,
    run_sensitivity_and_stress_analysis,
    run_zone_integrated_evaluation,
)
from water_intelligence.analytics.pump_optimization import (
    PowerMethod,
    PumpScheduleConfig,
    PumpUnit,
    ScheduleStrategy,
    make_default_tou_windows,
    make_flat_window,
)
from water_intelligence.config import DEFAULT_DB_PATH, PROCESSED_DIR


def _small_pump_cfg(fixed_h: float = 3.0) -> PumpScheduleConfig:
    return PumpScheduleConfig(
        pumps=(PumpUnit("P1", 20000.0, max_hours_per_day=12.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=10.0),),
        time_windows=make_default_tou_windows(6.5, 9.5),
        grid_co2_kg_per_kwh=0.80,
        fixed_baseline_hours_per_day=fixed_h,
    )


class TestIntegratedOptimization(unittest.TestCase):
    def test_forecast_input_valid_and_fallbacks(self) -> None:
        # Valid 80% & 95%
        fi = prepare_forecast_input(
            "Z1",
            ("2025-01-01", "2025-01-02"),
            (10000.0, 12000.0),
            lower_80=(8000.0, 10000.0),
            upper_80=(12000.0, 14000.0),
            interval_80_status="VALID_CONFORMAL",
            interval_95_half_width=3500.0,
            interval_95_status="VALID_CONFORMAL",
        )
        self.assertEqual(fi.interval_80_status, "VALID_CONFORMAL")
        self.assertEqual(fi.upper_95_series(), (13500.0, 15500.0))

        # Missing 80% + INSUFFICIENT_CALIBRATION_SAMPLE 95%
        fi_fb = prepare_forecast_input(
            "Z1",
            ("2025-01-01", "2025-01-02"),
            (10000.0, 12000.0),
            lower_80=None,
            upper_80=None,
            interval_95_status="INSUFFICIENT_CALIBRATION_SAMPLE",
        )
        self.assertIsNone(fi_fb.upper_80)
        self.assertIsNone(fi_fb.upper_95_series())
        self.assertIn("FALLBACK", fi_fb.interval_80_status)
        self.assertEqual(fi_fb.interval_95_status, "INSUFFICIENT_CALIBRATION_SAMPLE")

        # Invalid interval ordering (upper < point) falls back safely
        fi_bad = prepare_forecast_input(
            "Z1",
            ("2025-01-01",),
            (10000.0,),
            lower_80=(8000.0,),
            upper_80=(9000.0,),
        )
        self.assertIsNone(fi_bad.upper_80)
        self.assertEqual(fi_bad.interval_80_status, "INVALID_FALLBACK_TO_POINT")

    def test_no_actual_demand_leakage_into_operational_candidates_or_recs(self) -> None:
        fi = prepare_forecast_input(
            "Z1",
            ("2025-01-01", "2025-01-02", "2025-01-03"),
            (30000.0, 35000.0, 28000.0),
            lower_80=(26000.0, 31000.0, 24000.0),
            upper_80=(34000.0, 39000.0, 32000.0),
            interval_80_status="VALID_CONFORMAL",
            interval_95_half_width=6000.0,
            interval_95_status="VALID_CONFORMAL",
        )
        r1 = run_zone_integrated_evaluation(fi, 75000.0, 37500.0, _small_pump_cfg(), actual_demand=(30000.0, 35000.0, 28000.0))
        r2 = run_zone_integrated_evaluation(fi, 75000.0, 37500.0, _small_pump_cfg(), actual_demand=(90000.0, 95000.0, 88000.0))

        for c1, c2 in zip(r1["candidates"], r2["candidates"]):
            self.assertEqual(c1["forecast_basis_metrics"], c2["forecast_basis_metrics"])
            self.assertEqual(c1["weighted_score"], c2["weighted_score"])
            self.assertEqual(c1["is_pareto_optimal"], c2["is_pareto_optimal"])
        # Selected operational scenario names must be invariant to actual future demand
        for rk in ("best_feasible_low_cost", "best_feasible_low_energy", "best_feasible_low_emission", "best_balanced_weighted"):
            self.assertEqual(r1["recommendations"][rk]["scenario_name"], r2["recommendations"][rk]["scenario_name"])
        # Oracle stays outside operational candidate list
        self.assertIn("ORACLE_BENCHMARK_ONLY", r1["oracle_benchmark"]["label"])
        self.assertFalse(any(c["family"] == "oracle" for c in r1["candidates"]))

    def test_objective_normalization_weights_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            ObjectiveWeights(energy_kwh=-0.1).validate()
        with self.assertRaises(ValueError):
            ObjectiveWeights(0, 0, 0, 0, 0, 0).validate()

        cands = [
            {
                "name": "low_e",
                "is_feasible": True,
                "objectives": {"energy_kwh": 10.0, "electricity_cost_inr": 60.0, "co2_kg": 8.0, "unmet_demand_liters": 0.0, "overflow_liters": 100.0, "days_below_reserve": 0.0},
            },
            {
                "name": "high_e",
                "is_feasible": True,
                "objectives": {"energy_kwh": 20.0, "electricity_cost_inr": 120.0, "co2_kg": 16.0, "unmet_demand_liters": 0.0, "overflow_liters": 0.0, "days_below_reserve": 0.0},
            },
            {
                "name": "infeas",
                "is_feasible": False,
                "objectives": {"energy_kwh": 0.0, "electricity_cost_inr": 0.0, "co2_kg": 0.0, "unmet_demand_liters": 5000.0, "overflow_liters": 0.0, "days_below_reserve": 5.0},
            },
        ]
        normalize_and_score_feasible(cands, ObjectiveWeights(energy_kwh=1.0, electricity_cost_inr=0.0, co2_kg=0.0, unmet_demand_liters=0.0, overflow_liters=0.0, days_below_reserve=0.0))
        self.assertEqual(cands[0]["weighted_score"], 0.0)
        self.assertEqual(cands[1]["weighted_score"], 1.0)
        self.assertIsNone(cands[2]["weighted_score"])  # never hides infeasibility

    def test_pareto_dominance_and_identical_objective_ties(self) -> None:
        cands = [
            {"name": "A", "is_feasible": True, "objectives": {"energy_kwh": 10.0, "electricity_cost_inr": 60.0, "co2_kg": 8.0, "unmet_demand_liters": 0.0, "overflow_liters": 0.0, "days_below_reserve": 0.0}},
            {"name": "A_tie", "is_feasible": True, "objectives": {"energy_kwh": 10.0, "electricity_cost_inr": 60.0, "co2_kg": 8.0, "unmet_demand_liters": 0.0, "overflow_liters": 0.0, "days_below_reserve": 0.0}},
            {"name": "B_dom", "is_feasible": True, "objectives": {"energy_kwh": 12.0, "electricity_cost_inr": 70.0, "co2_kg": 9.0, "unmet_demand_liters": 0.0, "overflow_liters": 0.0, "days_below_reserve": 0.0}},
            {"name": "C_inf", "is_feasible": False, "objectives": {"energy_kwh": 1.0, "electricity_cost_inr": 1.0, "co2_kg": 1.0, "unmet_demand_liters": 100.0, "overflow_liters": 0.0, "days_below_reserve": 1.0}},
        ]
        p = compute_pareto_front(cands)
        self.assertEqual(p["pareto_optimal_scenarios"], ["A", "A_tie"])
        self.assertEqual(p["dominated_scenarios"], ["B_dom"])
        self.assertEqual(p["infeasible_scenarios"], ["C_inf"])
        self.assertEqual(p["pareto_ties"], [["A", "A_tie"]])

    def test_no_feasible_scenario_reported_explicitly(self) -> None:
        fi = prepare_forecast_input("Z1", ("2025-01-01",), (50000.0,))
        tiny_pump = PumpScheduleConfig(
            pumps=(PumpUnit("TINY", 1000.0, max_hours_per_day=1.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=1.0),),
            time_windows=make_flat_window(6.5),
            grid_co2_kg_per_kwh=0.8,
            fixed_baseline_hours_per_day=1.0,
        )
        res = run_zone_integrated_evaluation(
            fi,
            tank_capacity_liters=60000.0,
            initial_storage_liters=0.0,
            base_pump_config=tiny_pump,
            candidates=(
                CandidateSpec("tiny_base", "baseline", ScheduleStrategy.FIXED_BASELINE, 0.15, 0.0),
                CandidateSpec("tiny_resp", "demand_responsive", ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, 0.15, 0.1),
            ),
            constraints=OperationalConstraints(min_demand_satisfaction_pct=99.0, max_unmet_demand_liters=0.0, max_days_below_reserve=0),
        )
        self.assertEqual(res["recommendations"]["status"], NO_FEASIBLE_STATUS)
        self.assertIsNone(res["recommendations"]["best_balanced_weighted"])

    def test_sensitivity_and_stress_test_deterministic(self) -> None:
        fi = prepare_forecast_input("Z1", ("2025-01-01", "2025-01-02"), (30000.0, 32000.0))
        s1 = run_sensitivity_and_stress_analysis(fi, 75000.0, 0.50, _small_pump_cfg())
        s2 = run_sensitivity_and_stress_analysis(fi, 75000.0, 0.50, _small_pump_cfg())
        self.assertEqual(s1, s2)
        self.assertGreater(s1["cost_swing_summary_inr"]["electricity_tariff"], 0.0)
        self.assertEqual(len(s1["forecast_error_stress_test"]), 7)
        self.assertIn("SYNTHETIC_STRESS_TEST", s1["forecast_error_stress_test"][0]["label"])

    def test_uncertainty_fallback_recorded_in_candidate_eval(self) -> None:
        fi = prepare_forecast_input("Z1", ("2025-01-01",), (30000.0,))
        res = run_zone_integrated_evaluation(
            fi,
            75000.0,
            37500.0,
            _small_pump_cfg(),
            candidates=(CandidateSpec("u80_fb", "uncertainty_aware", ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, 0.15, 0.0, "upper_80"),),
        )
        c = res["candidates"][0]
        self.assertTrue(c["uncertainty_degraded_fallback"])
        self.assertEqual(c["planning_demand_basis"], "point_forecast_fallback")

    def test_constraint_checker_reports_magnitudes(self) -> None:
        ok, failed, viol = evaluate_constraints(
            {"demand_satisfaction_pct": 95.0, "unmet_demand_liters": 500.0, "days_below_reserve": 2.0},
            capacity_limited_days=1,
            constraints=OperationalConstraints(99.0, 0.0, 0, False, True),
        )
        self.assertFalse(ok)
        self.assertEqual(set(failed), {"min_demand_satisfaction_pct", "max_unmet_demand_liters", "max_days_below_reserve", "pump_capacity_feasible"})
        self.assertAlmostEqual(viol["demand_satisfaction_deficit_pct"], 4.0)
        self.assertAlmostEqual(viol["unmet_demand_excess_liters"], 500.0)
        self.assertAlmostEqual(viol["reserve_breach_days_excess"], 2.0)
        self.assertAlmostEqual(viol["capacity_limited_days"], 1.0)

    def test_persisted_stage_253_report_reconciles_portfolio_and_zones(self) -> None:
        path = PROCESSED_DIR / "integrated_optimization_stage_253.json"
        if not path.exists():
            self.skipTest("integrated_optimization_stage_253.json not yet generated")
        rep = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(rep["is_globally_optimal"])
        self.assertEqual(len(rep["zones"]), 5)
        self.assertEqual(len(rep["portfolio"]["candidates"]), len(build_default_candidate_grid()))
        for pc in rep["portfolio"]["candidates"]:
            cname = pc["name"]
            z_cands = [next(c for c in z["candidates"] if c["name"] == cname) for z in rep["zones"].values()]
            self.assertAlmostEqual(pc["forecast_basis_metrics"]["energy_kwh"], sum(c["forecast_basis_metrics"]["energy_kwh"] for c in z_cands), places=2)
            self.assertAlmostEqual(pc["forecast_basis_metrics"]["electricity_cost_inr"], sum(c["forecast_basis_metrics"]["electricity_cost_inr"] for c in z_cands), places=2)
            self.assertAlmostEqual(pc["forecast_basis_metrics"]["co2_kg"], sum(c["forecast_basis_metrics"]["co2_kg"] for c in z_cands), places=2)
            self.assertAlmostEqual(pc["post_hoc_realized"]["realized_shortage_liters"], sum(c["post_hoc_realized"]["realized_shortage_liters"] for c in z_cands), places=2)
            self.assertAlmostEqual(pc["post_hoc_realized"]["schedule_energy_kwh"], pc["forecast_basis_metrics"]["energy_kwh"], places=2)

    def test_sqlite_loader_returns_valid_protocol_a_bounds(self) -> None:
        if not DEFAULT_DB_PATH.exists():
            self.skipTest("SQLite DB not found")
        fi, actuals = load_zone_inputs_from_artifacts("Z1")
        self.assertEqual(fi.n_days, 110)
        self.assertEqual(len(actuals), 110)
        self.assertEqual(fi.interval_80_status, "VALID_CONFORMAL")
        self.assertIsNotNone(fi.upper_80)
        self.assertEqual(fi.interval_95_status, "VALID_CONFORMAL")
        self.assertIsNotNone(fi.upper_95_series())

    def test_robustness_no_actual_leakage_and_independent_feasibility(self) -> None:
        fi = prepare_forecast_input(
            "Z1",
            ("2025-01-01", "2025-01-02"),
            (30000.0, 30000.0),
            lower_80=(25000.0, 25000.0),
            upper_80=(38000.0, 38000.0),
            interval_80_status="VALID_CONFORMAL",
        )
        grid = (
            CandidateSpec("pt_lean", "reserve_aware", ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, 0.15, 0.0, None),
            CandidateSpec("u80_safe", "uncertainty_aware", ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, 0.15, 0.0, "upper_80"),
        )
        r1 = run_zone_integrated_evaluation(fi, 75000.0, 11250.0, _small_pump_cfg(), candidates=grid, actual_demand=(28000.0, 28000.0))
        r2 = run_zone_integrated_evaluation(fi, 75000.0, 11250.0, _small_pump_cfg(), candidates=grid, actual_demand=(95000.0, 95000.0))

        # Robustness evaluation & robust recommendation must be invariant to actual future demand
        for c1, c2 in zip(r1["candidates"], r2["candidates"]):
            self.assertEqual(c1["robustness_metrics"], c2["robustness_metrics"])
            self.assertEqual(c1["is_robust_feasible"], c2["is_robust_feasible"])
            self.assertEqual(c1["feasibility_classification"], c2["feasibility_classification"])
        self.assertEqual(
            r1["recommendations"]["best_robust_feasible_balanced"]["scenario_name"],
            r2["recommendations"]["best_robust_feasible_balanced"]["scenario_name"],
        )

        # pt_lean: forecast-basis feasible, robustness INFEASIBLE under upper_80
        by_name = {c["name"]: c for c in r1["candidates"]}
        self.assertEqual(by_name["pt_lean"]["feasibility_classification"], "FORECAST_ONLY_FEASIBLE")
        self.assertFalse(by_name["pt_lean"]["is_robust_feasible"])
        # u80_safe: BOTH feasible and selected as best_robust_feasible_balanced
        self.assertEqual(by_name["u80_safe"]["feasibility_classification"], "BOTH_FEASIBLE")
        self.assertEqual(r1["recommendations"]["best_robust_feasible_balanced"]["scenario_name"], "u80_safe")
        self.assertEqual(r1["recommendations"]["robust_recommendation_status"], "ROBUST_RECOMMENDATION_AVAILABLE")

    def test_robustness_degraded_fallback_and_no_robust_feasible_status(self) -> None:
        # Missing interval triggers degraded robustness evaluation (+10% stress fallback)
        fi_no_int = prepare_forecast_input("Z1", ("2025-01-01",), (30000.0,))
        res_deg = run_zone_integrated_evaluation(
            fi_no_int,
            75000.0,
            11250.0,
            _small_pump_cfg(),
            candidates=(CandidateSpec("pt_lean", "reserve_aware", ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, 0.15, 0.0, None),),
            robustness_constraints=RobustnessConstraints(uncertainty_scenario="upper_80", fallback_stress_error_ratio=0.10),
        )
        c = res_deg["candidates"][0]
        self.assertTrue(c["robustness_evaluation_degraded"])
        self.assertIn("DEGRADED_ROBUSTNESS_EVALUATION", c["robustness_note"])
        self.assertFalse(c["is_robust_feasible"])
        self.assertEqual(res_deg["recommendations"]["robust_recommendation_status"], NO_ROBUST_FEASIBLE_STATUS)
        self.assertIsNone(res_deg["recommendations"]["best_robust_feasible_balanced"])

    def test_robustness_pareto_dominance_ties_and_overflow_cap(self) -> None:
        cands = [
            {"name": "R1", "is_robust_feasible": True, "robust_objectives": {"energy_kwh": 100.0, "electricity_cost_inr": 650.0, "co2_kg": 80.0, "unmet_demand_liters": 0.0, "overflow_liters": 50.0, "days_below_reserve": 0.0}},
            {"name": "R1_tie", "is_robust_feasible": True, "robust_objectives": {"energy_kwh": 100.0, "electricity_cost_inr": 650.0, "co2_kg": 80.0, "unmet_demand_liters": 0.0, "overflow_liters": 50.0, "days_below_reserve": 0.0}},
            {"name": "R_dom", "is_robust_feasible": True, "robust_objectives": {"energy_kwh": 120.0, "electricity_cost_inr": 780.0, "co2_kg": 96.0, "unmet_demand_liters": 0.0, "overflow_liters": 80.0, "days_below_reserve": 0.0}},
            {"name": "R_bad", "is_robust_feasible": False, "robust_objectives": {"energy_kwh": 50.0, "electricity_cost_inr": 325.0, "co2_kg": 40.0, "unmet_demand_liters": 500.0, "overflow_liters": 0.0, "days_below_reserve": 1.0}},
        ]
        rp = compute_robustness_pareto_front(cands)
        self.assertEqual(rp["robust_pareto_optimal_scenarios"], ["R1", "R1_tie"])
        self.assertEqual(rp["robust_dominated_scenarios"], ["R_dom"])
        self.assertEqual(rp["robust_infeasible_scenarios"], ["R_bad"])
        self.assertEqual(rp["robust_pareto_ties"], [["R1", "R1_tie"]])

        # Hard overflow cap inside robustness constraints
        ok, failed, viol = evaluate_robustness_constraints(
            {"demand_satisfaction_pct": 100.0, "unmet_demand_liters": 0.0, "days_below_reserve": 0.0, "overflow_liters": 5000.0},
            RobustnessConstraints(max_overflow_liters=1000.0),
        )
        self.assertFalse(ok)
        self.assertIn("robust_max_overflow_liters", failed)
        self.assertAlmostEqual(viol["robust_overflow_excess_liters"], 4000.0)

    def test_persisted_stage_253_robustness_reconciliation(self) -> None:
        path = PROCESSED_DIR / "integrated_optimization_stage_253.json"
        if not path.exists():
            self.skipTest("integrated_optimization_stage_253.json not yet generated")
        rep = json.loads(path.read_text(encoding="utf-8"))
        port = rep["portfolio"]
        self.assertIn("robustness_pareto_analysis", port)
        self.assertIn("feasibility_summary", port)
        self.assertEqual(port["recommendations"]["robust_recommendation_status"], "ROBUST_RECOMMENDATION_AVAILABLE")
        rob_rec = port["recommendations"]["best_robust_feasible_balanced"]
        self.assertTrue(rob_rec["is_robust_feasible"])
        self.assertNotEqual(rob_rec["scenario_name"], "reserve_pt_r15_b00")
        for pc in port["candidates"]:
            cname = pc["name"]
            zc = [next(c for c in z["candidates"] if c["name"] == cname) for z in rep["zones"].values()]
            self.assertAlmostEqual(
                pc["robustness_metrics"]["total_shortage_liters"],
                sum(c["robustness_metrics"]["total_shortage_liters"] for c in zc),
                places=2,
            )


if __name__ == "__main__":
    unittest.main()
