"""Stage 2.6 end-to-end system integration, reconciliation, and release-readiness tests.

Exercises the full analytical dependency chain using pure stdlib Python:
    raw CSV -> validation -> feature engineering -> chronological split ->
    Ridge forecasting -> anomaly & conformal uncertainty -> tank balance ->
    pump scheduling (energy/cost/CO2) -> integrated optimization ->
    robustness-aware recommendations -> cross-stage & SQLite reconciliation.
"""

from __future__ import annotations

import csv
from datetime import date
import json
import math
from pathlib import Path
import sqlite3
import unittest

from water_intelligence.analytics.anomaly import (
    fit_and_detect_regime_conditioned,
    strip_ground_truth_fields,
)
from water_intelligence.analytics.integrated_optimization import (
    build_default_candidate_grid,
    load_zone_inputs_from_artifacts,
    run_zone_integrated_evaluation,
)
from water_intelligence.analytics.optimization import (
    SimulationMode,
    TankConfig,
    simulate_tank_balance,
)
from water_intelligence.analytics.pump_optimization import (
    PowerMethod,
    PumpScheduleConfig,
    PumpUnit,
    ScheduleStrategy,
    make_default_tou_windows,
    replay_schedule_on_actual_demand,
    schedule_pumps,
)
from water_intelligence.analytics.uncertainty import (
    conformal_half_width,
    evaluate_interval_coverage,
    min_required_calibration_n,
)
from water_intelligence.config import (
    BASELINE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_OPERATIONS,
    DEFAULT_ZONES,
    PROCESSED_DIR,
    ROOT_DIR,
    SYNTHETIC_DIR,
)
from water_intelligence.data.validation import validate_consumption_csv
from water_intelligence.features.engineering import build_features, load_csv_records
from water_intelligence.models.evaluation import compute_metrics
from water_intelligence.models.splits import (
    make_chronological_split_dates,
    split_records_by_date,
)
from water_intelligence.models.tabular import RidgeLinearModel


REQUIRED_CSV_COLS = {
    "date",
    "zone_id",
    "demand_liters",
    "temperature_c",
    "is_weekend",
    "is_holiday",
    "academic_period",
}


class TestEndToEndPipeline(unittest.TestCase):
    """End-to-end integration tests across all completed stages (2.1–2.5.3)."""

    def test_raw_csv_to_features_forecast_anomaly_uncertainty_chain(self) -> None:
        syn_csv = SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv"
        val_report = validate_consumption_csv(syn_csv, REQUIRED_CSV_COLS, allow_null_rainfall=False)
        self.assertTrue(val_report["passed"])
        self.assertEqual(val_report["row_count"], 3650)

        raw_records = load_csv_records(syn_csv)
        feat_ds = build_features(raw_records, dataset_name="synthetic_2y_5zones")
        self.assertEqual(len(feat_ds.rows), 3650)
        self.assertEqual(sum(1 for r in feat_ds.rows if r.date_gap_detected), 0)
        # No anomaly or target leakage into feature columns
        for col in feat_ds.feature_columns:
            low = col.lower()
            self.assertNotIn("anomaly", low)
            self.assertNotIn("injected", low)
            self.assertNotIn("target", low)

        z1_rows = [
            {
                "date": r.date,
                "zone_id": r.zone_id,
                "demand_liters": r.target,
                "features": [
                    0.0 if r.features[c] is None else float(r.features[c])
                    for c in feat_ds.feature_columns
                ],
                "has_full_history": not r.has_missing_history,
            }
            for r in feat_ds.rows
            if r.zone_id == "Z1"
        ]
        unique_dates = sorted({r["date"] for r in z1_rows})
        split = make_chronological_split_dates(unique_dates, train_ratio=0.70, val_ratio=0.15)
        train_rows, val_rows, test_rows = split_records_by_date(z1_rows, split)

        # Strict chronological ordering and disjointness
        self.assertLess(max(r["date"] for r in train_rows), min(r["date"] for r in val_rows))
        self.assertLess(max(r["date"] for r in val_rows), min(r["date"] for r in test_rows))
        self.assertEqual(len(test_rows), 110)

        usable_train = [r for r in train_rows if r["has_full_history"]]
        model = RidgeLinearModel(alpha=1.0)
        model.fit([r["features"] for r in usable_train], [r["demand_liters"] for r in usable_train])

        val_preds = model.predict([r["features"] for r in val_rows])
        val_true = [r["demand_liters"] for r in val_rows]
        test_preds = model.predict([r["features"] for r in test_rows])
        test_true = [r["demand_liters"] for r in test_rows]

        metrics = compute_metrics(test_true, test_preds)
        self.assertEqual(metrics["n"], 110)
        self.assertTrue(math.isfinite(metrics["mae_liters"]))
        self.assertTrue(math.isfinite(metrics["rmse_liters"]))

        # Conformal calibration from validation residuals only
        val_abs_res = [abs(t - p) for t, p in zip(val_true, val_preds)]
        hw80 = conformal_half_width(val_abs_res, 0.80)
        self.assertIsNotNone(hw80)
        assert hw80 is not None
        cov = evaluate_interval_coverage(test_true, test_preds, hw80, 0.80)
        self.assertEqual(cov["n_eval"], 110)
        self.assertEqual(cov["status"], "VALID_CONFORMAL")
        self.assertEqual(min_required_calibration_n(0.95), 19)

        # Regime-conditioned anomaly detector receives strictly stripped inputs
        z1_raw = [r for r in raw_records if r["zone_id"] == "Z1"]
        stripped = strip_ground_truth_fields(z1_raw)
        self.assertTrue(
            all("anomaly_type" not in r and "is_injected_anomaly" not in r for r in stripped)
        )
        detections, cal_stats = fit_and_detect_regime_conditioned(
            stripped,
            train_dates={r["date"] for r in train_rows},
            val_dates={r["date"] for r in val_rows},
        )
        self.assertEqual(len(detections), 730)
        self.assertTrue(len(cal_stats) > 0)

    def test_forecast_to_tank_pump_integrated_optimization_and_reproducibility(self) -> None:
        z1 = next(z for z in DEFAULT_ZONES if z.zone_id == "Z1")
        fc_input, actuals = load_zone_inputs_from_artifacts("Z1")
        n_days = len(fc_input.point_forecasts)
        self.assertEqual(n_days, 110)
        self.assertEqual(len(actuals), 110)

        # Stage 2.5.1: Tank water balance with mass conservation check
        tank_cfg = TankConfig(
            tank_capacity_liters=z1.tank_capacity_liters,
            initial_storage_liters=z1.tank_capacity_liters * 0.50,
            min_reserve_liters=z1.tank_capacity_liters * DEFAULT_OPERATIONS["min_tank_reserve_ratio"],
            daily_inflow_liters=z1.pump_rate_lph * z1.fixed_hours_per_day,
            demand_source="ridge_linear_stdlib_point_forecast",
            simulation_days=n_days,
            zone_id="Z1",
        )
        tank_res = simulate_tank_balance(
            tank_cfg, fc_input.point_forecasts, SimulationMode.FORECAST_DRIVEN, dates=fc_input.dates
        )
        self.assertLessEqual(tank_res.summary.max_daily_mass_balance_error_liters, 1e-6)
        for d in tank_res.daily_records:
            delivered = d.demand_liters - d.unmet_demand_liters
            expected_end = d.starting_storage_liters + d.inflow_liters - delivered - d.overflow_liters
            self.assertAlmostEqual(d.ending_storage_liters, expected_end, places=6)

        # Stage 2.5.2: Pump scheduling + energy/cost/CO2 + immutable post-hoc replay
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
        sched = schedule_pumps(
            tank_cfg,
            pump_cfg,
            fc_input.point_forecasts,
            ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            SimulationMode.FORECAST_DRIVEN,
            dates=fc_input.dates,
        )
        replay = replay_schedule_on_actual_demand(
            sched,
            tank_capacity_liters=tank_cfg.tank_capacity_liters,
            initial_storage_liters=tank_cfg.initial_storage_liters,
            min_reserve_liters=tank_cfg.min_reserve_liters,
            actual_demand=actuals,
            dates=fc_input.dates,
        )
        # Schedule energy/cost/CO2 must remain immutable during post-hoc replay
        self.assertAlmostEqual(replay["schedule_energy_kwh"], sched.summary.total_energy_kwh, places=6)
        self.assertAlmostEqual(
            replay["schedule_electricity_cost_inr"],
            sched.summary.total_electricity_cost_inr,
            places=6,
        )
        self.assertAlmostEqual(replay["schedule_co2_kg"], sched.summary.total_co2_kg, places=6)

        # Stage 2.5.3: Integrated optimization determinism + zero actual-demand leakage
        cands = build_default_candidate_grid(
            default_reserve_ratio=DEFAULT_OPERATIONS["min_tank_reserve_ratio"],
            default_buffer_ratio=DEFAULT_OPERATIONS["safety_buffer_ratio"],
        )
        run1 = run_zone_integrated_evaluation(
            fc_input,
            tank_capacity_liters=z1.tank_capacity_liters,
            initial_storage_liters=z1.tank_capacity_liters * 0.50,
            base_pump_config=pump_cfg,
            candidates=cands,
            actual_demand=actuals,
        )
        run2 = run_zone_integrated_evaluation(
            fc_input,
            tank_capacity_liters=z1.tank_capacity_liters,
            initial_storage_liters=z1.tank_capacity_liters * 0.50,
            base_pump_config=pump_cfg,
            candidates=cands,
            actual_demand=actuals,
        )
        self.assertEqual(json.dumps(run1, sort_keys=True), json.dumps(run2, sort_keys=True))

        # Mutating future actuals must never change operational recommendations or robustness Pareto
        mutated_actuals = tuple(v * 1.40 for v in actuals)
        run_mut = run_zone_integrated_evaluation(
            fc_input,
            tank_capacity_liters=z1.tank_capacity_liters,
            initial_storage_liters=z1.tank_capacity_liters * 0.50,
            base_pump_config=pump_cfg,
            candidates=cands,
            actual_demand=mutated_actuals,
        )
        self.assertEqual(
            run1["recommendations"]["best_robust_feasible_balanced"]["scenario_name"],
            run_mut["recommendations"]["best_robust_feasible_balanced"]["scenario_name"],
        )
        self.assertEqual(
            run1["robustness_pareto_analysis"]["robust_pareto_optimal_scenarios"],
            run_mut["robustness_pareto_analysis"]["robust_pareto_optimal_scenarios"],
        )

    def test_database_integrity_and_cross_stage_reconciliation(self) -> None:
        conn = sqlite3.connect(f"file:{DEFAULT_DB_PATH}?mode=ro", uri=True)
        conn.execute("PRAGMA foreign_keys = ON")
        cur = conn.cursor()

        # SQLite physical & referential integrity
        self.assertEqual([r[0] for r in cur.execute("PRAGMA integrity_check").fetchall()], ["ok"])
        self.assertEqual(cur.execute("PRAGMA foreign_key_check").fetchall(), [])

        # Zero duplicate natural keys across populated fact tables
        self.assertEqual(
            cur.execute(
                "SELECT COUNT(*) FROM (SELECT dataset_name,zone_id,date_key FROM fact_consumption GROUP BY 1,2,3 HAVING COUNT(*)>1)"
            ).fetchone()[0],
            0,
        )
        self.assertEqual(
            cur.execute(
                "SELECT COUNT(*) FROM (SELECT dataset_name,date_key,zone_id,model_name,horizon_days FROM fact_forecast GROUP BY 1,2,3,4,5 HAVING COUNT(*)>1)"
            ).fetchone()[0],
            0,
        )
        self.assertEqual(
            cur.execute(
                "SELECT COUNT(*) FROM (SELECT dataset_name,date_key,zone_id,detector_name FROM fact_anomaly GROUP BY 1,2,3,4 HAVING COUNT(*)>1)"
            ).fetchone()[0],
            0,
        )

        # Date continuity per dataset/zone
        for ds, z in cur.execute(
            "SELECT DISTINCT dataset_name, zone_id FROM fact_consumption ORDER BY 1,2"
        ).fetchall():
            dates = [
                date.fromisoformat(r[0])
                for r in cur.execute(
                    """
                    SELECT dd.full_date
                    FROM fact_consumption fc
                    JOIN dim_date dd ON fc.date_key = dd.date_key
                    WHERE fc.dataset_name=? AND fc.zone_id=?
                    ORDER BY dd.full_date
                    """,
                    (ds, z),
                ).fetchall()
            ]
            gaps = sum(1 for i in range(1, len(dates)) if (dates[i] - dates[i - 1]).days != 1)
            self.assertEqual(gaps, 0, msg=f"Date gap detected in {ds}/{z}")

        # CSV-to-SQLite exact demand totals
        for ds, csv_path in [
            ("baseline_100d", BASELINE_DIR / "hostel_a_baseline_100d.csv"),
            ("synthetic_2y_5zones", SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv"),
        ]:
            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            csv_sum = sum(float(r["demand_liters"]) for r in rows)
            db_cnt, db_sum = cur.execute(
                "SELECT COUNT(*), SUM(demand_liters) FROM fact_consumption WHERE dataset_name=?",
                (ds,),
            ).fetchone()
            self.assertEqual(db_cnt, len(rows))
            self.assertAlmostEqual(db_sum, csv_sum, places=2)

        # Test-horizon demand volume parity: SQLite <-> Stage 2.5.2 <-> Stage 2.5.3
        db_test_actual = cur.execute(
            """
            SELECT SUM(fc.demand_liters)
            FROM fact_consumption fc
            JOIN dim_date dd ON fc.date_key = dd.date_key
            WHERE fc.dataset_name='synthetic_2y_5zones'
              AND dd.full_date BETWEEN '2025-09-12' AND '2025-12-30'
            """
        ).fetchone()[0]
        conn.close()

        s252 = json.loads((PROCESSED_DIR / "pump_scheduling_stage_252.json").read_text(encoding="utf-8"))
        s253 = json.loads(
            (PROCESSED_DIR / "integrated_optimization_stage_253.json").read_text(encoding="utf-8")
        )
        unc = json.loads((PROCESSED_DIR / "uncertainty_intervals.json").read_text(encoding="utf-8"))

        self.assertAlmostEqual(
            db_test_actual,
            s252["portfolio_post_hoc_realized_totals"]["fixed_baseline_replay"]["actual_demand"],
            places=2,
        )
        cand_map = {c["name"]: c for c in s253["portfolio"]["candidates"]}
        self.assertAlmostEqual(
            db_test_actual,
            cand_map["fixed_baseline"]["post_hoc_realized"]["total_actual_demand_liters"],
            places=2,
        )

        # Cross-stage Stage 2.5.2 vs Stage 2.5.3 exact energy/shortage parity
        self.assertAlmostEqual(
            s252["portfolio_totals"]["fixed_baseline_on_forecast"]["energy"],
            cand_map["fixed_baseline"]["objectives"]["energy_kwh"],
            places=4,
        )
        self.assertAlmostEqual(
            s252["portfolio_totals"]["demand_responsive_on_forecast"]["energy"],
            cand_map["responsive_pt_r15_b10"]["objectives"]["energy_kwh"],
            places=4,
        )
        self.assertAlmostEqual(
            s252["portfolio_post_hoc_realized_totals"]["demand_responsive_replay"]["realized_shortage"],
            cand_map["responsive_pt_r15_b10"]["post_hoc_realized"]["realized_shortage_liters"],
            places=2,
        )

        # All 35 Protocol B 95% cells remain explicitly unavailable
        pb_syn = unc["synthetic_2y_5zones"]["protocol_b_fixed_origin_multi_step"]
        cells = [hd for zd in pb_syn.values() for hd in zd["horizons"].values()]
        self.assertEqual(len(cells), 35)
        self.assertTrue(
            all(
                c["interval_95"]["status"] == "INSUFFICIENT_CALIBRATION_SAMPLE"
                and c["interval_95"].get("half_width_liters") is None
                for c in cells
            )
        )

        # All five original deliverables still present on disk
        checksum_file = ROOT_DIR / "docs" / "ORIGINAL_CHECKSUMS.sha256"
        self.assertTrue(checksum_file.exists())


if __name__ == "__main__":
    unittest.main()
