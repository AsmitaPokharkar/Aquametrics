"""Unit tests for Stage 2.5.1 tank capacity and daily water-balance simulation engine."""

from __future__ import annotations

import unittest

from water_intelligence.analytics.optimization import (
    MASS_BALANCE_TOL,
    SimulationMode,
    TankConfig,
    run_zone_three_mode_comparison,
    simulate_tank_balance,
)
from water_intelligence.config import DEFAULT_DB_PATH


class TestTankWaterBalance(unittest.TestCase):
    def _assert_conservation(self, result) -> None:
        s = result.summary
        cap = s.tank_capacity_liters
        self.assertLessEqual(s.max_daily_mass_balance_error_liters, MASS_BALANCE_TOL)
        self.assertLessEqual(s.cumulative_mass_balance_error_liters, MASS_BALANCE_TOL)
        for r in result.daily_records:
            self.assertGreaterEqual(r.starting_storage_liters, 0.0)
            self.assertLessEqual(r.starting_storage_liters, cap)
            self.assertGreaterEqual(r.ending_storage_liters, 0.0)
            self.assertLessEqual(r.ending_storage_liters, cap)
            self.assertGreaterEqual(r.overflow_liters, 0.0)
            self.assertGreaterEqual(r.unmet_demand_liters, 0.0)
            # Non-negative sign convention: Ending = Start + Inflow - Demand - Overflow + Unmet
            lhs = r.ending_storage_liters
            rhs = (
                r.starting_storage_liters
                + r.inflow_liters
                - r.demand_liters
                - r.overflow_liters
                + r.unmet_demand_liters
            )
            self.assertAlmostEqual(lhs, rhs, places=6)

    def test_conservation_of_water_mass_variable_series(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=1000.0,
            initial_storage_liters=400.0,
            min_reserve_liters=150.0,
            daily_inflow_liters=(200.0, 900.0, 0.0, 50.0, 1200.0),
            demand_source="synthetic_variable_test",
            simulation_days=5,
        )
        demands = (300.0, 100.0, 1100.0, 150.0, 50.0)
        res = simulate_tank_balance(cfg, demands, SimulationMode.FORECAST_DRIVEN)
        self._assert_conservation(res)
        self.assertGreater(res.summary.total_overflow_liters, 0.0)
        self.assertGreater(res.summary.total_shortage_liters, 0.0)

    def test_tank_overflow_never_discarded(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=500.0,
            initial_storage_liters=400.0,
            min_reserve_liters=50.0,
            daily_inflow_liters=200.0,
            demand_source="overflow_test",
            simulation_days=2,
        )
        res = simulate_tank_balance(cfg, demand=50.0, mode=SimulationMode.FIXED_DEMAND)
        self._assert_conservation(res)
        # Day 0: 400 + 200 - 50 = 550 -> end=500, overflow=50
        self.assertAlmostEqual(res.daily_records[0].ending_storage_liters, 500.0)
        self.assertAlmostEqual(res.daily_records[0].overflow_liters, 50.0)
        # Day 1: 500 + 200 - 50 = 650 -> end=500, overflow=150
        self.assertAlmostEqual(res.daily_records[1].ending_storage_liters, 500.0)
        self.assertAlmostEqual(res.daily_records[1].overflow_liters, 150.0)
        self.assertAlmostEqual(res.summary.total_overflow_liters, 200.0)

    def test_storage_depletion_hits_zero_and_tracks_shortage(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=500.0,
            initial_storage_liters=100.0,
            min_reserve_liters=50.0,
            daily_inflow_liters=0.0,
            demand_source="depletion_test",
            simulation_days=3,
        )
        res = simulate_tank_balance(cfg, demand=60.0, mode=SimulationMode.FIXED_DEMAND)
        self._assert_conservation(res)
        # Day 0: 100-60=40 (below reserve 50), unmet=0
        self.assertAlmostEqual(res.daily_records[0].ending_storage_liters, 40.0)
        self.assertAlmostEqual(res.daily_records[0].unmet_demand_liters, 0.0)
        self.assertTrue(res.daily_records[0].below_reserve)
        self.assertAlmostEqual(res.daily_records[0].available_reserve_liters, 0.0)
        # Day 1: 40 available, demand 60 -> end=0, unmet=20
        self.assertAlmostEqual(res.daily_records[1].ending_storage_liters, 0.0)
        self.assertAlmostEqual(res.daily_records[1].unmet_demand_liters, 20.0)
        # Day 2: 0 available, demand 60 -> end=0, unmet=60
        self.assertAlmostEqual(res.daily_records[2].ending_storage_liters, 0.0)
        self.assertAlmostEqual(res.daily_records[2].unmet_demand_liters, 60.0)
        self.assertAlmostEqual(res.summary.total_shortage_liters, 80.0)
        self.assertEqual(res.summary.days_below_reserve, 3)
        self.assertAlmostEqual(res.summary.demand_satisfaction_pct, round(100.0 / 180.0 * 100.0, 4))

    def test_minimum_reserve_constraint_tracking_and_enforcement(self) -> None:
        base = dict(
            tank_capacity_liters=1000.0,
            initial_storage_liters=300.0,
            min_reserve_liters=200.0,
            daily_inflow_liters=0.0,
            demand_source="reserve_test",
            simulation_days=2,
        )
        # Physical drawdown allowed: drops below reserve, records days_below_reserve
        open_res = simulate_tank_balance(
            TankConfig(**base, enforce_reserve_floor=False),
            demand=150.0,
            mode=SimulationMode.FIXED_DEMAND,
        )
        self._assert_conservation(open_res)
        self.assertEqual(open_res.summary.days_below_reserve, 2)
        self.assertAlmostEqual(open_res.daily_records[0].ending_storage_liters, 150.0)
        self.assertAlmostEqual(open_res.summary.total_shortage_liters, 0.0)

        # Strict reserve floor enforced: never drops below 200 L, excess becomes unmet demand
        floor_res = simulate_tank_balance(
            TankConfig(**base, enforce_reserve_floor=True),
            demand=150.0,
            mode=SimulationMode.FIXED_DEMAND,
        )
        self._assert_conservation(floor_res)
        self.assertEqual(floor_res.summary.days_below_reserve, 0)
        self.assertAlmostEqual(floor_res.daily_records[0].ending_storage_liters, 200.0)
        self.assertAlmostEqual(floor_res.daily_records[0].unmet_demand_liters, 50.0)
        self.assertAlmostEqual(floor_res.daily_records[1].ending_storage_liters, 200.0)
        self.assertAlmostEqual(floor_res.daily_records[1].unmet_demand_liters, 150.0)
        self.assertAlmostEqual(floor_res.summary.total_shortage_liters, 200.0)

    def test_zero_demand_fills_and_overflows(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=200.0,
            initial_storage_liters=100.0,
            min_reserve_liters=20.0,
            daily_inflow_liters=75.0,
            demand_source="zero_demand_test",
            simulation_days=3,
        )
        res = simulate_tank_balance(cfg, demand=0.0, mode=SimulationMode.FIXED_DEMAND)
        self._assert_conservation(res)
        self.assertAlmostEqual(res.summary.demand_satisfaction_pct, 100.0)
        self.assertAlmostEqual(res.summary.total_shortage_liters, 0.0)
        # Total inflow 225, room 100 -> overflow 125
        self.assertAlmostEqual(res.summary.total_overflow_liters, 125.0)
        self.assertAlmostEqual(res.summary.final_storage_liters, 200.0)

    def test_insufficient_inflow_gradual_depletion(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=1000.0,
            initial_storage_liters=150.0,
            min_reserve_liters=100.0,
            daily_inflow_liters=50.0,
            demand_source="insufficient_inflow_test",
            simulation_days=5,
        )
        res = simulate_tank_balance(cfg, demand=100.0, mode=SimulationMode.FIXED_DEMAND)
        self._assert_conservation(res)
        # Net -50/day: end = [100, 50, 0, 0, 0], unmet = [0, 0, 0, 50, 50]
        self.assertEqual(
            [r.ending_storage_liters for r in res.daily_records],
            [100.0, 50.0, 0.0, 0.0, 0.0],
        )
        self.assertAlmostEqual(res.summary.total_shortage_liters, 100.0)
        self.assertEqual(res.summary.days_with_shortage, 2)
        self.assertEqual(res.summary.days_below_reserve, 4)

    def test_full_tank_balanced_and_excess_inflow(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=500.0,
            initial_storage_liters=500.0,
            min_reserve_liters=100.0,
            daily_inflow_liters=120.0,
            demand_source="full_tank_balanced",
            simulation_days=3,
        )
        bal = simulate_tank_balance(cfg, demand=120.0, mode=SimulationMode.FIXED_DEMAND)
        self._assert_conservation(bal)
        self.assertAlmostEqual(bal.summary.total_overflow_liters, 0.0)
        self.assertAlmostEqual(bal.summary.tank_utilization_pct, 100.0)

        over = simulate_tank_balance(cfg, demand=100.0, mode=SimulationMode.FIXED_DEMAND)
        self._assert_conservation(over)
        self.assertAlmostEqual(over.summary.total_overflow_liters, 60.0)
        self.assertAlmostEqual(over.summary.final_storage_liters, 500.0)

    def test_invalid_configurations_rejected(self) -> None:
        valid = dict(
            tank_capacity_liters=500.0,
            initial_storage_liters=250.0,
            min_reserve_liters=50.0,
            daily_inflow_liters=100.0,
            demand_source="valid",
            simulation_days=3,
        )
        bad_configs = [
            valid | {"tank_capacity_liters": 0.0},
            valid | {"tank_capacity_liters": -100.0},
            valid | {"initial_storage_liters": -1.0},
            valid | {"initial_storage_liters": 600.0},
            valid | {"min_reserve_liters": -5.0},
            valid | {"min_reserve_liters": 550.0},
            valid | {"daily_inflow_liters": -10.0},
            valid | {"daily_inflow_liters": (10.0, 20.0)},  # wrong length
            valid | {"simulation_days": 0},
            valid | {"demand_source": "   "},
            valid | {"tank_capacity_liters": float("nan")},
            valid | {"enforce_reserve_floor": True, "initial_storage_liters": 10.0},
        ]
        for kw in bad_configs:
            with self.assertRaises(ValueError, msg=f"Should reject {kw}"):
                simulate_tank_balance(TankConfig(**kw), demand=50.0, mode=SimulationMode.FIXED_DEMAND)

        good_cfg = TankConfig(**valid)
        with self.assertRaises(ValueError):
            simulate_tank_balance(good_cfg, demand=-5.0, mode=SimulationMode.FIXED_DEMAND)
        with self.assertRaises(ValueError):
            simulate_tank_balance(good_cfg, demand=(10.0, 20.0), mode=SimulationMode.FIXED_DEMAND)
        with self.assertRaises(ValueError):
            simulate_tank_balance(good_cfg, demand=50.0, mode="fixed_demand")  # type: ignore[arg-type]

    def test_deterministic_simulation(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=1000.0,
            initial_storage_liters=450.0,
            min_reserve_liters=150.0,
            daily_inflow_liters=(100.0, 250.0, 0.0, 500.0),
            demand_source="determinism_test",
            simulation_days=4,
        )
        dem = (180.0, 90.0, 400.0, 300.0)
        r1 = simulate_tank_balance(cfg, dem, SimulationMode.FORECAST_DRIVEN).to_dict()
        r2 = simulate_tank_balance(cfg, dem, SimulationMode.FORECAST_DRIVEN).to_dict()
        self.assertEqual(r1, r2)

    def test_oracle_labeling_and_mode_separation(self) -> None:
        cfg = TankConfig(
            tank_capacity_liters=1000.0,
            initial_storage_liters=500.0,
            min_reserve_liters=100.0,
            daily_inflow_liters=100.0,
            demand_source="label_test",
            simulation_days=2,
        )
        r_fix = simulate_tank_balance(cfg, 100.0, SimulationMode.FIXED_DEMAND)
        r_fc = simulate_tank_balance(cfg, (100.0, 120.0), SimulationMode.FORECAST_DRIVEN)
        r_or = simulate_tank_balance(cfg, (100.0, 120.0), SimulationMode.ORACLE_ACTUAL)
        self.assertFalse(r_fix.summary.is_theoretical_oracle)
        self.assertFalse(r_fc.summary.is_theoretical_oracle)
        self.assertTrue(r_or.summary.is_theoretical_oracle)
        self.assertIn("ORACLE_BENCHMARK_ONLY", r_or.summary.mode_label)

    def test_readonly_sqlite_three_mode_comparison(self) -> None:
        if not DEFAULT_DB_PATH.exists():
            self.skipTest("SQLite DB not found")
        out = run_zone_three_mode_comparison(
            zone_id="Z1",
            tank_capacity_liters=75000.0,
            initial_storage_liters=37500.0,
            min_reserve_liters=11250.0,
            daily_inflow_liters=50000.0,
            fixed_daily_demand_liters=50000.0,
        )
        self.assertEqual(
            sorted(out["scenarios"].keys()),
            ["fixed_demand", "forecast_driven", "oracle_actual"],
        )
        self.assertEqual(out["n_days"], 110)
        self.assertTrue(out["scenarios"]["oracle_actual"]["is_theoretical_oracle"])
        self.assertFalse(out["scenarios"]["forecast_driven"]["is_theoretical_oracle"])


if __name__ == "__main__":
    unittest.main()
