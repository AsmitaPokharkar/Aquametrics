"""Unit tests for Stage 2.5.2 pump scheduling, hydraulic/rated power, cost, and CO2 analytics."""

from __future__ import annotations

import math
import unittest

from water_intelligence.analytics.optimization import MASS_BALANCE_TOL, SimulationMode, TankConfig
from water_intelligence.analytics.pump_optimization import (
    PowerMethod,
    PumpScheduleConfig,
    PumpUnit,
    ScheduleStrategy,
    TimeWindow,
    compare_zone_pump_schedules,
    compute_hydraulic_power_kw,
    format_demand_satisfaction,
    lph_to_m3_per_hour,
    lph_to_m3_per_second,
    m3_per_hour_to_lph,
    make_default_tou_windows,
    make_flat_window,
    replay_schedule_on_actual_demand,
    schedule_pumps,
)
from water_intelligence.config import DEFAULT_DB_PATH, PROCESSED_DIR


class TestPumpSchedulingAndEnergy(unittest.TestCase):
    def test_unit_conversions_exact(self) -> None:
        self.assertAlmostEqual(lph_to_m3_per_hour(18000.0), 18.0, places=9)
        self.assertAlmostEqual(m3_per_hour_to_lph(18.0), 18000.0, places=9)
        self.assertAlmostEqual(lph_to_m3_per_second(36000.0), 0.01, places=12)

    def test_hydraulic_power_and_efficiency_physics(self) -> None:
        # Q = 36,000 L/h = 0.01 m3/s, H = 20 m, rho = 1000, g = 9.80665
        # P_hyd = 1000 * 9.80665 * 0.01 * 20 / 1000 = 1.96133 kW
        p_hyd = compute_hydraulic_power_kw(36000.0, 20.0)
        self.assertAlmostEqual(p_hyd, 1.96133, places=5)
        pump = PumpUnit(
            pump_id="P_HYD",
            capacity_lph=36000.0,
            max_hours_per_day=10.0,
            power_method=PowerMethod.HYDRAULIC,
            total_dynamic_head_m=20.0,
            pump_efficiency=0.70,
        )
        self.assertAlmostEqual(pump.hydraulic_power_kw(), 1.96133, places=5)
        self.assertAlmostEqual(pump.electrical_power_kw(), 1.96133 / 0.70, places=5)

    def test_rated_electrical_does_not_double_apply_efficiency(self) -> None:
        pump = PumpUnit(
            pump_id="P_RATED",
            capacity_lph=20000.0,
            power_method=PowerMethod.RATED_ELECTRICAL,
            rated_electrical_power_kw=10.0,
        )
        self.assertIsNone(pump.hydraulic_power_kw())
        self.assertEqual(pump.electrical_power_kw(), 10.0)
        # Mixing head/efficiency into rated_electrical MUST raise ValueError
        with self.assertRaises(ValueError):
            PumpUnit(
                pump_id="BAD",
                capacity_lph=20000.0,
                power_method=PowerMethod.RATED_ELECTRICAL,
                rated_electrical_power_kw=10.0,
                pump_efficiency=0.7,
            ).validate()
        # Mixing rated kW into hydraulic MUST raise ValueError
        with self.assertRaises(ValueError):
            PumpUnit(
                pump_id="BAD2",
                capacity_lph=20000.0,
                power_method=PowerMethod.HYDRAULIC,
                total_dynamic_head_m=20.0,
                pump_efficiency=0.7,
                rated_electrical_power_kw=10.0,
            ).validate()

    def test_tariff_and_co2_calculations_and_tou_window_priority(self) -> None:
        pump = PumpUnit("P1", 10000.0, max_hours_per_day=8.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=5.0)
        tou = make_default_tou_windows(off_peak_tariff_inr_per_kwh=6.0, peak_tariff_inr_per_kwh=10.0)
        pcfg = PumpScheduleConfig(pumps=(pump,), time_windows=tou, grid_co2_kg_per_kwh=0.8)
        tcfg = TankConfig(50000.0, 20000.0, 10000.0, 0.0, "test_tou", 1)
        # Demand=20,000, target_end=10,000 -> need 10,000 L = 1 h at 5 kW = 5 kWh
        res = schedule_pumps(tcfg, pcfg, (20000.0,), ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        rec = res.daily_records[0]
        self.assertAlmostEqual(rec.runtime_hours, 1.0, places=6)
        self.assertAlmostEqual(rec.energy_kwh, 5.0, places=6)
        # Must pick cheapest off-peak window (6.0 INR/kWh)
        self.assertAlmostEqual(rec.electricity_cost_inr, 30.0, places=6)
        self.assertAlmostEqual(rec.co2_kg, 4.0, places=6)
        self.assertEqual(rec.allocations[0].window_name, "off_peak_night")

    def test_operating_window_restriction_blocks_non_permitted_hours(self) -> None:
        pump = PumpUnit("P1", 10000.0, max_hours_per_day=24.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=5.0)
        windows = (
            TimeWindow("blackout", 0, 20, 1.0, is_permitted=False),
            TimeWindow("allowed", 20, 22, 8.0, is_permitted=True),  # only 2h allowed
            TimeWindow("blackout2", 22, 24, 1.0, is_permitted=False),
        )
        pcfg = PumpScheduleConfig(pumps=(pump,), time_windows=windows, grid_co2_kg_per_kwh=0.8)
        tcfg = TankConfig(100000.0, 0.0, 10000.0, 0.0, "window_test", 1)
        res = schedule_pumps(tcfg, pcfg, (30000.0,), ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        rec = res.daily_records[0]
        # Can only pump 2 h * 10,000 = 20,000 L (short of 30,000 demand + 10,000 reserve)
        self.assertAlmostEqual(rec.runtime_hours, 2.0, places=6)
        self.assertAlmostEqual(rec.pumped_liters, 20000.0, places=6)
        self.assertTrue(rec.capacity_limited)
        self.assertAlmostEqual(rec.unmet_demand_liters, 10000.0, places=6)
        self.assertFalse(res.summary.is_feasible)
        self.assertEqual(rec.allocations[0].window_name, "allowed")

    def test_pump_capacity_and_station_runtime_limit_with_multiple_pumps(self) -> None:
        # P_EFF is more efficient (0.4 kWh/kL) than P_OLD (0.6 kWh/kL)
        p_eff = PumpUnit("P_EFF", 10000.0, max_hours_per_day=2.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=4.0)
        p_old = PumpUnit("P_OLD", 10000.0, max_hours_per_day=5.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=6.0)
        pcfg = PumpScheduleConfig(
            pumps=(p_old, p_eff),
            time_windows=make_flat_window(7.0),
            grid_co2_kg_per_kwh=0.8,
            max_total_station_hours_per_day=3.0,
        )
        tcfg = TankConfig(100000.0, 0.0, 0.0, 0.0, "multi_pump", 1)
        # Need 50,000 L (5 h total), station capped at 3 h -> 2 h P_EFF + 1 h P_OLD = 30,000 L
        res = schedule_pumps(tcfg, pcfg, (50000.0,), ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        rec = res.daily_records[0]
        self.assertAlmostEqual(rec.runtime_hours, 3.0, places=6)
        self.assertAlmostEqual(rec.pumped_liters, 30000.0, places=6)
        self.assertAlmostEqual(rec.energy_kwh, 2.0 * 4.0 + 1.0 * 6.0, places=6)
        self.assertEqual(rec.allocations[0].pump_id, "P_EFF")
        self.assertEqual(rec.allocations[1].pump_id, "P_OLD")
        self.assertTrue(rec.capacity_limited)
        self.assertFalse(res.summary.is_feasible)

    def test_overflow_avoidance_and_zero_demand_zero_runtime(self) -> None:
        pump = PumpUnit("P1", 20000.0, max_hours_per_day=12.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=10.0)
        pcfg = PumpScheduleConfig(pumps=(pump,), time_windows=make_flat_window(6.5), grid_co2_kg_per_kwh=0.8)
        # Full tank, zero demand -> zero pumping, zero energy, zero overflow
        tcfg = TankConfig(50000.0, 50000.0, 10000.0, 0.0, "zero_demand", 3)
        res = schedule_pumps(tcfg, pcfg, (0.0, 0.0, 0.0), ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        self.assertAlmostEqual(res.summary.total_runtime_hours, 0.0)
        self.assertAlmostEqual(res.summary.total_pumped_liters, 0.0)
        self.assertAlmostEqual(res.summary.total_energy_kwh, 0.0)
        self.assertAlmostEqual(res.summary.total_overflow_liters, 0.0)
        self.assertTrue(res.summary.is_feasible)

    def test_invalid_configs_rejected(self) -> None:
        valid_pump = PumpUnit("P1", 10000.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=5.0)
        with self.assertRaises(ValueError):
            PumpScheduleConfig(pumps=(), time_windows=make_flat_window(6.0), grid_co2_kg_per_kwh=0.8).validate()
        with self.assertRaises(ValueError):
            PumpScheduleConfig(pumps=(valid_pump, valid_pump), time_windows=make_flat_window(6.0), grid_co2_kg_per_kwh=0.8).validate()
        with self.assertRaises(ValueError):
            PumpScheduleConfig(
                pumps=(valid_pump,),
                time_windows=(TimeWindow("a", 0, 12, 5.0), TimeWindow("b", 10, 24, 6.0)),
                grid_co2_kg_per_kwh=0.8,
            ).validate()
        with self.assertRaises(ValueError):
            PumpScheduleConfig(pumps=(valid_pump,), time_windows=make_flat_window(6.0), grid_co2_kg_per_kwh=-0.1).validate()
        with self.assertRaises(ValueError):
            PumpUnit("P", 10000.0, power_method=PowerMethod.HYDRAULIC, total_dynamic_head_m=20.0, pump_efficiency=1.5).validate()
        with self.assertRaises(ValueError):
            PumpUnit("P", -10.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=5.0).validate()
        with self.assertRaises(ValueError):
            TimeWindow("bad", 12, 6, 5.0).validate()

    def test_deterministic_and_mass_balance_integrated_with_stage_251(self) -> None:
        pump = PumpUnit("P1", 15000.0, max_hours_per_day=10.0, power_method=PowerMethod.HYDRAULIC, total_dynamic_head_m=25.0, pump_efficiency=0.72)
        pcfg = PumpScheduleConfig(
            pumps=(pump,),
            time_windows=make_default_tou_windows(6.5, 9.5),
            grid_co2_kg_per_kwh=0.8,
            fixed_baseline_hours_per_day=3.0,
            target_reserve_buffer_ratio=0.1,
        )
        tcfg = TankConfig(60000.0, 25000.0, 10000.0, 0.0, "det_test", 5)
        dem = (30000.0, 45000.0, 20000.0, 50000.0, 35000.0)
        r1 = schedule_pumps(tcfg, pcfg, dem, ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        r2 = schedule_pumps(tcfg, pcfg, dem, ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        self.assertEqual(r1.to_dict(), r2.to_dict())
        self.assertLessEqual(r1.summary.max_daily_mass_balance_error_liters, MASS_BALANCE_TOL)
        self.assertLessEqual(r1.summary.cumulative_mass_balance_error_liters, MASS_BALANCE_TOL)
        self.assertFalse(r1.summary.is_globally_optimal)

    def test_oracle_isolation_and_no_rounded_100_shortage_masking(self) -> None:
        disp = format_demand_satisfaction(99.997, 15.0)
        self.assertTrue(disp.startswith("<100%"))
        self.assertIn("shortage", disp)

        if not DEFAULT_DB_PATH.exists():
            self.skipTest("SQLite DB not found")
        pump = PumpUnit("Z1_P1", 20000.0, max_hours_per_day=12.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=10.0)
        pcfg = PumpScheduleConfig(
            pumps=(pump,),
            time_windows=make_default_tou_windows(6.5, 9.5),
            grid_co2_kg_per_kwh=0.8,
            fixed_baseline_hours_per_day=3.0,
            target_reserve_buffer_ratio=0.1,
        )
        comp = compare_zone_pump_schedules("Z1", 75000.0, 37500.0, 11250.0, pcfg)
        self.assertFalse(comp["scenarios"]["fixed_baseline_on_forecast"]["is_theoretical_oracle"])
        self.assertFalse(comp["scenarios"]["demand_responsive_on_forecast"]["is_theoretical_oracle"])
        self.assertTrue(comp["scenarios"]["oracle_benchmark_on_actuals"]["is_theoretical_oracle"])
        self.assertIn("ORACLE_BENCHMARK_ONLY", comp["scenarios"]["oracle_benchmark_on_actuals"]["mode_label"])
        # Baseline and responsive must share identical demand_liters series total (fair comparison)
        self.assertAlmostEqual(
            comp["scenarios"]["fixed_baseline_on_forecast"]["total_demand_liters"],
            comp["scenarios"]["demand_responsive_on_forecast"]["total_demand_liters"],
            places=4,
        )

    def test_future_demand_mutation_does_not_leak_into_earlier_day_dispatch(self) -> None:
        pump = PumpUnit("P1", 15000.0, max_hours_per_day=10.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=7.5)
        pcfg = PumpScheduleConfig(pumps=(pump,), time_windows=make_flat_window(6.5), grid_co2_kg_per_kwh=0.8)
        tcfg = TankConfig(60000.0, 20000.0, 10000.0, 0.0, "leak_test", 4)
        d1 = (20000.0, 25000.0, 30000.0, 22000.0)
        d2 = (20000.0, 25000.0, 99999.0, 88888.0)  # mutate days 2 and 3
        r1 = schedule_pumps(tcfg, pcfg, d1, ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        r2 = schedule_pumps(tcfg, pcfg, d2, ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        for day in (0, 1):
            self.assertEqual(r1.daily_records[day].pumped_liters, r2.daily_records[day].pumped_liters)
            self.assertEqual(r1.daily_records[day].energy_kwh, r2.daily_records[day].energy_kwh)

    def test_paired_post_hoc_replay_immutability_and_attribution(self) -> None:
        pump = PumpUnit("P1", 10000.0, max_hours_per_day=10.0, power_method=PowerMethod.RATED_ELECTRICAL, rated_electrical_power_kw=5.0)
        pcfg = PumpScheduleConfig(
            pumps=(pump,),
            time_windows=make_flat_window(7.0),
            grid_co2_kg_per_kwh=0.8,
            fixed_baseline_hours_per_day=3.0,  # 30,000 L/day fixed
            target_reserve_buffer_ratio=0.0,
        )
        tcfg = TankConfig(50000.0, 20000.0, 10000.0, 0.0, "replay_test", 2)
        forecast = (15000.0, 15000.0)
        actuals = (35000.0, 35000.0)  # higher than forecast

        base_sched = schedule_pumps(tcfg, pcfg, forecast, ScheduleStrategy.FIXED_BASELINE, SimulationMode.FORECAST_DRIVEN)
        resp_sched = schedule_pumps(tcfg, pcfg, forecast, ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC, SimulationMode.FORECAST_DRIVEN)
        base_before = base_sched.to_dict()
        resp_before = resp_sched.to_dict()

        base_rep = replay_schedule_on_actual_demand(base_sched, 50000.0, 20000.0, 10000.0, actuals)
        resp_rep = replay_schedule_on_actual_demand(resp_sched, 50000.0, 20000.0, 10000.0, actuals)

        # Replay must NOT mutate either original schedule
        self.assertEqual(base_sched.to_dict(), base_before)
        self.assertEqual(resp_sched.to_dict(), resp_before)
        # Same actual demand evaluated for both
        self.assertEqual(base_rep["total_actual_demand_liters"], resp_rep["total_actual_demand_liters"])
        self.assertEqual(base_rep["total_actual_demand_liters"], 70000.0)
        # Energy, cost, CO2 stay attributed to original forecast-basis schedules
        self.assertEqual(base_rep["schedule_energy_kwh"], base_sched.summary.total_energy_kwh)
        self.assertEqual(base_rep["schedule_electricity_cost_inr"], base_sched.summary.total_electricity_cost_inr)
        self.assertEqual(base_rep["schedule_co2_kg"], base_sched.summary.total_co2_kg)
        self.assertEqual(resp_rep["schedule_energy_kwh"], resp_sched.summary.total_energy_kwh)
        self.assertEqual(resp_rep["schedule_electricity_cost_inr"], resp_sched.summary.total_electricity_cost_inr)
        self.assertEqual(resp_rep["schedule_co2_kg"], resp_sched.summary.total_co2_kg)
        # Leaner responsive schedule must show larger realized shortage & infeasibility
        self.assertGreater(resp_rep["realized_shortage_liters"], base_rep["realized_shortage_liters"])
        self.assertFalse(resp_rep["is_feasible_realized"])
        self.assertGreater(resp_rep["realized_days_below_reserve"], 0)

    def test_persisted_stage_252_portfolio_reconciles_with_zones(self) -> None:
        import json

        path = PROCESSED_DIR / "pump_scheduling_stage_252.json"
        if not path.exists():
            self.skipTest("pump_scheduling_stage_252.json not yet generated")
        rep = json.loads(path.read_text(encoding="utf-8"))
        for rkey in ("fixed_baseline_replay", "demand_responsive_replay"):
            port = rep["portfolio_post_hoc_realized_totals"][rkey]
            z_actual = sum(z["post_hoc_realized_demand_comparison"][rkey]["total_actual_demand_liters"] for z in rep["zones"].values())
            z_deliv = sum(z["post_hoc_realized_demand_comparison"][rkey]["total_delivered_liters"] for z in rep["zones"].values())
            z_short = sum(z["post_hoc_realized_demand_comparison"][rkey]["realized_shortage_liters"] for z in rep["zones"].values())
            z_over = sum(z["post_hoc_realized_demand_comparison"][rkey]["realized_overflow_liters"] for z in rep["zones"].values())
            z_kwh = sum(z["post_hoc_realized_demand_comparison"][rkey]["schedule_energy_kwh"] for z in rep["zones"].values())
            z_cost = sum(z["post_hoc_realized_demand_comparison"][rkey]["schedule_electricity_cost_inr"] for z in rep["zones"].values())
            z_co2 = sum(z["post_hoc_realized_demand_comparison"][rkey]["schedule_co2_kg"] for z in rep["zones"].values())
            self.assertAlmostEqual(port["actual_demand"], z_actual, places=2)
            self.assertAlmostEqual(port["delivered"], z_deliv, places=2)
            self.assertAlmostEqual(port["realized_shortage"], z_short, places=2)
            self.assertAlmostEqual(port["realized_overflow"], z_over, places=2)
            self.assertAlmostEqual(port["schedule_energy"], z_kwh, places=2)
            self.assertAlmostEqual(port["schedule_cost"], z_cost, places=2)
            self.assertAlmostEqual(port["schedule_co2"], z_co2, places=2)
        # Ensure both replays evaluated the exact same portfolio actual demand
        self.assertAlmostEqual(
            rep["portfolio_post_hoc_realized_totals"]["fixed_baseline_replay"]["actual_demand"],
            rep["portfolio_post_hoc_realized_totals"]["demand_responsive_replay"]["actual_demand"],
            places=2,
        )


if __name__ == "__main__":
    unittest.main()
