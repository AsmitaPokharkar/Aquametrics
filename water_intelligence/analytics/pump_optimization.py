"""Modular deterministic pump scheduling, energy, cost, and CO2 analytics (Stage 2.5.2).

Integrates strictly with Stage 2.5.1 (``water_intelligence.analytics.optimization``)
through its public interfaces (``TankConfig``, ``SimulationMode``,
``simulate_tank_balance``) without duplicating tank water-balance logic.

Scope & Methodological Honesty:
- Pure Python standard-library implementation (no third-party solvers required).
- Schedules are **deterministic heuristics**, NOT claimed to be globally optimal
  (no LP/MILP optimality proof is claimed).
- Supports two mutually exclusive electrical power calculation methods:
    1. ``hydraulic_head_efficiency``:
         Q (m3/s) = flow_rate_lph / 3_600_000
         P_hyd (kW) = density (kg/m3) * gravity (m/s2) * Q (m3/s) * head (m) / 1000
         P_elec (kW) = P_hyd (kW) / pump_efficiency
    2. ``rated_electrical_power``:
         P_elec (kW) = rated_electrical_power_kw  (efficiency is NOT applied again)
- Enforces strict separation between:
    - ``fixed_baseline`` (fixed operating hours, evaluated on forecast demand)
    - ``demand_responsive_heuristic`` (uses predicted demand only)
    - ``oracle_benchmark`` (theoretical benchmark using actual future demand;
      marked non-operational)
- All infrastructure specs, tariffs, and emission factors are configurable
  assumptions and must be replaced with verified campus data before deployment.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

from water_intelligence.analytics.optimization import (
    MASS_BALANCE_TOL,
    SimulationMode,
    TankConfig,
    TankSimulationResult,
    simulate_tank_balance,
)
from water_intelligence.config import DEFAULT_DB_PATH, DEFAULT_OPERATIONS, DEFAULT_ZONES, PROCESSED_DIR

STANDARD_WATER_DENSITY_KG_M3 = 1000.0
STANDARD_GRAVITY_M_S2 = 9.80665
LITERS_PER_M3 = 1000.0
SECONDS_PER_HOUR = 3600.0
HOUR_TOL = 1e-9


class PowerMethod(str, Enum):
    """Mutually exclusive methods for computing pump electrical input power."""

    HYDRAULIC = "hydraulic_head_efficiency"
    RATED_ELECTRICAL = "rated_electrical_power"


class ScheduleStrategy(str, Enum):
    """Supported deterministic pump-scheduling strategies."""

    FIXED_BASELINE = "fixed_baseline_heuristic"
    DEMAND_RESPONSIVE_HEURISTIC = "demand_responsive_heuristic"


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def lph_to_m3_per_hour(flow_lph: float) -> float:
    """Convert volumetric flow rate from L/h to m3/h."""
    return _require_finite("flow_lph", flow_lph) / LITERS_PER_M3


def m3_per_hour_to_lph(flow_m3h: float) -> float:
    """Convert volumetric flow rate from m3/h to L/h."""
    return _require_finite("flow_m3h", flow_m3h) * LITERS_PER_M3


def lph_to_m3_per_second(flow_lph: float) -> float:
    """Convert volumetric flow rate from L/h to SI m3/s."""
    return _require_finite("flow_lph", flow_lph) / (LITERS_PER_M3 * SECONDS_PER_HOUR)


def compute_hydraulic_power_kw(
    flow_rate_lph: float,
    total_dynamic_head_m: float,
    density_kg_m3: float = STANDARD_WATER_DENSITY_KG_M3,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> float:
    """Compute hydraulic shaft/fluid power in kW: rho * g * Q * H / 1000."""
    q = lph_to_m3_per_second(flow_rate_lph)
    h = _require_finite("total_dynamic_head_m", total_dynamic_head_m)
    rho = _require_finite("density_kg_m3", density_kg_m3)
    g = _require_finite("gravity_m_s2", gravity_m_s2)
    if q < 0.0:
        raise ValueError(f"flow_rate_lph must be >= 0, got {flow_rate_lph}.")
    if h <= 0.0:
        raise ValueError(f"total_dynamic_head_m must be > 0, got {h}.")
    if rho <= 0.0:
        raise ValueError(f"density_kg_m3 must be > 0, got {rho}.")
    if g <= 0.0:
        raise ValueError(f"gravity_m_s2 must be > 0, got {g}.")
    return (rho * g * q * h) / 1000.0


def format_demand_satisfaction(pct: float, total_shortage_liters: float) -> str:
    """Format demand satisfaction without masking real shortages as rounded 100%."""
    if total_shortage_liters > MASS_BALANCE_TOL and pct >= 99.995:
        return f"<100% ({pct:.4f}% — shortage={total_shortage_liters:,.2f} L)"
    return f"{pct:.2f}%"


@dataclass(frozen=True)
class TimeWindow:
    """Hourly operating/tariff window within a single 24-hour day [start_hour, end_hour)."""

    name: str
    start_hour: int
    end_hour: int
    tariff_inr_per_kwh: float
    is_permitted: bool = True

    @property
    def duration_hours(self) -> float:
        return float(self.end_hour - self.start_hour)

    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TimeWindow.name must be non-empty.")
        if (
            isinstance(self.start_hour, bool)
            or isinstance(self.end_hour, bool)
            or not isinstance(self.start_hour, int)
            or not isinstance(self.end_hour, int)
        ):
            raise ValueError("TimeWindow start_hour and end_hour must be integers.")
        if not (0 <= self.start_hour < self.end_hour <= 24):
            raise ValueError(
                f"TimeWindow '{self.name}' must satisfy 0 <= start < end <= 24, "
                f"got [{self.start_hour}, {self.end_hour})."
            )
        tariff = _require_finite("tariff_inr_per_kwh", self.tariff_inr_per_kwh)
        if tariff < 0.0:
            raise ValueError(
                f"TimeWindow '{self.name}' tariff_inr_per_kwh must be >= 0, got {tariff}."
            )


def make_default_tou_windows(
    off_peak_tariff_inr_per_kwh: float,
    peak_tariff_inr_per_kwh: float,
) -> tuple[TimeWindow, ...]:
    """Build standard illustrative 24h time-of-use windows (non-overlapping)."""
    return (
        TimeWindow("off_peak_night", 0, 6, off_peak_tariff_inr_per_kwh, is_permitted=True),
        TimeWindow("standard_day", 6, 17, off_peak_tariff_inr_per_kwh, is_permitted=True),
        TimeWindow("peak_evening", 17, 22, peak_tariff_inr_per_kwh, is_permitted=True),
        TimeWindow("off_peak_late", 22, 24, off_peak_tariff_inr_per_kwh, is_permitted=True),
    )


def make_flat_window(tariff_inr_per_kwh: float, start_hour: int = 0, end_hour: int = 24) -> tuple[TimeWindow, ...]:
    """Build a single flat-tariff operating window."""
    return (TimeWindow("flat_window", start_hour, end_hour, tariff_inr_per_kwh, is_permitted=True),)


@dataclass(frozen=True)
class PumpUnit:
    """Single pump specification using either hydraulic OR rated electrical power."""

    pump_id: str
    capacity_lph: float
    max_hours_per_day: float = 24.0
    power_method: PowerMethod = PowerMethod.HYDRAULIC
    total_dynamic_head_m: float | None = None
    pump_efficiency: float | None = None
    rated_electrical_power_kw: float | None = None
    water_density_kg_m3: float = STANDARD_WATER_DENSITY_KG_M3
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2

    def validate(self) -> None:
        if not isinstance(self.pump_id, str) or not self.pump_id.strip():
            raise ValueError("PumpUnit.pump_id must be a non-empty string.")
        cap = _require_finite("capacity_lph", self.capacity_lph)
        if cap <= 0.0:
            raise ValueError(f"Pump '{self.pump_id}' capacity_lph must be > 0, got {cap}.")
        mh = _require_finite("max_hours_per_day", self.max_hours_per_day)
        if mh < 0.0 or mh > 24.0:
            raise ValueError(
                f"Pump '{self.pump_id}' max_hours_per_day must satisfy 0 <= h <= 24, got {mh}."
            )
        if not isinstance(self.power_method, PowerMethod):
            raise ValueError(f"power_method must be a PowerMethod enum, got {self.power_method!r}.")

        if self.power_method == PowerMethod.HYDRAULIC:
            if self.rated_electrical_power_kw is not None:
                raise ValueError(
                    f"Pump '{self.pump_id}': cannot mix hydraulic_head_efficiency with "
                    "rated_electrical_power_kw."
                )
            if self.total_dynamic_head_m is None or self.pump_efficiency is None:
                raise ValueError(
                    f"Pump '{self.pump_id}': hydraulic_head_efficiency requires both "
                    "total_dynamic_head_m and pump_efficiency."
                )
            head = _require_finite("total_dynamic_head_m", self.total_dynamic_head_m)
            eff = _require_finite("pump_efficiency", self.pump_efficiency)
            rho = _require_finite("water_density_kg_m3", self.water_density_kg_m3)
            g = _require_finite("gravity_m_s2", self.gravity_m_s2)
            if head <= 0.0:
                raise ValueError(f"total_dynamic_head_m must be > 0, got {head}.")
            if not (0.0 < eff <= 1.0):
                raise ValueError(f"pump_efficiency must lie in (0, 1], got {eff}.")
            if rho <= 0.0:
                raise ValueError(f"water_density_kg_m3 must be > 0, got {rho}.")
            if g <= 0.0:
                raise ValueError(f"gravity_m_s2 must be > 0, got {g}.")
        else:
            if self.rated_electrical_power_kw is None:
                raise ValueError(
                    f"Pump '{self.pump_id}': rated_electrical_power requires rated_electrical_power_kw."
                )
            if self.total_dynamic_head_m is not None or self.pump_efficiency is not None:
                raise ValueError(
                    f"Pump '{self.pump_id}': cannot specify total_dynamic_head_m or pump_efficiency "
                    "when power_method=rated_electrical_power (prevents double-applying efficiency)."
                )
            kw = _require_finite("rated_electrical_power_kw", self.rated_electrical_power_kw)
            if kw <= 0.0:
                raise ValueError(f"rated_electrical_power_kw must be > 0, got {kw}.")

    def hydraulic_power_kw(self) -> float | None:
        self.validate()
        if self.power_method != PowerMethod.HYDRAULIC:
            return None
        return compute_hydraulic_power_kw(
            flow_rate_lph=self.capacity_lph,
            total_dynamic_head_m=self.total_dynamic_head_m,  # type: ignore[arg-type]
            density_kg_m3=self.water_density_kg_m3,
            gravity_m_s2=self.gravity_m_s2,
        )

    def electrical_power_kw(self) -> float:
        self.validate()
        if self.power_method == PowerMethod.HYDRAULIC:
            p_hyd = self.hydraulic_power_kw()
            return p_hyd / self.pump_efficiency  # type: ignore[operator]
        return float(self.rated_electrical_power_kw)  # type: ignore[arg-type]

    def specific_energy_kwh_per_liter(self) -> float:
        return self.electrical_power_kw() / float(self.capacity_lph)


@dataclass(frozen=True)
class PumpScheduleConfig:
    """Configurable station-level pump scheduling, tariff, and emissions parameters."""

    pumps: tuple[PumpUnit, ...]
    time_windows: tuple[TimeWindow, ...]
    grid_co2_kg_per_kwh: float
    fixed_baseline_hours_per_day: float = 0.0
    max_total_station_hours_per_day: float | None = None
    target_reserve_buffer_ratio: float = 0.0

    def validate(self) -> None:
        if not self.pumps:
            raise ValueError("PumpScheduleConfig.pumps must contain at least one PumpUnit.")
        ids = set()
        for p in self.pumps:
            p.validate()
            if p.pump_id in ids:
                raise ValueError(f"Duplicate pump_id detected: '{p.pump_id}'.")
            ids.add(p.pump_id)

        if not self.time_windows:
            raise ValueError("PumpScheduleConfig.time_windows must contain at least one TimeWindow.")
        for w in self.time_windows:
            w.validate()
        ordered = sorted(self.time_windows, key=lambda w: (w.start_hour, w.end_hour))
        for prev, curr in zip(ordered, ordered[1:]):
            if curr.start_hour < prev.end_hour:
                raise ValueError(
                    f"Overlapping time windows: '{prev.name}' [{prev.start_hour},{prev.end_hour}) "
                    f"and '{curr.name}' [{curr.start_hour},{curr.end_hour})."
                )

        co2 = _require_finite("grid_co2_kg_per_kwh", self.grid_co2_kg_per_kwh)
        if co2 < 0.0:
            raise ValueError(f"grid_co2_kg_per_kwh must be >= 0, got {co2}.")
        fbh = _require_finite("fixed_baseline_hours_per_day", self.fixed_baseline_hours_per_day)
        if fbh < 0.0 or fbh > 24.0:
            raise ValueError(f"fixed_baseline_hours_per_day must satisfy 0 <= h <= 24, got {fbh}.")
        if self.max_total_station_hours_per_day is not None:
            msh = _require_finite(
                "max_total_station_hours_per_day", self.max_total_station_hours_per_day
            )
            if msh < 0.0:
                raise ValueError(f"max_total_station_hours_per_day must be >= 0, got {msh}.")
        buf = _require_finite("target_reserve_buffer_ratio", self.target_reserve_buffer_ratio)
        if buf < 0.0:
            raise ValueError(f"target_reserve_buffer_ratio must be >= 0, got {buf}.")

    def permitted_windows(self) -> tuple[TimeWindow, ...]:
        return tuple(w for w in self.time_windows if w.is_permitted)

    def total_permitted_window_hours(self) -> float:
        return sum(w.duration_hours for w in self.permitted_windows())

    def max_available_station_hours_per_day(self) -> float:
        perm_h = self.total_permitted_window_hours()
        per_pump_sum = sum(min(p.max_hours_per_day, perm_h) for p in self.pumps)
        if self.max_total_station_hours_per_day is None:
            return per_pump_sum
        return min(per_pump_sum, float(self.max_total_station_hours_per_day))


@dataclass(frozen=True)
class DispatchAllocation:
    """Single pump-window runtime allocation."""

    pump_id: str
    window_name: str
    runtime_hours: float
    pumped_liters: float
    energy_kwh: float
    tariff_inr_per_kwh: float
    electricity_cost_inr: float
    co2_kg: float


@dataclass(frozen=True)
class DailyPumpScheduleRecord:
    """Daily integrated pump schedule + Stage 2.5.1 water-balance outcome."""

    day_index: int
    date: str | None
    planning_demand_liters: float
    target_pump_liters: float
    pumped_liters: float
    runtime_hours: float
    energy_kwh: float
    electricity_cost_inr: float
    co2_kg: float
    capacity_limited: bool
    starting_storage_liters: float
    ending_storage_liters: float
    delivered_liters: float
    overflow_liters: float
    unmet_demand_liters: float
    available_reserve_liters: float
    below_reserve: bool
    allocations: tuple[DispatchAllocation, ...]


@dataclass(frozen=True)
class PumpScenarioSummary:
    """Aggregated operational, energy, cost, CO2, and feasibility metrics."""

    zone_id: str
    strategy: str
    data_mode: str
    mode_label: str
    is_theoretical_oracle: bool
    is_globally_optimal: bool
    power_methods_used: tuple[str, ...]
    simulation_days: int
    total_demand_liters: float
    total_pumped_liters: float
    total_delivered_liters: float
    total_runtime_hours: float
    max_available_station_hours: float
    pump_utilization_pct: float
    total_energy_kwh: float
    specific_energy_kwh_per_kl: float | None
    total_electricity_cost_inr: float
    total_co2_kg: float
    total_shortage_liters: float
    total_overflow_liters: float
    days_below_reserve: int
    days_with_shortage: int
    days_with_overflow: int
    capacity_limited_days: int
    avg_storage_liters: float
    min_storage_liters: float
    tank_utilization_pct: float
    demand_satisfaction_pct: float
    demand_satisfaction_display: str
    max_daily_mass_balance_error_liters: float
    cumulative_mass_balance_error_liters: float
    is_feasible: bool
    constraint_violations: tuple[str, ...]


@dataclass(frozen=True)
class PumpScheduleResult:
    """Full immutable output for a scheduled pump-tank simulation run."""

    tank_config: dict[str, Any]
    pump_config: dict[str, Any]
    summary: PumpScenarioSummary
    daily_records: tuple[DailyPumpScheduleRecord, ...]
    tank_result: TankSimulationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "tank_config": self.tank_config,
            "pump_config": self.pump_config,
            "summary": asdict(self.summary),
            "daily_records": [asdict(r) for r in self.daily_records],
        }


def _dispatch_for_target_volume(
    pump_cfg: PumpScheduleConfig,
    target_volume_liters: float,
) -> tuple[float, float, float, float, float, tuple[DispatchAllocation, ...]]:
    """Deterministic greedy cheapest-window, lowest-specific-energy-pump dispatch."""
    remaining_vol = max(0.0, float(target_volume_liters))
    if remaining_vol <= MASS_BALANCE_TOL:
        return 0.0, 0.0, 0.0, 0.0, 0.0, ()

    windows = sorted(
        pump_cfg.permitted_windows(),
        key=lambda w: (w.tariff_inr_per_kwh, w.start_hour, w.name),
    )
    pumps = sorted(
        pump_cfg.pumps,
        key=lambda p: (p.specific_energy_kwh_per_liter(), p.pump_id),
    )

    pump_rem_h = {p.pump_id: float(p.max_hours_per_day) for p in pumps}
    station_rem_h = (
        float(pump_cfg.max_total_station_hours_per_day)
        if pump_cfg.max_total_station_hours_per_day is not None
        else float("inf")
    )

    allocs: list[DispatchAllocation] = []
    tot_vol = tot_h = tot_kwh = tot_cost = tot_co2 = 0.0

    for w in windows:
        if remaining_vol <= MASS_BALANCE_TOL or station_rem_h <= HOUR_TOL:
            break
        for p in pumps:
            if remaining_vol <= MASS_BALANCE_TOL or station_rem_h <= HOUR_TOL:
                break
            max_h_here = min(w.duration_hours, pump_rem_h[p.pump_id], station_rem_h)
            if max_h_here <= HOUR_TOL:
                continue
            needed_h = remaining_vol / p.capacity_lph
            run_h = min(needed_h, max_h_here)
            if run_h <= HOUR_TOL:
                continue
            vol = run_h * p.capacity_lph
            kwh = run_h * p.electrical_power_kw()
            cost = kwh * w.tariff_inr_per_kwh
            co2 = kwh * pump_cfg.grid_co2_kg_per_kwh
            allocs.append(
                DispatchAllocation(
                    pump_id=p.pump_id,
                    window_name=w.name,
                    runtime_hours=run_h,
                    pumped_liters=vol,
                    energy_kwh=kwh,
                    tariff_inr_per_kwh=w.tariff_inr_per_kwh,
                    electricity_cost_inr=cost,
                    co2_kg=co2,
                )
            )
            remaining_vol = max(0.0, remaining_vol - vol)
            pump_rem_h[p.pump_id] -= run_h
            station_rem_h -= run_h
            tot_vol += vol
            tot_h += run_h
            tot_kwh += kwh
            tot_cost += cost
            tot_co2 += co2

    return tot_vol, tot_h, tot_kwh, tot_cost, tot_co2, tuple(allocs)


def _dispatch_fixed_baseline(
    pump_cfg: PumpScheduleConfig,
) -> tuple[float, float, float, float, float, tuple[DispatchAllocation, ...]]:
    """Fixed chronological baseline runtime (no demand adaptation, no tariff sorting)."""
    fixed_h = float(pump_cfg.fixed_baseline_hours_per_day)
    if fixed_h <= HOUR_TOL:
        return 0.0, 0.0, 0.0, 0.0, 0.0, ()

    windows = sorted(pump_cfg.permitted_windows(), key=lambda w: (w.start_hour, w.end_hour, w.name))
    pumps = sorted(pump_cfg.pumps, key=lambda p: p.pump_id)

    pump_rem_h = {p.pump_id: min(fixed_h, float(p.max_hours_per_day)) for p in pumps}
    station_rem_h = (
        float(pump_cfg.max_total_station_hours_per_day)
        if pump_cfg.max_total_station_hours_per_day is not None
        else float("inf")
    )

    allocs: list[DispatchAllocation] = []
    tot_vol = tot_h = tot_kwh = tot_cost = tot_co2 = 0.0

    for w in windows:
        if station_rem_h <= HOUR_TOL:
            break
        for p in pumps:
            if station_rem_h <= HOUR_TOL:
                break
            run_h = min(w.duration_hours, pump_rem_h[p.pump_id], station_rem_h)
            if run_h <= HOUR_TOL:
                continue
            vol = run_h * p.capacity_lph
            kwh = run_h * p.electrical_power_kw()
            cost = kwh * w.tariff_inr_per_kwh
            co2 = kwh * pump_cfg.grid_co2_kg_per_kwh
            allocs.append(
                DispatchAllocation(
                    pump_id=p.pump_id,
                    window_name=w.name,
                    runtime_hours=run_h,
                    pumped_liters=vol,
                    energy_kwh=kwh,
                    tariff_inr_per_kwh=w.tariff_inr_per_kwh,
                    electricity_cost_inr=cost,
                    co2_kg=co2,
                )
            )
            pump_rem_h[p.pump_id] -= run_h
            station_rem_h -= run_h
            tot_vol += vol
            tot_h += run_h
            tot_kwh += kwh
            tot_cost += cost
            tot_co2 += co2

    return tot_vol, tot_h, tot_kwh, tot_cost, tot_co2, tuple(allocs)


def _serialize_pump_config(pump_cfg: PumpScheduleConfig) -> dict[str, Any]:
    return {
        "pumps": [
            {
                **asdict(p),
                "power_method": p.power_method.value,
                "hydraulic_power_kw": p.hydraulic_power_kw(),
                "electrical_power_kw": p.electrical_power_kw(),
            }
            for p in pump_cfg.pumps
        ],
        "time_windows": [asdict(w) for w in pump_cfg.time_windows],
        "grid_co2_kg_per_kwh": pump_cfg.grid_co2_kg_per_kwh,
        "fixed_baseline_hours_per_day": pump_cfg.fixed_baseline_hours_per_day,
        "max_total_station_hours_per_day": pump_cfg.max_total_station_hours_per_day,
        "target_reserve_buffer_ratio": pump_cfg.target_reserve_buffer_ratio,
    }


def _relative_delta(new_val: float, base_val: float) -> dict[str, float | None]:
    diff = new_val - base_val
    pct = (diff / base_val * 100.0) if abs(base_val) > 1e-12 else None
    return {
        "absolute_delta": round(diff, 4),
        "percent_delta": round(pct, 4) if pct is not None else None,
    }


def schedule_pumps(
    tank_config: TankConfig,
    pump_config: PumpScheduleConfig,
    planning_demand: Sequence[float],
    strategy: ScheduleStrategy,
    data_mode: SimulationMode,
    dates: Sequence[str] | None = None,
) -> PumpScheduleResult:
    """Run deterministic pump scheduling integrated directly with Stage 2.5.1 water balance.

    Zero leakage guarantee:
        Only ``planning_demand`` and the current tank storage state are ever read
        when computing daily pump dispatches. Future actual demand is never passed
        into this function during operational scheduling.
    """
    if not isinstance(strategy, ScheduleStrategy):
        raise ValueError(f"strategy must be ScheduleStrategy, got {strategy!r}.")
    if not isinstance(data_mode, SimulationMode):
        raise ValueError(f"data_mode must be SimulationMode, got {data_mode!r}.")

    tank_config.validate()
    pump_config.validate()

    n_days = tank_config.simulation_days
    if len(planning_demand) != n_days:
        raise ValueError(
            f"planning_demand length ({len(planning_demand)}) must equal simulation_days ({n_days})."
        )
    if dates is not None and len(dates) != n_days:
        raise ValueError(f"dates length ({len(dates)}) must equal simulation_days ({n_days}).")

    dem_series = tuple(float(d) for d in planning_demand)
    for idx, d in enumerate(dem_series):
        if not math.isfinite(d) or d < 0.0:
            raise ValueError(f"planning_demand[{idx}] must be finite and >= 0, got {d!r}.")

    cap = float(tank_config.tank_capacity_liters)
    min_res = float(tank_config.min_reserve_liters)
    storage = float(tank_config.initial_storage_liters)

    scheduled_inflows: list[float] = []
    day_dispatch_meta: list[tuple[float, float, float, float, float, float, bool, tuple[DispatchAllocation, ...]]] = []

    for i in range(n_days):
        d_t = dem_series[i]
        if strategy == ScheduleStrategy.FIXED_BASELINE:
            pumped, run_h, kwh, cost, co2, allocs = _dispatch_fixed_baseline(pump_config)
            target_vol = pumped
            cap_limited = False
        else:
            # Target ending storage respects min reserve + optional planning buffer, capped at capacity
            target_end = min(cap, min_res + pump_config.target_reserve_buffer_ratio * d_t)
            target_vol = max(0.0, d_t + target_end - storage)
            # Overflow-avoidance ceiling (matches Stage 2.5.1 inflow-before-demand order)
            max_no_overflow = max(0.0, cap + d_t - storage)
            target_vol = min(target_vol, max_no_overflow)
            pumped, run_h, kwh, cost, co2, allocs = _dispatch_for_target_volume(
                pump_config, target_vol
            )
            cap_limited = pumped + MASS_BALANCE_TOL < target_vol

        # Advance state via Stage 2.5.1 single-day public interface (zero duplicated balance math)
        step_res = simulate_tank_balance(
            TankConfig(
                tank_capacity_liters=cap,
                initial_storage_liters=storage,
                min_reserve_liters=min_res,
                daily_inflow_liters=pumped,
                demand_source=tank_config.demand_source,
                simulation_days=1,
                enforce_reserve_floor=tank_config.enforce_reserve_floor,
                zone_id=tank_config.zone_id,
            ),
            demand=(d_t,),
            mode=data_mode,
        )
        storage = step_res.daily_records[0].ending_storage_liters
        scheduled_inflows.append(pumped)
        day_dispatch_meta.append((target_vol, pumped, run_h, kwh, cost, co2, cap_limited, allocs))

    # Full-horizon Stage 2.5.1 conservation & analytics verification call
    full_tank_res = simulate_tank_balance(
        TankConfig(
            tank_capacity_liters=cap,
            initial_storage_liters=tank_config.initial_storage_liters,
            min_reserve_liters=min_res,
            daily_inflow_liters=tuple(scheduled_inflows),
            demand_source=tank_config.demand_source,
            simulation_days=n_days,
            enforce_reserve_floor=tank_config.enforce_reserve_floor,
            zone_id=tank_config.zone_id,
        ),
        demand=dem_series,
        mode=data_mode,
        dates=dates,
    )

    daily_records: list[DailyPumpScheduleRecord] = []
    tot_pumped = tot_h = tot_kwh = tot_cost = tot_co2 = 0.0
    cap_limited_days = 0
    for i, tr in enumerate(full_tank_res.daily_records):
        t_vol, pumped, run_h, kwh, cost, co2, cap_lim, allocs = day_dispatch_meta[i]
        tot_pumped += pumped
        tot_h += run_h
        tot_kwh += kwh
        tot_cost += cost
        tot_co2 += co2
        if cap_lim:
            cap_limited_days += 1
        daily_records.append(
            DailyPumpScheduleRecord(
                day_index=i,
                date=tr.date,
                planning_demand_liters=tr.demand_liters,
                target_pump_liters=t_vol,
                pumped_liters=pumped,
                runtime_hours=run_h,
                energy_kwh=kwh,
                electricity_cost_inr=cost,
                co2_kg=co2,
                capacity_limited=cap_lim,
                starting_storage_liters=tr.starting_storage_liters,
                ending_storage_liters=tr.ending_storage_liters,
                delivered_liters=tr.delivered_liters,
                overflow_liters=tr.overflow_liters,
                unmet_demand_liters=tr.unmet_demand_liters,
                available_reserve_liters=tr.available_reserve_liters,
                below_reserve=tr.below_reserve,
                allocations=allocs,
            )
        )

    ts = full_tank_res.summary
    max_avail_station_h = pump_config.max_available_station_hours_per_day() * n_days
    util_pct = (tot_h / max_avail_station_h * 100.0) if max_avail_station_h > 0.0 else 0.0
    spec_kwh_kl = (tot_kwh / (tot_pumped / LITERS_PER_M3)) if tot_pumped > MASS_BALANCE_TOL else None

    violations: list[str] = []
    if cap_limited_days > 0:
        violations.append(f"insufficient_pump_capacity_days={cap_limited_days}")
    if ts.total_shortage_liters > MASS_BALANCE_TOL:
        violations.append(
            f"unmet_demand_shortage={ts.total_shortage_liters:.2f}L across {ts.days_with_shortage}d"
        )
    if ts.days_below_reserve > 0:
        violations.append(f"days_below_reserve={ts.days_below_reserve}")
    is_feasible = not violations

    sat_pct_full = (
        (ts.total_delivered_liters / ts.total_demand_liters * 100.0)
        if ts.total_demand_liters > 0.0
        else 100.0
    )
    mode_tag = (
        "ORACLE_BENCHMARK_ONLY — Uses actual future demand; non-operational theoretical reference"
        if data_mode == SimulationMode.ORACLE_ACTUAL
        else f"{strategy.value} on {data_mode.value} demand (heuristic, not claimed globally optimal)"
    )

    summary = PumpScenarioSummary(
        zone_id=tank_config.zone_id,
        strategy=strategy.value,
        data_mode=data_mode.value,
        mode_label=mode_tag,
        is_theoretical_oracle=(data_mode == SimulationMode.ORACLE_ACTUAL),
        is_globally_optimal=False,
        power_methods_used=tuple(sorted({p.power_method.value for p in pump_config.pumps})),
        simulation_days=n_days,
        total_demand_liters=ts.total_demand_liters,
        total_pumped_liters=round(tot_pumped, 4),
        total_delivered_liters=ts.total_delivered_liters,
        total_runtime_hours=round(tot_h, 4),
        max_available_station_hours=round(max_avail_station_h, 4),
        pump_utilization_pct=round(util_pct, 4),
        total_energy_kwh=round(tot_kwh, 4),
        specific_energy_kwh_per_kl=round(spec_kwh_kl, 4) if spec_kwh_kl is not None else None,
        total_electricity_cost_inr=round(tot_cost, 4),
        total_co2_kg=round(tot_co2, 4),
        total_shortage_liters=ts.total_shortage_liters,
        total_overflow_liters=ts.total_overflow_liters,
        days_below_reserve=ts.days_below_reserve,
        days_with_shortage=ts.days_with_shortage,
        days_with_overflow=ts.days_with_overflow,
        capacity_limited_days=cap_limited_days,
        avg_storage_liters=ts.avg_storage_liters,
        min_storage_liters=ts.min_storage_liters,
        tank_utilization_pct=ts.tank_utilization_pct,
        demand_satisfaction_pct=sat_pct_full,
        demand_satisfaction_display=format_demand_satisfaction(
            sat_pct_full, ts.total_shortage_liters
        ),
        max_daily_mass_balance_error_liters=ts.max_daily_mass_balance_error_liters,
        cumulative_mass_balance_error_liters=ts.cumulative_mass_balance_error_liters,
        is_feasible=is_feasible,
        constraint_violations=tuple(violations),
    )

    return PumpScheduleResult(
        tank_config=full_tank_res.config,
        pump_config=_serialize_pump_config(pump_config),
        summary=summary,
        daily_records=tuple(daily_records),
        tank_result=full_tank_res,
    )


def replay_schedule_on_actual_demand(
    schedule_result: PumpScheduleResult,
    tank_capacity_liters: float,
    initial_storage_liters: float,
    min_reserve_liters: float,
    actual_demand: Sequence[float],
    enforce_reserve_floor: bool = False,
    dates: Sequence[str] | None = None,
    demand_source: str = "post_hoc_realized_actual_demand",
) -> dict[str, Any]:
    """Replay a fixed, previously generated schedule's inflows against actual demand.

    Strict separation guarantee:
        - Does NOT mutate ``schedule_result``.
        - Does NOT reschedule or alter pumped inflows, runtime, energy, cost, or CO2.
        - Energy, electricity cost, and CO2 remain strictly those of the original
          forecast-basis schedule; realized shortages, overflow, and reserve breaches
          result from evaluating those fixed inflows against ``actual_demand``.
    """
    n_days = schedule_result.summary.simulation_days
    if len(actual_demand) != n_days:
        raise ValueError(
            f"actual_demand length ({len(actual_demand)}) must equal schedule simulation_days ({n_days})."
        )
    actual_tuple = tuple(float(d) for d in actual_demand)
    for idx, d in enumerate(actual_tuple):
        if not math.isfinite(d) or d < 0.0:
            raise ValueError(f"actual_demand[{idx}] must be finite and >= 0, got {d!r}.")

    fixed_inflows = tuple(r.pumped_liters for r in schedule_result.daily_records)
    replay_res = simulate_tank_balance(
        TankConfig(
            tank_capacity_liters=tank_capacity_liters,
            initial_storage_liters=initial_storage_liters,
            min_reserve_liters=min_reserve_liters,
            daily_inflow_liters=fixed_inflows,
            demand_source=demand_source,
            simulation_days=n_days,
            enforce_reserve_floor=enforce_reserve_floor,
            zone_id=schedule_result.summary.zone_id,
        ),
        demand=actual_tuple,
        mode=SimulationMode.ORACLE_ACTUAL,
        dates=dates,
    )

    rs = replay_res.summary
    orig = schedule_result.summary
    sat_pct_full = (
        (rs.total_delivered_liters / rs.total_demand_liters * 100.0)
        if rs.total_demand_liters > 0.0
        else 100.0
    )

    violations: list[str] = []
    if orig.capacity_limited_days > 0:
        violations.append(f"original_schedule_capacity_limited_days={orig.capacity_limited_days}")
    if rs.total_shortage_liters > MASS_BALANCE_TOL:
        violations.append(
            f"realized_unmet_demand={rs.total_shortage_liters:.2f}L across {rs.days_with_shortage}d"
        )
    if rs.days_below_reserve > 0:
        violations.append(f"realized_days_below_reserve={rs.days_below_reserve}")

    return {
        "zone_id": orig.zone_id,
        "original_strategy": orig.strategy,
        "original_data_mode": orig.data_mode,
        "evaluation_type": "POST_HOC_REALIZED_DEMAND_REPLAY",
        "metrics_attribution": (
            "Energy, cost, CO2, runtime, and pumped volume belong to the ORIGINAL forecast-basis "
            "schedule; realized delivered water, unmet demand, overflow, and reserve breaches come "
            "from replaying those fixed inflows against actual demand."
        ),
        "n_days": n_days,
        "total_actual_demand_liters": rs.total_demand_liters,
        "scheduled_pumped_liters": orig.total_pumped_liters,
        "total_delivered_liters": rs.total_delivered_liters,
        "realized_shortage_liters": rs.total_shortage_liters,
        "realized_days_with_shortage": rs.days_with_shortage,
        "realized_overflow_liters": rs.total_overflow_liters,
        "realized_days_with_overflow": rs.days_with_overflow,
        "realized_days_below_reserve": rs.days_below_reserve,
        "realized_avg_storage_liters": rs.avg_storage_liters,
        "realized_min_storage_liters": rs.min_storage_liters,
        "realized_demand_satisfaction_pct": sat_pct_full,
        "realized_demand_satisfaction_display": format_demand_satisfaction(
            sat_pct_full, rs.total_shortage_liters
        ),
        "schedule_runtime_hours": orig.total_runtime_hours,
        "schedule_energy_kwh": orig.total_energy_kwh,
        "schedule_electricity_cost_inr": orig.total_electricity_cost_inr,
        "schedule_co2_kg": orig.total_co2_kg,
        "max_daily_mass_balance_error_liters": rs.max_daily_mass_balance_error_liters,
        "cumulative_mass_balance_error_liters": rs.cumulative_mass_balance_error_liters,
        "is_feasible_realized": not violations,
        "constraint_violations_realized": tuple(violations),
    }


def compare_zone_pump_schedules(
    zone_id: str,
    tank_capacity_liters: float,
    initial_storage_liters: float,
    min_reserve_liters: float,
    pump_config: PumpScheduleConfig,
    dataset_name: str = "synthetic_2y_5zones",
    forecast_model_name: str = "ridge_linear_stdlib",
    horizon_days: int = 1,
    enforce_reserve_floor: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Read-only comparison: forecast-basis planning + paired post-hoc actual-demand replay."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.full_date, f.predicted_liters, f.actual_liters
            FROM fact_forecast f
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE f.dataset_name = ?
              AND f.zone_id = ?
              AND f.model_name = ?
              AND f.horizon_days = ?
            ORDER BY d.full_date ASC
            """,
            (dataset_name, zone_id, forecast_model_name, horizon_days),
        ).fetchall()

    if not rows:
        raise ValueError(
            f"No forecast rows found for dataset={dataset_name}, zone={zone_id}, "
            f"model={forecast_model_name}, horizon={horizon_days}."
        )

    dates = [r[0] for r in rows]
    forecasts = [float(r[1]) for r in rows]
    actuals = [float(r[2]) for r in rows]
    n_days = len(rows)

    base_tank_kw = dict(
        tank_capacity_liters=tank_capacity_liters,
        initial_storage_liters=initial_storage_liters,
        min_reserve_liters=min_reserve_liters,
        daily_inflow_liters=0.0,
        simulation_days=n_days,
        enforce_reserve_floor=enforce_reserve_floor,
        zone_id=zone_id,
    )

    # Section 1: Both operational schedules generated strictly from forecast demand
    baseline = schedule_pumps(
        TankConfig(**base_tank_kw, demand_source=f"{dataset_name}:{forecast_model_name}:h{horizon_days}_predicted"),
        pump_config,
        planning_demand=forecasts,
        strategy=ScheduleStrategy.FIXED_BASELINE,
        data_mode=SimulationMode.FORECAST_DRIVEN,
        dates=dates,
    )
    responsive = schedule_pumps(
        TankConfig(**base_tank_kw, demand_source=f"{dataset_name}:{forecast_model_name}:h{horizon_days}_predicted"),
        pump_config,
        planning_demand=forecasts,
        strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
        data_mode=SimulationMode.FORECAST_DRIVEN,
        dates=dates,
    )
    # Separately labelled non-operational theoretical oracle benchmark
    oracle = schedule_pumps(
        TankConfig(**base_tank_kw, demand_source=f"{dataset_name}:actual_future_demand_oracle_benchmark"),
        pump_config,
        planning_demand=actuals,
        strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
        data_mode=SimulationMode.ORACLE_ACTUAL,
        dates=dates,
    )

    # Section 2: Paired post-hoc replay of BOTH forecast-generated schedules against actuals
    baseline_replay = replay_schedule_on_actual_demand(
        baseline,
        tank_capacity_liters=tank_capacity_liters,
        initial_storage_liters=initial_storage_liters,
        min_reserve_liters=min_reserve_liters,
        actual_demand=actuals,
        enforce_reserve_floor=enforce_reserve_floor,
        dates=dates,
        demand_source=f"{dataset_name}:post_hoc_realized_actual_evaluation",
    )
    responsive_replay = replay_schedule_on_actual_demand(
        responsive,
        tank_capacity_liters=tank_capacity_liters,
        initial_storage_liters=initial_storage_liters,
        min_reserve_liters=min_reserve_liters,
        actual_demand=actuals,
        enforce_reserve_floor=enforce_reserve_floor,
        dates=dates,
        demand_source=f"{dataset_name}:post_hoc_realized_actual_evaluation",
    )

    bs = baseline.summary
    rs = responsive.summary
    ors = oracle.summary

    return {
        "zone_id": zone_id,
        "date_range": [dates[0], dates[-1]],
        "n_days": n_days,
        "scenarios": {
            "fixed_baseline_on_forecast": asdict(bs),
            "demand_responsive_on_forecast": asdict(rs),
            "oracle_benchmark_on_actuals": asdict(ors),
        },
        "responsive_vs_baseline": {
            "pumped_liters": _relative_delta(rs.total_pumped_liters, bs.total_pumped_liters),
            "energy_kwh": _relative_delta(rs.total_energy_kwh, bs.total_energy_kwh),
            "electricity_cost_inr": _relative_delta(
                rs.total_electricity_cost_inr, bs.total_electricity_cost_inr
            ),
            "co2_kg": _relative_delta(rs.total_co2_kg, bs.total_co2_kg),
            "overflow_liters": _relative_delta(rs.total_overflow_liters, bs.total_overflow_liters),
            "shortage_liters": _relative_delta(rs.total_shortage_liters, bs.total_shortage_liters),
        },
        "post_hoc_realized_demand_comparison": {
            "evaluation_note": (
                "Paired diagnostic replay ONLY — neither schedule saw future actual demand when "
                "generated. Energy, cost, and CO2 remain attributed to the original forecast-basis "
                "schedule; shortages, overflow, and reserve breaches reflect realized performance."
            ),
            "fixed_baseline_replay": baseline_replay,
            "demand_responsive_replay": responsive_replay,
            "responsive_vs_baseline_realized": {
                "delivered_liters": _relative_delta(
                    responsive_replay["total_delivered_liters"],
                    baseline_replay["total_delivered_liters"],
                ),
                "shortage_liters": _relative_delta(
                    responsive_replay["realized_shortage_liters"],
                    baseline_replay["realized_shortage_liters"],
                ),
                "overflow_liters": _relative_delta(
                    responsive_replay["realized_overflow_liters"],
                    baseline_replay["realized_overflow_liters"],
                ),
                "days_below_reserve_delta": (
                    responsive_replay["realized_days_below_reserve"]
                    - baseline_replay["realized_days_below_reserve"]
                ),
                "schedule_energy_kwh": _relative_delta(
                    responsive_replay["schedule_energy_kwh"],
                    baseline_replay["schedule_energy_kwh"],
                ),
                "schedule_electricity_cost_inr": _relative_delta(
                    responsive_replay["schedule_electricity_cost_inr"],
                    baseline_replay["schedule_electricity_cost_inr"],
                ),
                "schedule_co2_kg": _relative_delta(
                    responsive_replay["schedule_co2_kg"],
                    baseline_replay["schedule_co2_kg"],
                ),
            },
        },
        "pump_config": _serialize_pump_config(pump_config),
        "tank_assumptions": {
            "tank_capacity_liters": tank_capacity_liters,
            "initial_storage_liters": initial_storage_liters,
            "min_reserve_liters": min_reserve_liters,
            "enforce_reserve_floor": enforce_reserve_floor,
        },
    }


def export_stage_252_report(output_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Generate structured per-zone and portfolio JSON report (forecast-basis + paired replay)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tou_windows = make_default_tou_windows(
        off_peak_tariff_inr_per_kwh=DEFAULT_OPERATIONS["off_peak_tariff_inr_per_kwh"],
        peak_tariff_inr_per_kwh=DEFAULT_OPERATIONS["peak_tariff_inr_per_kwh"],
    )

    zones_out: dict[str, Any] = {}
    portfolio_totals: dict[str, dict[str, float]] = {
        "fixed_baseline_on_forecast": {"pumped": 0.0, "runtime": 0.0, "energy": 0.0, "cost": 0.0, "co2": 0.0, "shortage": 0.0, "overflow": 0.0},
        "demand_responsive_on_forecast": {"pumped": 0.0, "runtime": 0.0, "energy": 0.0, "cost": 0.0, "co2": 0.0, "shortage": 0.0, "overflow": 0.0},
        "oracle_benchmark_on_actuals": {"pumped": 0.0, "runtime": 0.0, "energy": 0.0, "cost": 0.0, "co2": 0.0, "shortage": 0.0, "overflow": 0.0},
    }
    post_hoc_totals: dict[str, dict[str, float]] = {
        "fixed_baseline_replay": {
            "actual_demand": 0.0,
            "scheduled_pumped": 0.0,
            "delivered": 0.0,
            "realized_shortage": 0.0,
            "realized_overflow": 0.0,
            "realized_days_below_reserve_sum": 0.0,
            "schedule_runtime": 0.0,
            "schedule_energy": 0.0,
            "schedule_cost": 0.0,
            "schedule_co2": 0.0,
        },
        "demand_responsive_replay": {
            "actual_demand": 0.0,
            "scheduled_pumped": 0.0,
            "delivered": 0.0,
            "realized_shortage": 0.0,
            "realized_overflow": 0.0,
            "realized_days_below_reserve_sum": 0.0,
            "schedule_runtime": 0.0,
            "schedule_energy": 0.0,
            "schedule_cost": 0.0,
            "schedule_co2": 0.0,
        },
    }

    for z in DEFAULT_ZONES:
        pump_cfg = PumpScheduleConfig(
            pumps=(
                PumpUnit(
                    pump_id=f"{z.zone_id}_P1",
                    capacity_lph=z.pump_rate_lph,
                    max_hours_per_day=12.0,
                    power_method=PowerMethod.RATED_ELECTRICAL,
                    rated_electrical_power_kw=z.pump_power_kw,
                ),
            ),
            time_windows=tou_windows,
            grid_co2_kg_per_kwh=DEFAULT_OPERATIONS["grid_co2_kg_per_kwh"],
            fixed_baseline_hours_per_day=z.fixed_hours_per_day,
            target_reserve_buffer_ratio=DEFAULT_OPERATIONS["safety_buffer_ratio"],
        )
        z_rep = compare_zone_pump_schedules(
            zone_id=z.zone_id,
            tank_capacity_liters=z.tank_capacity_liters,
            initial_storage_liters=round(z.tank_capacity_liters * 0.50, 2),
            min_reserve_liters=round(z.tank_capacity_liters * DEFAULT_OPERATIONS["min_tank_reserve_ratio"], 2),
            pump_config=pump_cfg,
            enforce_reserve_floor=False,
        )
        zones_out[z.zone_id] = z_rep
        for key in portfolio_totals:
            s = z_rep["scenarios"][key]
            portfolio_totals[key]["pumped"] += s["total_pumped_liters"]
            portfolio_totals[key]["runtime"] += s["total_runtime_hours"]
            portfolio_totals[key]["energy"] += s["total_energy_kwh"]
            portfolio_totals[key]["cost"] += s["total_electricity_cost_inr"]
            portfolio_totals[key]["co2"] += s["total_co2_kg"]
            portfolio_totals[key]["shortage"] += s["total_shortage_liters"]
            portfolio_totals[key]["overflow"] += s["total_overflow_liters"]
        for rkey in post_hoc_totals:
            rs = z_rep["post_hoc_realized_demand_comparison"][rkey]
            post_hoc_totals[rkey]["actual_demand"] += rs["total_actual_demand_liters"]
            post_hoc_totals[rkey]["scheduled_pumped"] += rs["scheduled_pumped_liters"]
            post_hoc_totals[rkey]["delivered"] += rs["total_delivered_liters"]
            post_hoc_totals[rkey]["realized_shortage"] += rs["realized_shortage_liters"]
            post_hoc_totals[rkey]["realized_overflow"] += rs["realized_overflow_liters"]
            post_hoc_totals[rkey]["realized_days_below_reserve_sum"] += rs["realized_days_below_reserve"]
            post_hoc_totals[rkey]["schedule_runtime"] += rs["schedule_runtime_hours"]
            post_hoc_totals[rkey]["schedule_energy"] += rs["schedule_energy_kwh"]
            post_hoc_totals[rkey]["schedule_cost"] += rs["schedule_electricity_cost_inr"]
            post_hoc_totals[rkey]["schedule_co2"] += rs["schedule_co2_kg"]

    pb = portfolio_totals["fixed_baseline_on_forecast"]
    pr = portfolio_totals["demand_responsive_on_forecast"]
    phb = post_hoc_totals["fixed_baseline_replay"]
    phr = post_hoc_totals["demand_responsive_replay"]

    portfolio_post_hoc_formatted: dict[str, Any] = {}
    for rkey, tot in post_hoc_totals.items():
        sat_pct = (
            (tot["delivered"] / tot["actual_demand"] * 100.0)
            if tot["actual_demand"] > 0.0
            else 100.0
        )
        portfolio_post_hoc_formatted[rkey] = {
            **{mk: round(mv, 4) for mk, mv in tot.items()},
            "demand_satisfaction_pct": sat_pct,
            "demand_satisfaction_display": format_demand_satisfaction(
                sat_pct, tot["realized_shortage"]
            ),
        }

    payload = {
        "stage": "2.5.2 — Pump Scheduling, Energy, Cost and CO2 Analytics",
        "disclaimer": (
            "SYNTHETIC DATA & ILLUSTRATIVE ASSUMPTIONS — Pump ratings, tank capacities, tariffs, "
            "and emissions factors are assumed configuration values from configs/default_config.yaml, "
            "NOT verified campus infrastructure measurements or guaranteed savings."
        ),
        "reliability_tradeoff_note": (
            "Forecast-basis zero shortage does NOT establish actual operational reliability, and "
            "the energy reduction versus the oversized fixed baseline is NOT an unconditional "
            "operational saving. In the paired post-hoc realized-demand replay, the fixed baseline "
            "buffers forecast error via higher pumping (with large overflow), whereas the leaner "
            "demand-responsive heuristic with a 10% point-forecast buffer incurs realized shortages "
            "and frequent reserve breaches."
        ),
        "power_calculation_note": (
            "Portfolio report uses PowerMethod.RATED_ELECTRICAL directly from default_config.yaml "
            "(pump_power_kw); efficiency is NOT applied a second time. PowerMethod.HYDRAULIC "
            "(rho * g * Q * H / 1000 / efficiency) is implemented and unit-tested separately."
        ),
        "optimality_note": (
            "demand_responsive_heuristic is a deterministic greedy heuristic (lowest tariff window "
            "and lowest specific-energy pump first), NOT a globally optimal LP/MILP solution."
        ),
        "assumptions": {
            "off_peak_tariff_inr_per_kwh": DEFAULT_OPERATIONS["off_peak_tariff_inr_per_kwh"],
            "peak_tariff_inr_per_kwh": DEFAULT_OPERATIONS["peak_tariff_inr_per_kwh"],
            "grid_co2_kg_per_kwh": DEFAULT_OPERATIONS["grid_co2_kg_per_kwh"],
            "safety_buffer_ratio": DEFAULT_OPERATIONS["safety_buffer_ratio"],
            "min_tank_reserve_ratio": DEFAULT_OPERATIONS["min_tank_reserve_ratio"],
            "initial_storage_ratio": 0.50,
            "max_hours_per_pump_per_day": 12.0,
        },
        "portfolio_totals": {
            k: {mk: round(mv, 4) for mk, mv in v.items()} for k, v in portfolio_totals.items()
        },
        "portfolio_responsive_vs_baseline": {
            "pumped_liters": _relative_delta(pr["pumped"], pb["pumped"]),
            "energy_kwh": _relative_delta(pr["energy"], pb["energy"]),
            "electricity_cost_inr": _relative_delta(pr["cost"], pb["cost"]),
            "co2_kg": _relative_delta(pr["co2"], pb["co2"]),
            "overflow_liters": _relative_delta(pr["overflow"], pb["overflow"]),
            "shortage_liters": _relative_delta(pr["shortage"], pb["shortage"]),
        },
        "portfolio_post_hoc_realized_totals": portfolio_post_hoc_formatted,
        "portfolio_post_hoc_responsive_vs_baseline": {
            "delivered_liters": _relative_delta(phr["delivered"], phb["delivered"]),
            "realized_shortage_liters": _relative_delta(
                phr["realized_shortage"], phb["realized_shortage"]
            ),
            "realized_overflow_liters": _relative_delta(
                phr["realized_overflow"], phb["realized_overflow"]
            ),
            "realized_days_below_reserve_sum_delta": int(
                round(phr["realized_days_below_reserve_sum"] - phb["realized_days_below_reserve_sum"])
            ),
            "schedule_energy_kwh": _relative_delta(phr["schedule_energy"], phb["schedule_energy"]),
            "schedule_electricity_cost_inr": _relative_delta(
                phr["schedule_cost"], phb["schedule_cost"]
            ),
            "schedule_co2_kg": _relative_delta(phr["schedule_co2"], phb["schedule_co2"]),
        },
        "zones": zones_out,
    }

    (output_dir / "pump_scheduling_stage_252.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    rep = export_stage_252_report()
    print("=== SECTION 1: FORECAST-BASIS SCHEDULE COMPARISON (110d TEST, RATED ELECTRICAL POWER) ===")
    print("Zone | Strategy   | Pumped (L)   | Hours | Energy (kWh) | Cost (INR) | CO2 (kg) | Over (L)  | Short (L) | Feasible")
    for zid, z in rep["zones"].items():
        for short_k, k in (
            ("baseline", "fixed_baseline_on_forecast"),
            ("responsive", "demand_responsive_on_forecast"),
            ("oracle*", "oracle_benchmark_on_actuals"),
        ):
            s = z["scenarios"][k]
            print(
                f"{zid:4s} | {short_k:10s} | {s['total_pumped_liters']:12,.0f} | "
                f"{s['total_runtime_hours']:5.1f} | {s['total_energy_kwh']:12,.2f} | "
                f"{s['total_electricity_cost_inr']:10,.2f} | {s['total_co2_kg']:8,.2f} | "
                f"{s['total_overflow_liters']:9,.0f} | {s['total_shortage_liters']:9,.0f} | {s['is_feasible']}"
            )
    print("\n=== SECTION 2: PAIRED POST-HOC REALIZED-DEMAND COMPARISON (FIXED INFLOWS VS ACTUALS) ===")
    print("Zone | Replay     | Actual (L)   | Deliv (L)    | Short (L) | Over (L)  | BelowRes | Sched kWh  | Sat")
    for zid, z in rep["zones"].items():
        ph = z["post_hoc_realized_demand_comparison"]
        for short_k, k in (("baseline", "fixed_baseline_replay"), ("responsive", "demand_responsive_replay")):
            r = ph[k]
            print(
                f"{zid:4s} | {short_k:10s} | {r['total_actual_demand_liters']:12,.0f} | "
                f"{r['total_delivered_liters']:12,.0f} | {r['realized_shortage_liters']:9,.1f} | "
                f"{r['realized_overflow_liters']:9,.1f} | {r['realized_days_below_reserve']:8d} | "
                f"{r['schedule_energy_kwh']:10,.2f} | {r['realized_demand_satisfaction_display']}"
            )
    print("\nPORTFOLIO POST-HOC REALIZED TOTALS:")
    for k, v in rep["portfolio_post_hoc_realized_totals"].items():
        print(f"  {k}: {v}")
