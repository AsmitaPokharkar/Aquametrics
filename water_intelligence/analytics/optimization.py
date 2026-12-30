"""Modular daily tank capacity and water-balance simulation engine (Stage 2.5.1).

Scope:
- Pure Python standard-library implementation (no third-party dependencies).
- Simulates single-tank daily mass balance across configurable parameters and
  three strictly separated simulation modes:
    1. ``fixed_demand``    — Constant/fixed planning demand scenario.
    2. ``forecast_driven`` — Uses forecasted demand values (operational planning).
    3. ``oracle_actual``   — Uses actual future demand strictly as a theoretical
                             benchmark (NOT deployable in real-time operations).
- Does NOT implement pump scheduling, energy, cost, or CO2 optimization
  (deferred to Stage 2.5.2).

Daily Water Balance Equation (non-negative flow magnitudes, liters):
    Ending Storage = Starting Storage + Inflow - Demand - Overflow + Unmet Demand

Equivalently, defining Delivered = Demand - Unmet Demand (with 0 <= Delivered <= Demand):
    Ending Storage = Starting Storage + Inflow - Delivered - Overflow

Note on sign convention:
    Both ``overflow_liters`` and ``unmet_demand_liters`` are stored as
    non-negative magnitudes (>= 0). Therefore ``unmet_demand_liters`` enters the
    mass-balance equation with a **+** sign (water not withdrawn because supply
    was exhausted), ensuring exact conservation of mass and preventing negative
    storage or silently discarded shortages.

Physical Storage Bounds:
    0 <= Starting Storage <= Tank Capacity
    0 <= Ending Storage   <= Tank Capacity
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

from water_intelligence.config import DEFAULT_DB_PATH, PROCESSED_DIR

MASS_BALANCE_TOL = 1e-6


class SimulationMode(str, Enum):
    """Supported tank water-balance simulation modes."""

    FIXED_DEMAND = "fixed_demand"
    FORECAST_DRIVEN = "forecast_driven"
    ORACLE_ACTUAL = "oracle_actual"


MODE_LABELS: dict[SimulationMode, str] = {
    SimulationMode.FIXED_DEMAND: "FIXED_DEMAND — Fixed planning demand scenario",
    SimulationMode.FORECAST_DRIVEN: (
        "FORECAST_DRIVEN — Uses predicted demand only; does not observe future actual demand"
    ),
    SimulationMode.ORACLE_ACTUAL: (
        "ORACLE_BENCHMARK_ONLY — Theoretical benchmark using actual future demand; "
        "not deployable in real-time operations"
    ),
}


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


@dataclass(frozen=True)
class TankConfig:
    """Configurable physical and scenario parameters for a single storage tank.

    All volume parameters are in liters (L). No campus-specific infrastructure
    values are hardcoded inside the simulation engine.
    """

    tank_capacity_liters: float
    initial_storage_liters: float
    min_reserve_liters: float
    daily_inflow_liters: float | tuple[float, ...]
    demand_source: str
    simulation_days: int
    enforce_reserve_floor: bool = False
    zone_id: str = "UNSPECIFIED"

    def validate(self) -> None:
        """Validate all tank parameters and physical bounds; raise ValueError if invalid."""
        cap = _require_finite("tank_capacity_liters", self.tank_capacity_liters)
        init = _require_finite("initial_storage_liters", self.initial_storage_liters)
        res = _require_finite("min_reserve_liters", self.min_reserve_liters)

        if cap <= 0.0:
            raise ValueError(f"tank_capacity_liters must be > 0, got {cap}.")
        if init < 0.0 or init > cap:
            raise ValueError(
                f"initial_storage_liters must satisfy 0 <= initial <= capacity ({cap}), got {init}."
            )
        if res < 0.0 or res > cap:
            raise ValueError(
                f"min_reserve_liters must satisfy 0 <= reserve <= capacity ({cap}), got {res}."
            )
        if isinstance(self.simulation_days, bool) or not isinstance(self.simulation_days, int):
            raise ValueError(f"simulation_days must be an integer, got {self.simulation_days!r}.")
        if self.simulation_days < 1:
            raise ValueError(f"simulation_days must be >= 1, got {self.simulation_days}.")
        if not isinstance(self.demand_source, str) or not self.demand_source.strip():
            raise ValueError("demand_source must be a non-empty descriptive string.")

        if isinstance(self.daily_inflow_liters, (int, float)) and not isinstance(
            self.daily_inflow_liters, bool
        ):
            inflow = _require_finite("daily_inflow_liters", self.daily_inflow_liters)
            if inflow < 0.0:
                raise ValueError(f"daily_inflow_liters must be >= 0, got {inflow}.")
        elif isinstance(self.daily_inflow_liters, Sequence) and not isinstance(
            self.daily_inflow_liters, (str, bytes)
        ):
            if len(self.daily_inflow_liters) != self.simulation_days:
                raise ValueError(
                    f"daily_inflow_liters sequence length ({len(self.daily_inflow_liters)}) "
                    f"must equal simulation_days ({self.simulation_days})."
                )
            for idx, v in enumerate(self.daily_inflow_liters):
                if isinstance(v, bool):
                    raise ValueError(f"daily_inflow_liters[{idx}] must be numeric, got bool.")
                fv = _require_finite(f"daily_inflow_liters[{idx}]", v)
                if fv < 0.0:
                    raise ValueError(f"daily_inflow_liters[{idx}] must be >= 0, got {fv}.")
        else:
            raise ValueError(
                "daily_inflow_liters must be a non-negative number or a sequence of length simulation_days."
            )

        if self.enforce_reserve_floor and init + MASS_BALANCE_TOL < res:
            raise ValueError(
                f"When enforce_reserve_floor=True, initial_storage_liters ({init}) "
                f"must be >= min_reserve_liters ({res})."
            )

    def resolve_inflow_series(self) -> tuple[float, ...]:
        """Expand scalar or sequence inflow configuration to a validated tuple."""
        self.validate()
        if isinstance(self.daily_inflow_liters, (int, float)):
            return tuple(float(self.daily_inflow_liters) for _ in range(self.simulation_days))
        return tuple(float(v) for v in self.daily_inflow_liters)


@dataclass(frozen=True)
class DailyWaterBalance:
    """Single-day water balance state and flow record (all volumes in liters)."""

    day_index: int
    date: str | None
    starting_storage_liters: float
    inflow_liters: float
    demand_liters: float
    delivered_liters: float
    ending_storage_liters: float
    overflow_liters: float
    unmet_demand_liters: float
    available_reserve_liters: float
    below_reserve: bool
    storage_utilization_pct: float
    mass_balance_error_liters: float


@dataclass(frozen=True)
class ScenarioSummary:
    """Aggregated operational and conservation metrics for a single tank simulation."""

    zone_id: str
    mode: str
    mode_label: str
    demand_source: str
    is_theoretical_oracle: bool
    enforce_reserve_floor: bool
    simulation_days: int
    tank_capacity_liters: float
    initial_storage_liters: float
    final_storage_liters: float
    min_reserve_liters: float
    total_inflow_liters: float
    total_demand_liters: float
    total_delivered_liters: float
    total_shortage_liters: float
    total_overflow_liters: float
    days_below_reserve: int
    days_with_shortage: int
    days_with_overflow: int
    avg_storage_liters: float
    min_storage_liters: float
    max_storage_liters: float
    tank_utilization_pct: float
    demand_satisfaction_pct: float
    max_daily_mass_balance_error_liters: float
    cumulative_mass_balance_error_liters: float


@dataclass(frozen=True)
class TankSimulationResult:
    """Full immutable output of a single tank water-balance simulation run."""

    config: dict[str, Any]
    summary: ScenarioSummary
    daily_records: tuple[DailyWaterBalance, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "summary": asdict(self.summary),
            "daily_records": [asdict(r) for r in self.daily_records],
        }


def _normalize_demand_series(
    demand: float | Sequence[float],
    simulation_days: int,
) -> tuple[float, ...]:
    if isinstance(demand, (int, float)) and not isinstance(demand, bool):
        fd = _require_finite("demand", demand)
        if fd < 0.0:
            raise ValueError(f"demand must be >= 0, got {fd}.")
        return tuple(fd for _ in range(simulation_days))
    if isinstance(demand, Sequence) and not isinstance(demand, (str, bytes)):
        if len(demand) != simulation_days:
            raise ValueError(
                f"demand sequence length ({len(demand)}) must equal simulation_days ({simulation_days})."
            )
        out: list[float] = []
        for idx, v in enumerate(demand):
            if isinstance(v, bool):
                raise ValueError(f"demand[{idx}] must be numeric, got bool.")
            fv = _require_finite(f"demand[{idx}]", v)
            if fv < 0.0:
                raise ValueError(f"demand[{idx}] must be >= 0, got {fv}.")
            out.append(fv)
        return tuple(out)
    raise ValueError("demand must be a non-negative number or a sequence of length simulation_days.")


def _normalize_dates(dates: Sequence[str] | None, simulation_days: int) -> tuple[str | None, ...]:
    if dates is None:
        return tuple(None for _ in range(simulation_days))
    if len(dates) != simulation_days:
        raise ValueError(
            f"dates length ({len(dates)}) must equal simulation_days ({simulation_days})."
        )
    return tuple(str(d) for d in dates)


def simulate_tank_balance(
    config: TankConfig,
    demand: float | Sequence[float],
    mode: SimulationMode,
    dates: Sequence[str] | None = None,
) -> TankSimulationResult:
    """Run a deterministic daily tank water-balance simulation.

    Order of daily operations (explicit assumption documented in TANK_WATER_BALANCE.md):
        1. Start with ``starting_storage_liters``.
        2. Add daily supply ``inflow_liters`` (``available = starting + inflow``).
        3. Serve ``demand_liters`` against usable water above the active floor
           (``0`` normally, or ``min_reserve_liters`` if ``enforce_reserve_floor=True``).
           Any unserved demand is recorded in ``unmet_demand_liters`` (>= 0).
        4. Cap remaining water at ``tank_capacity_liters``. Any excess above
           capacity is recorded in ``overflow_liters`` (>= 0).
        5. Verify exact conservation:
           ``ending = starting + inflow - demand - overflow + unmet_demand``.

    This convention avoids silently discarding either overflow or unmet demand.
    """
    if not isinstance(mode, SimulationMode):
        raise ValueError(f"mode must be a SimulationMode enum value, got {mode!r}.")

    inflow_series = config.resolve_inflow_series()
    demand_series = _normalize_demand_series(demand, config.simulation_days)
    date_series = _normalize_dates(dates, config.simulation_days)

    cap = float(config.tank_capacity_liters)
    min_res = float(config.min_reserve_liters)
    floor = min_res if config.enforce_reserve_floor else 0.0
    storage = float(config.initial_storage_liters)

    records: list[DailyWaterBalance] = []
    max_daily_err = 0.0

    for i in range(config.simulation_days):
        start_s = storage
        inflow = inflow_series[i]
        dem = demand_series[i]

        available_total = start_s + inflow
        # Determine how much demand can be served without violating active floor
        usable_for_demand = max(0.0, available_total - floor)
        delivered = min(dem, usable_for_demand)
        unmet = dem - delivered

        post_demand = available_total - delivered
        if post_demand > cap:
            overflow = post_demand - cap
            end_s = cap
        else:
            overflow = 0.0
            end_s = post_demand

        # Guard against tiny negative float dust (never hides real violations)
        if -MASS_BALANCE_TOL < end_s < 0.0:
            end_s = 0.0
        if end_s < 0.0 or end_s > cap + MASS_BALANCE_TOL:
            raise RuntimeError(
                f"Physical storage bound violated on day {i}: ending={end_s}, capacity={cap}."
            )
        if end_s > cap:
            end_s = cap

        rhs = start_s + inflow - dem - overflow + unmet
        daily_err = abs(end_s - rhs)
        if daily_err > max_daily_err:
            max_daily_err = daily_err
        if daily_err > MASS_BALANCE_TOL:
            raise RuntimeError(
                f"Water mass balance conservation violated on day {i}: error={daily_err} L."
            )

        avail_res = max(0.0, end_s - min_res)
        below_res = end_s + MASS_BALANCE_TOL < min_res
        util_pct = (end_s / cap) * 100.0

        records.append(
            DailyWaterBalance(
                day_index=i,
                date=date_series[i],
                starting_storage_liters=start_s,
                inflow_liters=inflow,
                demand_liters=dem,
                delivered_liters=delivered,
                ending_storage_liters=end_s,
                overflow_liters=overflow,
                unmet_demand_liters=unmet,
                available_reserve_liters=avail_res,
                below_reserve=below_res,
                storage_utilization_pct=util_pct,
                mass_balance_error_liters=daily_err,
            )
        )
        storage = end_s

    total_inflow = sum(r.inflow_liters for r in records)
    total_demand = sum(r.demand_liters for r in records)
    total_delivered = sum(r.delivered_liters for r in records)
    total_shortage = sum(r.unmet_demand_liters for r in records)
    total_overflow = sum(r.overflow_liters for r in records)

    days_below_res = sum(1 for r in records if r.below_reserve)
    days_short = sum(1 for r in records if r.unmet_demand_liters > MASS_BALANCE_TOL)
    days_over = sum(1 for r in records if r.overflow_liters > MASS_BALANCE_TOL)

    endings = [r.ending_storage_liters for r in records]
    avg_s = sum(endings) / len(endings)
    min_s = min(endings)
    max_s = max(endings)
    util_pct_avg = (avg_s / cap) * 100.0
    sat_pct = (total_delivered / total_demand) * 100.0 if total_demand > 0.0 else 100.0

    cum_lhs = records[-1].ending_storage_liters - records[0].starting_storage_liters
    cum_rhs = total_inflow - total_demand - total_overflow + total_shortage
    cum_err = abs(cum_lhs - cum_rhs)

    cfg_dict = {
        "zone_id": config.zone_id,
        "tank_capacity_liters": config.tank_capacity_liters,
        "initial_storage_liters": config.initial_storage_liters,
        "min_reserve_liters": config.min_reserve_liters,
        "daily_inflow_liters": (
            list(config.daily_inflow_liters)
            if isinstance(config.daily_inflow_liters, Sequence)
            and not isinstance(config.daily_inflow_liters, (str, bytes))
            else float(config.daily_inflow_liters)
        ),
        "demand_source": config.demand_source,
        "simulation_days": config.simulation_days,
        "enforce_reserve_floor": config.enforce_reserve_floor,
    }

    summary = ScenarioSummary(
        zone_id=config.zone_id,
        mode=mode.value,
        mode_label=MODE_LABELS[mode],
        demand_source=config.demand_source,
        is_theoretical_oracle=(mode == SimulationMode.ORACLE_ACTUAL),
        enforce_reserve_floor=config.enforce_reserve_floor,
        simulation_days=config.simulation_days,
        tank_capacity_liters=cap,
        initial_storage_liters=float(config.initial_storage_liters),
        final_storage_liters=records[-1].ending_storage_liters,
        min_reserve_liters=min_res,
        total_inflow_liters=round(total_inflow, 4),
        total_demand_liters=round(total_demand, 4),
        total_delivered_liters=round(total_delivered, 4),
        total_shortage_liters=round(total_shortage, 4),
        total_overflow_liters=round(total_overflow, 4),
        days_below_reserve=days_below_res,
        days_with_shortage=days_short,
        days_with_overflow=days_over,
        avg_storage_liters=round(avg_s, 4),
        min_storage_liters=round(min_s, 4),
        max_storage_liters=round(max_s, 4),
        tank_utilization_pct=round(util_pct_avg, 4),
        demand_satisfaction_pct=round(sat_pct, 4),
        max_daily_mass_balance_error_liters=max_daily_err,
        cumulative_mass_balance_error_liters=cum_err,
    )

    return TankSimulationResult(config=cfg_dict, summary=summary, daily_records=tuple(records))


def run_zone_three_mode_comparison(
    zone_id: str,
    tank_capacity_liters: float,
    initial_storage_liters: float,
    min_reserve_liters: float,
    daily_inflow_liters: float,
    fixed_daily_demand_liters: float,
    dataset_name: str = "synthetic_2y_5zones",
    forecast_model_name: str = "ridge_linear_stdlib",
    horizon_days: int = 1,
    enforce_reserve_floor: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Read-only helper comparing all three modes on persisted test-split forecasts & actuals.

    Never writes to SQLite and requires all tank parameters to be passed explicitly
    so no infrastructure assumptions are hidden inside the engine.
    """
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

    base_kwargs = dict(
        tank_capacity_liters=tank_capacity_liters,
        initial_storage_liters=initial_storage_liters,
        min_reserve_liters=min_reserve_liters,
        daily_inflow_liters=daily_inflow_liters,
        simulation_days=n_days,
        enforce_reserve_floor=enforce_reserve_floor,
        zone_id=zone_id,
    )

    fixed_res = simulate_tank_balance(
        TankConfig(**base_kwargs, demand_source=f"fixed_constant_{fixed_daily_demand_liters:.0f}L"),
        demand=fixed_daily_demand_liters,
        mode=SimulationMode.FIXED_DEMAND,
        dates=dates,
    )
    forecast_res = simulate_tank_balance(
        TankConfig(
            **base_kwargs,
            demand_source=f"{dataset_name}:{forecast_model_name}:h{horizon_days}_predicted",
        ),
        demand=forecasts,
        mode=SimulationMode.FORECAST_DRIVEN,
        dates=dates,
    )
    oracle_res = simulate_tank_balance(
        TankConfig(
            **base_kwargs,
            demand_source=f"{dataset_name}:actual_future_demand_oracle_benchmark",
        ),
        demand=actuals,
        mode=SimulationMode.ORACLE_ACTUAL,
        dates=dates,
    )

    return {
        "disclaimer": (
            "SYNTHETIC / ILLUSTRATIVE SCENARIO — Tank capacities, reserves, and inflows are "
            "configurable assumptions, not verified campus infrastructure specifications. "
            "Pump optimization is NOT implemented in Stage 2.5.1."
        ),
        "dataset_name": dataset_name,
        "zone_id": zone_id,
        "date_range": [dates[0], dates[-1]],
        "n_days": n_days,
        "assumptions": base_kwargs | {"fixed_daily_demand_liters": fixed_daily_demand_liters},
        "scenarios": {
            SimulationMode.FIXED_DEMAND.value: asdict(fixed_res.summary),
            SimulationMode.FORECAST_DRIVEN.value: asdict(forecast_res.summary),
            SimulationMode.ORACLE_ACTUAL.value: asdict(oracle_res.summary),
        },
    }


def export_stage_251_demo_report(output_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Generate a read-only illustrative three-mode report for Z1-Z5 using assumed config values."""
    from water_intelligence.config import DEFAULT_ZONES

    output_dir.mkdir(parents=True, exist_ok=True)
    zones_out: dict[str, Any] = {}
    for z in DEFAULT_ZONES:
        # Explicit illustrative assumptions drawn from configs/default_config.yaml
        cap = z.tank_capacity_liters
        init = round(cap * 0.50, 2)
        reserve = round(cap * 0.15, 2)
        inflow = z.base_demand_liters
        zones_out[z.zone_id] = run_zone_three_mode_comparison(
            zone_id=z.zone_id,
            tank_capacity_liters=cap,
            initial_storage_liters=init,
            min_reserve_liters=reserve,
            daily_inflow_liters=inflow,
            fixed_daily_demand_liters=z.base_demand_liters,
            enforce_reserve_floor=False,
        )

    payload = {
        "stage": "2.5.1 — Tank Capacity and Water Balance",
        "pump_optimization_included": False,
        "equation": "Ending = Starting + Inflow - Demand - Overflow + Unmet_Demand (all flows >= 0)",
        "data_disclaimer": (
            "SYNTHETIC DATA & ASSUMED TANK PARAMETERS — Not real-world campus measurements or "
            "engineering design specifications."
        ),
        "zones": zones_out,
    }
    (output_dir / "tank_water_balance_stage_251.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    rep = export_stage_251_demo_report()
    print("=== STAGE 2.5.1 TANK WATER BALANCE (SYNTHETIC TEST SPLIT, 110d, ASSUMED PARAMS) ===")
    print("Zone | Mode            | Cap (L) | Avg (L) | Util% | Sat%  | Short (L) | Over (L)  | BelowRes")
    for zid, zdata in rep["zones"].items():
        for mode_key, s in zdata["scenarios"].items():
            print(
                f"{zid:4s} | {mode_key:15s} | {s['tank_capacity_liters']:7,.0f} | "
                f"{s['avg_storage_liters']:7,.0f} | {s['tank_utilization_pct']:5.1f} | "
                f"{s['demand_satisfaction_pct']:5.1f} | {s['total_shortage_liters']:9,.0f} | "
                f"{s['total_overflow_liters']:9,.0f} | {s['days_below_reserve']:8d}"
            )
