"""Thin, side-effect-free adapter to validated Stage 2.5.1–2.5.3 engines.

Guarantees:
- Zero duplicated simulation, pump scheduling, or optimization algorithms.
- Never writes to SQLite or overwrites validated Stage 2 JSON/CSV artifacts.
- Explicitly tags every payload with its ``ResultOrigin``:
    - ``VALIDATED_HISTORICAL`` (persisted Stage 2.5.1–2.5.3 report)
    - ``POST_HOC_REPLAY`` (immutable schedule replayed on actual demand)
    - ``INTERACTIVE_WHAT_IF`` (ephemeral in-memory user simulation)
    - ``THEORETICAL_ORACLE`` (strictly non-operational oracle benchmark)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from enum import Enum
from typing import Any

from dashboard.services.data_loader import load_json_artifact
from water_intelligence.analytics.integrated_optimization import (
    CandidateSpec,
    ForecastInput,
    ObjectiveWeights,
    OperationalConstraints,
    RobustnessConstraints,
    run_zone_integrated_evaluation,
)
from water_intelligence.analytics.optimization import (
    SimulationMode,
    TankConfig,
    simulate_tank_balance,
)
from water_intelligence.analytics.pump_optimization import (
    PumpScheduleConfig,
    ScheduleStrategy,
    replay_schedule_on_actual_demand,
    schedule_pumps,
)


class ResultOrigin(str, Enum):
    """Strict label distinguishing validated artifacts from interactive runs."""

    VALIDATED_HISTORICAL = "validated_historical_artifact"
    POST_HOC_REPLAY = "post_hoc_realized_replay"
    INTERACTIVE_WHAT_IF = "interactive_what_if_simulation"
    THEORETICAL_ORACLE = "theoretical_oracle_benchmark"


def get_validated_tank_report() -> dict[str, Any]:
    """Load the persisted Stage 2.5.1 tank water-balance report read-only."""
    payload = load_json_artifact(
        "stage_251_tank",
        required_keys=("stage", "equation", "zones"),
    )
    return {
        "result_origin": ResultOrigin.VALIDATED_HISTORICAL.value,
        "persisted_artifact": "stage_251_tank",
        "payload": payload,
    }


def get_validated_pump_report() -> dict[str, Any]:
    """Load the persisted Stage 2.5.2 pump scheduling report read-only."""
    payload = load_json_artifact(
        "stage_252_pump",
        required_keys=("stage", "portfolio_totals", "portfolio_post_hoc_realized_totals", "zones"),
    )
    return {
        "result_origin": ResultOrigin.VALIDATED_HISTORICAL.value,
        "persisted_artifact": "stage_252_pump",
        "payload": payload,
    }


def get_validated_optimization_report() -> dict[str, Any]:
    """Load the persisted Stage 2.5.3 integrated optimization report read-only."""
    payload = load_json_artifact(
        "stage_253_optimization",
        required_keys=("stage", "portfolio", "zones", "is_globally_optimal"),
    )
    return {
        "result_origin": ResultOrigin.VALIDATED_HISTORICAL.value,
        "persisted_artifact": "stage_253_optimization",
        "payload": payload,
    }


def run_interactive_tank_what_if(
    tank_config: TankConfig,
    demand: float | Sequence[float],
    mode: SimulationMode,
    dates: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run an ephemeral in-memory tank simulation reusing Stage 2.5.1 logic."""
    result = simulate_tank_balance(tank_config, demand, mode, dates=dates)
    origin = (
        ResultOrigin.THEORETICAL_ORACLE
        if mode == SimulationMode.ORACLE_ACTUAL
        else ResultOrigin.INTERACTIVE_WHAT_IF
    )
    return {
        "result_origin": origin.value,
        "is_persisted": False,
        "is_theoretical_oracle": origin == ResultOrigin.THEORETICAL_ORACLE,
        "summary": asdict(result.summary),
        "daily_records": [asdict(r) for r in result.daily_records],
    }


def run_interactive_pump_what_if(
    tank_config: TankConfig,
    pump_config: PumpScheduleConfig,
    planning_demand: Sequence[float],
    strategy: ScheduleStrategy,
    data_mode: SimulationMode,
    dates: Sequence[str] | None = None,
    post_hoc_actual_demand: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run an ephemeral in-memory pump schedule reusing Stage 2.5.2 logic."""
    sched = schedule_pumps(
        tank_config=tank_config,
        pump_config=pump_config,
        planning_demand=planning_demand,
        strategy=strategy,
        data_mode=data_mode,
        dates=dates,
    )
    origin = (
        ResultOrigin.THEORETICAL_ORACLE
        if data_mode == SimulationMode.ORACLE_ACTUAL
        else ResultOrigin.INTERACTIVE_WHAT_IF
    )
    response: dict[str, Any] = {
        "result_origin": origin.value,
        "is_persisted": False,
        "is_theoretical_oracle": origin == ResultOrigin.THEORETICAL_ORACLE,
        "summary": asdict(sched.summary),
        "post_hoc_replay": None,
    }
    if post_hoc_actual_demand is not None:
        replay = replay_schedule_on_actual_demand(
            sched,
            tank_capacity_liters=tank_config.tank_capacity_liters,
            initial_storage_liters=tank_config.initial_storage_liters,
            min_reserve_liters=tank_config.min_reserve_liters,
            actual_demand=post_hoc_actual_demand,
            enforce_reserve_floor=tank_config.enforce_reserve_floor,
            dates=dates,
        )
        response["post_hoc_replay"] = {
            "result_origin": ResultOrigin.POST_HOC_REPLAY.value,
            "is_persisted": False,
            "metrics": replay,
        }
    return response


def run_interactive_optimization_what_if(
    forecast_input: ForecastInput,
    tank_capacity_liters: float,
    initial_storage_liters: float,
    base_pump_config: PumpScheduleConfig,
    candidates: Sequence[CandidateSpec] | None = None,
    weights: ObjectiveWeights | None = None,
    constraints: OperationalConstraints | None = None,
    robustness_constraints: RobustnessConstraints | None = None,
    actual_demand: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run an ephemeral in-memory Stage 2.5.3 optimization evaluation (no disk writes)."""
    evaluation = run_zone_integrated_evaluation(
        forecast_input=forecast_input,
        tank_capacity_liters=tank_capacity_liters,
        initial_storage_liters=initial_storage_liters,
        base_pump_config=base_pump_config,
        candidates=candidates,
        weights=weights,
        constraints=constraints,
        robustness_constraints=robustness_constraints,
        actual_demand=actual_demand,
    )
    return {
        "result_origin": ResultOrigin.INTERACTIVE_WHAT_IF.value,
        "is_persisted": False,
        "evaluation": evaluation,
    }


__all__ = [
    "ResultOrigin",
    "get_validated_optimization_report",
    "get_validated_pump_report",
    "get_validated_tank_report",
    "run_interactive_optimization_what_if",
    "run_interactive_pump_what_if",
    "run_interactive_tank_what_if",
]
