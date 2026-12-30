"""Integrated water-energy multi-objective scenario evaluation & decision support (Stage 2.5.3).

Connects existing modules exclusively through their public interfaces (zero duplication):
    Forecasting / Uncertainty (Stage 2.4)
        -> Tank Water Balance (Stage 2.5.1: ``optimization.py``)
        -> Pump Scheduling, Energy, Cost & CO2 (Stage 2.5.2: ``pump_optimization.py``)
        -> Constraint Evaluation, Normalization, Pareto Front, Sensitivity & Recommendations

Strict Methodological Guarantees:
- Pure Python standard-library implementation; deterministic grid search + Pareto analysis.
- Does NOT claim global optimality (no LP/MILP solver is used or claimed).
- Actual future demand is NEVER passed into operational schedule generation,
  constraint checking, Pareto ranking, or recommendation selection.
- Paired post-hoc realized-demand replay is executed ONLY after all schedules
  are frozen, and energy/cost/CO2 remain attributed to the original schedule.
- ``ORACLE_BENCHMARK_ONLY`` is kept strictly separate from operational recommendations.
- Synthetic datasets and assumed infrastructure configs are labelled illustrative.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from water_intelligence.analytics.optimization import (
    MASS_BALANCE_TOL,
    SimulationMode,
    TankConfig,
    simulate_tank_balance,
)
from water_intelligence.analytics.pump_optimization import (
    PowerMethod,
    PumpScheduleConfig,
    PumpScheduleResult,
    PumpUnit,
    ScheduleStrategy,
    format_demand_satisfaction,
    make_default_tou_windows,
    replay_schedule_on_actual_demand,
    schedule_pumps,
)
from water_intelligence.config import DEFAULT_DB_PATH, DEFAULT_OPERATIONS, DEFAULT_ZONES, PROCESSED_DIR

OBJECTIVE_KEYS: tuple[str, ...] = (
    "energy_kwh",
    "electricity_cost_inr",
    "co2_kg",
    "unmet_demand_liters",
    "overflow_liters",
    "days_below_reserve",
)

NO_FEASIBLE_STATUS = "NO_FEASIBLE_OPERATIONAL_SCENARIO"
NO_ROBUST_FEASIBLE_STATUS = "NO_ROBUST_FEASIBLE_OPERATIONAL_SCENARIO"


@dataclass(frozen=True)
class RobustnessConstraints:
    """Configurable forecast-origin uncertainty robustness constraints.

    Evaluated strictly against operationally available forecast uncertainty
    scenarios (e.g. calibrated ``upper_80`` / ``upper_95`` bounds, or a clearly
    labelled degraded stress fallback when intervals are unavailable).
    NEVER reads actual future demand.
    """

    uncertainty_scenario: str = "upper_80"  # 'upper_80' | 'upper_95' | 'stress_positive'
    fallback_stress_error_ratio: float = 0.10
    min_demand_satisfaction_pct: float = 99.0
    max_unmet_demand_liters: float = 0.0
    max_days_below_reserve: int = 0
    max_overflow_liters: float | None = None

    def validate(self) -> None:
        if self.uncertainty_scenario not in ("upper_80", "upper_95", "stress_positive"):
            raise ValueError(
                f"uncertainty_scenario must be 'upper_80', 'upper_95', or 'stress_positive', "
                f"got {self.uncertainty_scenario!r}."
            )
        err = _require_finite("fallback_stress_error_ratio", self.fallback_stress_error_ratio)
        if err < 0.0:
            raise ValueError(f"fallback_stress_error_ratio must be >= 0, got {err}.")
        sat = _require_finite("min_demand_satisfaction_pct", self.min_demand_satisfaction_pct)
        if not (0.0 <= sat <= 100.0):
            raise ValueError(f"min_demand_satisfaction_pct must lie in [0, 100], got {sat}.")
        max_u = _require_finite("max_unmet_demand_liters", self.max_unmet_demand_liters)
        if max_u < 0.0:
            raise ValueError(f"max_unmet_demand_liters must be >= 0, got {max_u}.")
        if isinstance(self.max_days_below_reserve, bool) or self.max_days_below_reserve < 0:
            raise ValueError(
                f"max_days_below_reserve must be a non-negative integer, got {self.max_days_below_reserve!r}."
            )
        if self.max_overflow_liters is not None:
            mo = _require_finite("max_overflow_liters", self.max_overflow_liters)
            if mo < 0.0:
                raise ValueError(f"max_overflow_liters must be >= 0, got {mo}.")


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


@dataclass(frozen=True)
class ForecastInput:
    """Validated operational forecast and optional uncertainty interval input.

    Contains NO actual future demand so operational schedulers physically cannot leak it.
    """

    zone_id: str
    dates: tuple[str, ...]
    point_forecasts: tuple[float, ...]
    lower_80: tuple[float, ...] | None
    upper_80: tuple[float, ...] | None
    upper_95_half_width: float | None
    interval_80_status: str
    interval_95_status: str
    interval_80_reason: str
    interval_95_reason: str
    provenance: str

    @property
    def n_days(self) -> int:
        return len(self.dates)

    def upper_95_series(self) -> tuple[float, ...] | None:
        if self.interval_95_status != "VALID_CONFORMAL" or self.upper_95_half_width is None:
            return None
        return tuple(p + self.upper_95_half_width for p in self.point_forecasts)


def prepare_forecast_input(
    zone_id: str,
    dates: Sequence[str],
    point_forecasts: Sequence[float],
    lower_80: Sequence[float | None] | None = None,
    upper_80: Sequence[float | None] | None = None,
    interval_80_status: str | None = None,
    interval_95_half_width: float | None = None,
    interval_95_status: str | None = None,
    provenance: str = "unspecified",
) -> ForecastInput:
    """Validate point forecasts and optional prediction intervals with safe fallback."""
    n = len(dates)
    if n == 0 or len(point_forecasts) != n:
        raise ValueError("dates and point_forecasts must be non-empty and equal length.")

    pts = tuple(_require_finite(f"point_forecasts[{i}]", v) for i, v in enumerate(point_forecasts))
    if any(p < 0.0 for p in pts):
        raise ValueError("point_forecasts must be non-negative.")

    # Validate 80% interval series (gracefully degrade on missing or invalid bounds)
    lo80_out: tuple[float, ...] | None = None
    hi80_out: tuple[float, ...] | None = None
    s80 = interval_80_status or "UNAVAILABLE"
    r80 = ""

    if lower_80 is None or upper_80 is None:
        s80 = "UNAVAILABLE_FALLBACK_TO_POINT"
        r80 = "80% prediction interval bounds were not provided; falling back to point forecast."
    elif len(lower_80) != n or len(upper_80) != n:
        s80 = "INVALID_FALLBACK_TO_POINT"
        r80 = "80% interval length does not match point_forecasts; falling back to point forecast."
    elif any(lo is None or hi is None for lo, hi in zip(lower_80, upper_80)):
        s80 = "UNAVAILABLE_FALLBACK_TO_POINT"
        r80 = "80% interval contains missing/NULL entries; falling back to point forecast."
    else:
        lo_vals = [float(v) for v in lower_80]  # type: ignore[arg-type]
        hi_vals = [float(v) for v in upper_80]  # type: ignore[arg-type]
        if any(not (math.isfinite(lo) and math.isfinite(hi)) for lo, hi in zip(lo_vals, hi_vals)):
            s80 = "INVALID_FALLBACK_TO_POINT"
            r80 = "80% interval contains non-finite values; falling back to point forecast."
        elif any(lo < 0.0 or hi < lo or hi + MASS_BALANCE_TOL < p for lo, p, hi in zip(lo_vals, pts, hi_vals)):
            s80 = "INVALID_FALLBACK_TO_POINT"
            r80 = "80% interval violates 0 <= lower <= point <= upper; falling back to point forecast."
        else:
            lo80_out = tuple(lo_vals)
            hi80_out = tuple(hi_vals)
            s80 = interval_80_status or "VALID_CONFORMAL"
            r80 = "Validated non-negative 80% interval bounds (nominal coverage is NOT a real-world guarantee)."

    # Validate 95% half-width (supports Stage 2.4 INSUFFICIENT_CALIBRATION_SAMPLE status)
    hw95: float | None = None
    s95 = interval_95_status or "UNAVAILABLE"
    r95 = ""
    if s95 == "VALID_CONFORMAL" and interval_95_half_width is not None:
        cand = _require_finite("interval_95_half_width", interval_95_half_width)
        if cand >= 0.0:
            hw95 = cand
            r95 = "Validated 95% conformal half-width from calibration report (nominal coverage is NOT a real-world guarantee)."
        else:
            s95 = "INVALID_FALLBACK_TO_POINT"
            r95 = "95% conformal half-width is negative; falling back to point forecast."
    elif s95 == "INSUFFICIENT_CALIBRATION_SAMPLE":
        r95 = "95% interval marked INSUFFICIENT_CALIBRATION_SAMPLE in uncertainty report; falling back to point forecast."
    else:
        s95 = "UNAVAILABLE_FALLBACK_TO_POINT"
        r95 = "95% conformal half-width unavailable; falling back to point forecast."

    return ForecastInput(
        zone_id=zone_id,
        dates=tuple(str(d) for d in dates),
        point_forecasts=pts,
        lower_80=lo80_out,
        upper_80=hi80_out,
        upper_95_half_width=hw95,
        interval_80_status=s80,
        interval_95_status=s95,
        interval_80_reason=r80,
        interval_95_reason=r95,
        provenance=provenance,
    )


def load_zone_inputs_from_artifacts(
    zone_id: str,
    dataset_name: str = "synthetic_2y_5zones",
    model_name: str = "ridge_linear_stdlib",
    horizon_days: int = 1,
    db_path: Path = DEFAULT_DB_PATH,
    uncertainty_json_path: Path = PROCESSED_DIR / "uncertainty_intervals.json",
) -> tuple[ForecastInput, tuple[float, ...]]:
    """Read-only loader returning (operational ForecastInput, separate post-hoc actuals)."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.full_date, f.predicted_liters, f.lower_80_liters, f.upper_80_liters, f.actual_liters
            FROM fact_forecast f
            JOIN dim_date d ON f.date_key = d.date_key
            WHERE f.dataset_name = ?
              AND f.zone_id = ?
              AND f.model_name = ?
              AND f.horizon_days = ?
            ORDER BY d.full_date ASC
            """,
            (dataset_name, zone_id, model_name, horizon_days),
        ).fetchall()

    if not rows:
        raise ValueError(
            f"No forecast rows found for dataset={dataset_name}, zone={zone_id}, "
            f"model={model_name}, horizon={horizon_days}."
        )

    dates = [r[0] for r in rows]
    preds = [float(r[1]) for r in rows]
    lo80 = [r[2] for r in rows]
    hi80 = [r[3] for r in rows]
    actuals = tuple(float(r[4]) for r in rows)

    s95 = "UNAVAILABLE"
    hw95: float | None = None
    s80 = "UNAVAILABLE"
    if uncertainty_json_path.exists():
        urep = json.loads(uncertainty_json_path.read_text(encoding="utf-8"))
        proto_a = urep.get(dataset_name, {}).get("protocol_a_rolling_one_step", {}).get(zone_id)
        if proto_a:
            i80 = proto_a.get("interval_80", {})
            i95 = proto_a.get("interval_95", {})
            s80 = str(i80.get("status", "UNAVAILABLE"))
            s95 = str(i95.get("status", "UNAVAILABLE"))
            hw95 = i95.get("half_width_liters")

    f_input = prepare_forecast_input(
        zone_id=zone_id,
        dates=dates,
        point_forecasts=preds,
        lower_80=lo80,
        upper_80=hi80,
        interval_80_status=s80,
        interval_95_half_width=hw95,
        interval_95_status=s95,
        provenance=f"sqlite:{db_path.name}:{dataset_name}:{model_name}:h{horizon_days}+{uncertainty_json_path.name}",
    )
    return f_input, actuals


@dataclass(frozen=True)
class ObjectiveWeights:
    """Configurable non-negative weights for normalized multi-objective scoring."""

    energy_kwh: float = 0.20
    electricity_cost_inr: float = 0.25
    co2_kg: float = 0.15
    unmet_demand_liters: float = 0.20
    overflow_liters: float = 0.10
    days_below_reserve: float = 0.10

    def validate(self) -> None:
        vals = self.as_dict()
        for k, v in vals.items():
            fv = _require_finite(f"weight.{k}", v)
            if fv < 0.0:
                raise ValueError(f"Objective weight '{k}' must be >= 0, got {fv}.")
        if sum(vals.values()) <= 0.0:
            raise ValueError("At least one objective weight must be > 0.")

    def as_dict(self) -> dict[str, float]:
        return {
            "energy_kwh": float(self.energy_kwh),
            "electricity_cost_inr": float(self.electricity_cost_inr),
            "co2_kg": float(self.co2_kg),
            "unmet_demand_liters": float(self.unmet_demand_liters),
            "overflow_liters": float(self.overflow_liters),
            "days_below_reserve": float(self.days_below_reserve),
        }


@dataclass(frozen=True)
class OperationalConstraints:
    """Configurable hard operational service and infrastructure constraints."""

    min_demand_satisfaction_pct: float = 99.0
    max_unmet_demand_liters: float = 0.0
    max_days_below_reserve: int = 0
    enforce_reserve_floor_in_tank: bool = False
    require_pump_capacity_feasible: bool = True

    def validate(self) -> None:
        sat = _require_finite("min_demand_satisfaction_pct", self.min_demand_satisfaction_pct)
        if not (0.0 <= sat <= 100.0):
            raise ValueError(f"min_demand_satisfaction_pct must lie in [0, 100], got {sat}.")
        max_u = _require_finite("max_unmet_demand_liters", self.max_unmet_demand_liters)
        if max_u < 0.0:
            raise ValueError(f"max_unmet_demand_liters must be >= 0, got {max_u}.")
        if isinstance(self.max_days_below_reserve, bool) or self.max_days_below_reserve < 0:
            raise ValueError(
                f"max_days_below_reserve must be a non-negative integer, got {self.max_days_below_reserve!r}."
            )


@dataclass(frozen=True)
class CandidateSpec:
    """Specification for a single deterministic operational candidate strategy."""

    name: str
    family: str  # 'baseline' | 'demand_responsive' | 'reserve_aware' | 'uncertainty_aware'
    strategy: ScheduleStrategy
    min_reserve_ratio: float
    buffer_ratio: float
    uncertainty_bound: str | None = None  # None | 'upper_80' | 'upper_95'
    description: str = ""


def build_default_candidate_grid(
    default_reserve_ratio: float = DEFAULT_OPERATIONS["min_tank_reserve_ratio"],
    default_buffer_ratio: float = DEFAULT_OPERATIONS["safety_buffer_ratio"],
) -> tuple[CandidateSpec, ...]:
    """Deterministic grid covering baseline, responsive, reserve-aware, and uncertainty-aware."""
    return (
        CandidateSpec(
            name="fixed_baseline",
            family="baseline",
            strategy=ScheduleStrategy.FIXED_BASELINE,
            min_reserve_ratio=default_reserve_ratio,
            buffer_ratio=0.0,
            uncertainty_bound=None,
            description="Stage 2.5.2 fixed-hours baseline schedule (fair reference).",
        ),
        CandidateSpec(
            name="responsive_pt_r15_b10",
            family="demand_responsive",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=default_reserve_ratio,
            buffer_ratio=default_buffer_ratio,
            uncertainty_bound=None,
            description="Stage 2.5.2 demand-responsive heuristic on point forecast.",
        ),
        CandidateSpec(
            name="reserve_pt_r15_b00",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.15,
            buffer_ratio=0.00,
            uncertainty_bound=None,
            description="Minimum reserve 15%, zero extra point-forecast buffer.",
        ),
        CandidateSpec(
            name="reserve_pt_r15_b20",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.15,
            buffer_ratio=0.20,
            uncertainty_bound=None,
            description="Minimum reserve 15%, 20% point-forecast buffer.",
        ),
        CandidateSpec(
            name="reserve_pt_r20_b10",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.20,
            buffer_ratio=0.10,
            uncertainty_bound=None,
            description="Elevated 20% minimum reserve, 10% point-forecast buffer.",
        ),
        CandidateSpec(
            name="reserve_pt_r20_b20",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.20,
            buffer_ratio=0.20,
            uncertainty_bound=None,
            description="Elevated 20% minimum reserve, 20% point-forecast buffer.",
        ),
        CandidateSpec(
            name="reserve_pt_r25_b10",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.25,
            buffer_ratio=0.10,
            uncertainty_bound=None,
            description="Conservative 25% minimum reserve, 10% point-forecast buffer.",
        ),
        CandidateSpec(
            name="reserve_pt_r25_b25",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.25,
            buffer_ratio=0.25,
            uncertainty_bound=None,
            description="Conservative 25% minimum reserve, 25% point-forecast buffer.",
        ),
        CandidateSpec(
            name="uncertainty_u80_r15_b00",
            family="uncertainty_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.15,
            buffer_ratio=0.00,
            uncertainty_bound="upper_80",
            description="Plans on calibrated 80% upper forecast bound with 15% reserve.",
        ),
        CandidateSpec(
            name="uncertainty_u80_r20_b00",
            family="uncertainty_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.20,
            buffer_ratio=0.00,
            uncertainty_bound="upper_80",
            description="Plans on calibrated 80% upper forecast bound with 20% reserve.",
        ),
        CandidateSpec(
            name="uncertainty_u95_r15_b00",
            family="uncertainty_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=0.15,
            buffer_ratio=0.00,
            uncertainty_bound="upper_95",
            description="Plans on calibrated 95% upper forecast bound with 15% reserve.",
        ),
    )


def _resolve_planning_demand(
    forecast_input: ForecastInput,
    spec: CandidateSpec,
) -> tuple[tuple[float, ...], str, bool, str]:
    """Select planning demand series with safe fallback if intervals are unavailable."""
    if spec.uncertainty_bound is None:
        return forecast_input.point_forecasts, "point_forecast", False, ""
    if spec.uncertainty_bound == "upper_80":
        if forecast_input.upper_80 is not None:
            return forecast_input.upper_80, "upper_80_conformal", False, forecast_input.interval_80_reason
        return (
            forecast_input.point_forecasts,
            "point_forecast_fallback",
            True,
            forecast_input.interval_80_reason or "upper_80 unavailable",
        )
    if spec.uncertainty_bound == "upper_95":
        u95 = forecast_input.upper_95_series()
        if u95 is not None:
            return u95, "upper_95_conformal", False, forecast_input.interval_95_reason
        return (
            forecast_input.point_forecasts,
            "point_forecast_fallback",
            True,
            forecast_input.interval_95_reason or "upper_95 unavailable",
        )
    raise ValueError(f"Unsupported uncertainty_bound: {spec.uncertainty_bound!r}.")


def evaluate_constraints(
    metrics: dict[str, float],
    capacity_limited_days: int,
    constraints: OperationalConstraints,
) -> tuple[bool, list[str], dict[str, float]]:
    """Evaluate hard service and capacity constraints without silent relaxation."""
    failed: list[str] = []
    violations: dict[str, float] = {}

    sat = metrics["demand_satisfaction_pct"]
    if sat + 1e-9 < constraints.min_demand_satisfaction_pct:
        failed.append("min_demand_satisfaction_pct")
        violations["demand_satisfaction_deficit_pct"] = round(
            constraints.min_demand_satisfaction_pct - sat, 6
        )

    unmet = metrics["unmet_demand_liters"]
    if unmet > constraints.max_unmet_demand_liters + MASS_BALANCE_TOL:
        failed.append("max_unmet_demand_liters")
        violations["unmet_demand_excess_liters"] = round(
            unmet - constraints.max_unmet_demand_liters, 4
        )

    below = int(metrics["days_below_reserve"])
    if below > constraints.max_days_below_reserve:
        failed.append("max_days_below_reserve")
        violations["reserve_breach_days_excess"] = float(below - constraints.max_days_below_reserve)

    if constraints.require_pump_capacity_feasible and capacity_limited_days > 0:
        failed.append("pump_capacity_feasible")
        violations["capacity_limited_days"] = float(capacity_limited_days)

    return (len(failed) == 0), failed, violations


def _resolve_robustness_demand(
    forecast_input: ForecastInput,
    rob_constraints: RobustnessConstraints,
) -> tuple[tuple[float, ...], str, bool, str]:
    """Select forecast-origin robustness demand scenario with safe degraded fallback."""
    scen = rob_constraints.uncertainty_scenario
    pct_label = int(round(rob_constraints.fallback_stress_error_ratio * 100))
    if scen == "upper_80":
        if forecast_input.upper_80 is not None:
            return (
                forecast_input.upper_80,
                "upper_80_conformal",
                False,
                forecast_input.interval_80_reason,
            )
        return (
            tuple(p * (1.0 + rob_constraints.fallback_stress_error_ratio) for p in forecast_input.point_forecasts),
            f"degraded_stress_plus_{pct_label}pct",
            True,
            f"DEGRADED_ROBUSTNESS_EVALUATION: {forecast_input.interval_80_reason} Falling back to +{pct_label}% point-forecast stress.",
        )
    if scen == "upper_95":
        u95 = forecast_input.upper_95_series()
        if u95 is not None:
            return (
                u95,
                "upper_95_conformal",
                False,
                forecast_input.interval_95_reason,
            )
        return (
            tuple(p * (1.0 + rob_constraints.fallback_stress_error_ratio) for p in forecast_input.point_forecasts),
            f"degraded_stress_plus_{pct_label}pct",
            True,
            f"DEGRADED_ROBUSTNESS_EVALUATION: {forecast_input.interval_95_reason} Falling back to +{pct_label}% point-forecast stress.",
        )
    return (
        tuple(p * (1.0 + rob_constraints.fallback_stress_error_ratio) for p in forecast_input.point_forecasts),
        f"synthetic_stress_plus_{pct_label}pct",
        True,
        f"DEGRADED_ROBUSTNESS_EVALUATION: Explicit synthetic +{pct_label}% stress scenario (not a calibrated probability bound).",
    )


def evaluate_robustness_constraints(
    rob_metrics: dict[str, float],
    rob_constraints: RobustnessConstraints,
) -> tuple[bool, list[str], dict[str, float]]:
    """Evaluate hard robustness constraints independently from forecast-basis constraints."""
    failed: list[str] = []
    violations: dict[str, float] = {}

    sat = rob_metrics["demand_satisfaction_pct"]
    if sat + 1e-9 < rob_constraints.min_demand_satisfaction_pct:
        failed.append("robust_min_demand_satisfaction_pct")
        violations["robust_satisfaction_deficit_pct"] = round(
            rob_constraints.min_demand_satisfaction_pct - sat, 6
        )

    unmet = rob_metrics["unmet_demand_liters"]
    if unmet > rob_constraints.max_unmet_demand_liters + MASS_BALANCE_TOL:
        failed.append("robust_max_unmet_demand_liters")
        violations["robust_unmet_demand_excess_liters"] = round(
            unmet - rob_constraints.max_unmet_demand_liters, 4
        )

    below = int(rob_metrics["days_below_reserve"])
    if below > rob_constraints.max_days_below_reserve:
        failed.append("robust_max_days_below_reserve")
        violations["robust_reserve_breach_days_excess"] = float(
            below - rob_constraints.max_days_below_reserve
        )

    if rob_constraints.max_overflow_liters is not None:
        ov = rob_metrics["overflow_liters"]
        if ov > rob_constraints.max_overflow_liters + MASS_BALANCE_TOL:
            failed.append("robust_max_overflow_liters")
            violations["robust_overflow_excess_liters"] = round(
                ov - rob_constraints.max_overflow_liters, 4
            )

    return (len(failed) == 0), failed, violations


def _feasibility_label(is_fc: bool, is_rob: bool) -> str:
    if is_fc and is_rob:
        return "BOTH_FEASIBLE"
    if is_fc and not is_rob:
        return "FORECAST_ONLY_FEASIBLE"
    if not is_fc and is_rob:
        return "ROBUST_ONLY_FEASIBLE"
    return "BOTH_INFEASIBLE"


def normalize_and_score_robust_feasible(
    candidates: list[dict[str, Any]],
    weights: ObjectiveWeights,
) -> dict[str, Any]:
    """Min-max normalize robustness objectives strictly across ROBUST-FEASIBLE candidates."""
    weights.validate()
    eligible = [c for c in candidates if c.get("is_robust_feasible")]
    w_dict = weights.as_dict()
    w_sum = sum(w_dict.values())

    norm_bounds: dict[str, dict[str, float]] = {}
    if not eligible:
        for c in candidates:
            c["robust_normalized_objectives"] = None
            c["robust_weighted_score"] = None
        return {
            "method": "min_max_across_robust_feasible_candidates_lower_is_better",
            "formula": "J_robust = sum(w_k * norm_k) / sum(w_k) using forecast-origin robustness objectives",
            "weights": w_dict,
            "bounds": norm_bounds,
        }

    for k in OBJECTIVE_KEYS:
        vals = [float(c["robust_objectives"][k]) for c in eligible]
        norm_bounds[k] = {"min": min(vals), "max": max(vals)}

    for c in candidates:
        if not c.get("is_robust_feasible"):
            c["robust_normalized_objectives"] = None
            c["robust_weighted_score"] = None
            continue
        norm_obj: dict[str, float] = {}
        j_num = 0.0
        for k in OBJECTIVE_KEYS:
            lo = norm_bounds[k]["min"]
            hi = norm_bounds[k]["max"]
            x = float(c["robust_objectives"][k])
            nv = 0.0 if abs(hi - lo) <= 1e-12 else (x - lo) / (hi - lo)
            norm_obj[k] = nv
            j_num += w_dict[k] * nv
        c["robust_normalized_objectives"] = {k: round(v, 6) for k, v in norm_obj.items()}
        c["robust_weighted_score"] = round(j_num / w_sum, 6)

    return {
        "method": "min_max_across_robust_feasible_candidates_lower_is_better",
        "formula": "J_robust = sum(w_k * norm_k) / sum(w_k) using forecast-origin robustness objectives",
        "weights": w_dict,
        "bounds": {k: {"min": round(v["min"], 4), "max": round(v["max"], 4)} for k, v in norm_bounds.items()},
    }


def compute_robustness_pareto_front(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify non-dominated ROBUST-FEASIBLE scenarios on forecast-origin robustness objectives."""
    eligible = [c for c in candidates if c.get("is_robust_feasible")]
    ineligible_names = [c["name"] for c in candidates if not c.get("is_robust_feasible")]

    def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        ao = a["robust_objectives"]
        bo = b["robust_objectives"]
        no_worse = all(ao[k] <= bo[k] + 1e-9 for k in OBJECTIVE_KEYS)
        strictly_better = any(ao[k] + 1e-9 < bo[k] for k in OBJECTIVE_KEYS)
        return no_worse and strictly_better

    pareto_names: list[str] = []
    dominated_names: list[str] = []

    for c in candidates:
        c["is_robust_pareto_optimal"] = False
        c["robust_dominated_by"] = []

    for c in eligible:
        dom_by = [o["name"] for o in eligible if o["name"] != c["name"] and _dominates(o, c)]
        if dom_by:
            c["robust_dominated_by"] = sorted(dom_by)
            dominated_names.append(c["name"])
        else:
            c["is_robust_pareto_optimal"] = True
            pareto_names.append(c["name"])

    sig_groups: dict[tuple[float, ...], list[str]] = {}
    for c in eligible:
        if c["is_robust_pareto_optimal"]:
            sig = tuple(round(float(c["robust_objectives"][k]), 6) for k in OBJECTIVE_KEYS)
            sig_groups.setdefault(sig, []).append(c["name"])
    ties = [sorted(names) for names in sig_groups.values() if len(names) > 1]

    return {
        "basis": "forecast_origin_uncertainty_scenario_ONLY (no future actual demand used)",
        "tie_policy": "Identical robustness objective vectors do not dominate each other; both stay on the front.",
        "objectives_minimized": list(OBJECTIVE_KEYS),
        "robust_feasible_count": len(eligible),
        "robust_infeasible_count": len(ineligible_names),
        "robust_pareto_optimal_scenarios": sorted(pareto_names),
        "robust_dominated_scenarios": sorted(dominated_names),
        "robust_infeasible_scenarios": sorted(ineligible_names),
        "robust_pareto_ties": ties,
    }


def normalize_and_score_feasible(
    candidates: list[dict[str, Any]],
    weights: ObjectiveWeights,
) -> dict[str, Any]:
    """Min-max normalize objectives across FEASIBLE candidates only and compute weighted score J.

    When max == min for an objective, its normalized value is 0.0 (zero spread).
    Infeasible candidates always receive ``weighted_score = None`` so scores never
    conceal constraint violations.
    """
    weights.validate()
    feasible = [c for c in candidates if c["is_feasible"]]
    w_dict = weights.as_dict()
    w_sum = sum(w_dict.values())

    norm_bounds: dict[str, dict[str, float]] = {}
    if not feasible:
        for c in candidates:
            c["normalized_objectives"] = None
            c["weighted_score"] = None
        return {
            "method": "min_max_across_feasible_candidates_lower_is_better",
            "formula": "J = sum(w_k * norm_k) / sum(w_k); norm_k = (x_k - min_k) / (max_k - min_k) or 0 if max_k == min_k",
            "weights": w_dict,
            "bounds": norm_bounds,
        }

    for k in OBJECTIVE_KEYS:
        vals = [float(c["objectives"][k]) for c in feasible]
        norm_bounds[k] = {"min": min(vals), "max": max(vals)}

    for c in candidates:
        if not c["is_feasible"]:
            c["normalized_objectives"] = None
            c["weighted_score"] = None
            continue
        norm_obj: dict[str, float] = {}
        j_num = 0.0
        for k in OBJECTIVE_KEYS:
            lo = norm_bounds[k]["min"]
            hi = norm_bounds[k]["max"]
            x = float(c["objectives"][k])
            nv = 0.0 if abs(hi - lo) <= 1e-12 else (x - lo) / (hi - lo)
            norm_obj[k] = nv
            j_num += w_dict[k] * nv
        c["normalized_objectives"] = {k: round(v, 6) for k, v in norm_obj.items()}
        c["weighted_score"] = round(j_num / w_sum, 6)

    return {
        "method": "min_max_across_feasible_candidates_lower_is_better",
        "formula": "J = sum(w_k * norm_k) / sum(w_k); norm_k = (x_k - min_k) / (max_k - min_k) or 0 if max_k == min_k",
        "weights": w_dict,
        "bounds": {k: {"min": round(v["min"], 4), "max": round(v["max"], 4)} for k, v in norm_bounds.items()},
    }


def compute_pareto_front(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Identify non-dominated feasible operational scenarios (all objectives minimized).

    Tie rule:
        Two feasible scenarios with identical objective vectors do NOT dominate
        each other; both remain on the Pareto front and are recorded in ``pareto_ties``.
    """
    feasible = [c for c in candidates if c["is_feasible"]]
    infeasible_names = [c["name"] for c in candidates if not c["is_feasible"]]

    def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        a_obj = a["objectives"]
        b_obj = b["objectives"]
        no_worse = all(a_obj[k] <= b_obj[k] + 1e-9 for k in OBJECTIVE_KEYS)
        strictly_better = any(a_obj[k] + 1e-9 < b_obj[k] for k in OBJECTIVE_KEYS)
        return no_worse and strictly_better

    pareto_names: list[str] = []
    dominated_names: list[str] = []

    for c in candidates:
        c["is_pareto_optimal"] = False
        c["dominated_by"] = []

    for c in feasible:
        dom_by = [o["name"] for o in feasible if o["name"] != c["name"] and _dominates(o, c)]
        if dom_by:
            c["dominated_by"] = sorted(dom_by)
            dominated_names.append(c["name"])
        else:
            c["is_pareto_optimal"] = True
            pareto_names.append(c["name"])

    # Detect exact objective ties among Pareto members
    sig_groups: dict[tuple[float, ...], list[str]] = {}
    for c in feasible:
        if c["is_pareto_optimal"]:
            sig = tuple(round(float(c["objectives"][k]), 6) for k in OBJECTIVE_KEYS)
            sig_groups.setdefault(sig, []).append(c["name"])
    ties = [sorted(names) for names in sig_groups.values() if len(names) > 1]

    return {
        "tie_policy": "Identical objective vectors do not dominate each other; both stay on the Pareto front.",
        "objectives_minimized": list(OBJECTIVE_KEYS),
        "feasible_count": len(feasible),
        "infeasible_count": len(infeasible_names),
        "pareto_optimal_scenarios": sorted(pareto_names),
        "dominated_scenarios": sorted(dominated_names),
        "infeasible_scenarios": sorted(infeasible_names),
        "pareto_ties": ties,
    }


def generate_recommendations(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select explainable recommendations strictly from eligible operational candidates.

    Retains all four existing forecast-basis recommendations AND adds
    ``best_robust_feasible_balanced`` selected strictly from robustness-feasible
    candidates. Never uses post-hoc actual-demand replay to pick scenarios.
    """
    feasible = [c for c in candidates if c["is_feasible"]]
    robust_feasible = [c for c in candidates if c.get("is_robust_feasible")]

    def _pick_robust() -> tuple[str, dict[str, Any] | None]:
        if not robust_feasible:
            return NO_ROBUST_FEASIBLE_STATUS, None
        rpool = [c for c in robust_feasible if c.get("is_robust_pareto_optimal")] or robust_feasible
        chosen = min(rpool, key=lambda c: (c["robust_weighted_score"] or 0.0, c["name"]))
        return (
            "ROBUST_RECOMMENDATION_AVAILABLE",
            {
                "category": "best_robust_feasible_balanced",
                "scenario_name": chosen["name"],
                "family": chosen["family"],
                "parameters": chosen["parameters"],
                "robustness_scenario_basis": chosen.get("robustness_scenario_basis"),
                "robustness_evaluation_degraded": chosen.get("robustness_evaluation_degraded"),
                "forecast_basis_objectives": chosen["objectives"],
                "robustness_objectives": chosen["robust_objectives"],
                "robust_weighted_score": chosen["robust_weighted_score"],
                "is_robust_pareto_optimal": chosen["is_robust_pareto_optimal"],
                "is_forecast_feasible": chosen["is_feasible"],
                "is_robust_feasible": chosen["is_robust_feasible"],
                "feasibility_classification": chosen["feasibility_classification"],
                "constraint_status": "ROBUST_FEASIBLE",
                "selection_reason": (
                    "Lowest normalized weighted robustness objective J_robust among candidates "
                    "satisfying all forecast-origin robustness constraints (no future actual demand used)."
                ),
                "rejected_leaner_candidates_note": (
                    "Point-forecast candidates with lower energy were rejected if they violated "
                    "robustness constraints under the forecast-origin uncertainty scenario."
                ),
                "tradeoffs_and_limitations": (
                    "Trades higher planned energy and overflow for stronger reserve and service protection "
                    "against forecast error. Nominal interval coverage is not a real-world guarantee."
                ),
                "post_hoc_realized_audit_only": chosen.get("post_hoc_realized"),
                "is_globally_optimal": False,
            },
        )

    rob_status, rob_rec = _pick_robust()

    if not feasible:
        return {
            "status": NO_FEASIBLE_STATUS,
            "reason": (
                "No operational candidate satisfied all configured hard constraints. "
                "Constraints were NOT silently relaxed."
            ),
            "best_feasible_low_cost": None,
            "best_feasible_low_energy": None,
            "best_feasible_low_emission": None,
            "best_balanced_weighted": None,
            "robust_recommendation_status": rob_status,
            "best_robust_feasible_balanced": rob_rec,
        }

    # Prefer Pareto-optimal feasible members; deterministic tie-break by weighted score then name
    pool = [c for c in feasible if c.get("is_pareto_optimal")] or feasible

    def _pick(key_fn, label: str, reason: str, tradeoff: str) -> dict[str, Any]:
        chosen = min(pool, key=lambda c: (key_fn(c), c["weighted_score"] or 0.0, c["name"]))
        return {
            "category": label,
            "scenario_name": chosen["name"],
            "family": chosen["family"],
            "parameters": chosen["parameters"],
            "forecast_basis_objectives": chosen["objectives"],
            "weighted_score": chosen["weighted_score"],
            "is_pareto_optimal": chosen["is_pareto_optimal"],
            "is_robust_feasible": chosen.get("is_robust_feasible"),
            "feasibility_classification": chosen.get("feasibility_classification"),
            "constraint_status": "FEASIBLE",
            "selection_reason": reason,
            "tradeoffs_and_limitations": tradeoff,
            "post_hoc_realized_audit_only": chosen.get("post_hoc_realized"),
            "is_globally_optimal": False,
        }

    return {
        "status": "RECOMMENDATIONS_AVAILABLE",
        "selection_basis": "Forecast-basis feasibility, Pareto dominance, and configured normalized weights ONLY (no future actual demand used).",
        "best_feasible_low_cost": _pick(
            lambda c: c["objectives"]["electricity_cost_inr"],
            "best_feasible_low_cost",
            "Lowest forecast-basis electricity cost (INR) among feasible Pareto candidates.",
            "Lower cost/pumping leaves less headroom against positive forecast errors; inspect robustness status and post-hoc replay.",
        ),
        "best_feasible_low_energy": _pick(
            lambda c: c["objectives"]["energy_kwh"],
            "best_feasible_low_energy",
            "Lowest forecast-basis energy consumption (kWh) among feasible Pareto candidates.",
            "Minimum energy schedule is a deterministic grid-search choice, not globally optimal; may fail robustness checks.",
        ),
        "best_feasible_low_emission": _pick(
            lambda c: c["objectives"]["co2_kg"],
            "best_feasible_low_emission",
            "Lowest forecast-basis operational emissions (kg CO2) among feasible Pareto candidates.",
            "With a constant grid emission factor, tracks energy consumption linearly.",
        ),
        "best_balanced_weighted": _pick(
            lambda c: c["weighted_score"],
            "best_balanced_weighted",
            "Lowest normalized weighted objective J across configured weights among feasible Pareto candidates.",
            "Dependent on chosen objective weights and min-max bounds across the candidate grid.",
        ),
        "robust_recommendation_status": rob_status,
        "best_robust_feasible_balanced": rob_rec,
    }


def _evaluate_candidate(
    spec: CandidateSpec,
    forecast_input: ForecastInput,
    tank_capacity_liters: float,
    initial_storage_liters: float,
    base_pump_config: PumpScheduleConfig,
    constraints: OperationalConstraints,
    actual_demand: Sequence[float] | None = None,
    robustness_constraints: RobustnessConstraints | None = None,
) -> tuple[dict[str, Any], PumpScheduleResult]:
    """Generate operational schedule from forecast/interval ONLY, then evaluate robustness & optional post-hoc."""
    r_cfg = robustness_constraints or RobustnessConstraints()
    planning_dem, planning_basis, degraded, fallback_reason = _resolve_planning_demand(
        forecast_input, spec
    )
    min_res = round(tank_capacity_liters * spec.min_reserve_ratio, 2)
    eff_init = max(initial_storage_liters, min_res) if constraints.enforce_reserve_floor_in_tank else initial_storage_liters
    eff_init = min(eff_init, tank_capacity_liters)

    pump_cfg = PumpScheduleConfig(
        pumps=base_pump_config.pumps,
        time_windows=base_pump_config.time_windows,
        grid_co2_kg_per_kwh=base_pump_config.grid_co2_kg_per_kwh,
        fixed_baseline_hours_per_day=base_pump_config.fixed_baseline_hours_per_day,
        max_total_station_hours_per_day=base_pump_config.max_total_station_hours_per_day,
        target_reserve_buffer_ratio=spec.buffer_ratio,
    )
    tcfg = TankConfig(
        tank_capacity_liters=tank_capacity_liters,
        initial_storage_liters=eff_init,
        min_reserve_liters=min_res,
        daily_inflow_liters=0.0,
        demand_source=f"{forecast_input.provenance}:{planning_basis}",
        simulation_days=forecast_input.n_days,
        enforce_reserve_floor=constraints.enforce_reserve_floor_in_tank,
        zone_id=forecast_input.zone_id,
    )

    sched = schedule_pumps(
        tank_config=tcfg,
        pump_config=pump_cfg,
        planning_demand=planning_dem,
        strategy=spec.strategy,
        data_mode=SimulationMode.FORECAST_DRIVEN,
        dates=forecast_input.dates,
    )

    # Evaluate forecast-basis balance against the COMMON point forecast series for fair comparison
    planned_inflows = tuple(r.pumped_liters for r in sched.daily_records)
    fc_eval = simulate_tank_balance(
        TankConfig(
            tank_capacity_liters=tank_capacity_liters,
            initial_storage_liters=eff_init,
            min_reserve_liters=min_res,
            daily_inflow_liters=planned_inflows,
            demand_source=f"{forecast_input.provenance}:common_point_forecast_eval",
            simulation_days=forecast_input.n_days,
            enforce_reserve_floor=constraints.enforce_reserve_floor_in_tank,
            zone_id=forecast_input.zone_id,
        ),
        demand=forecast_input.point_forecasts,
        mode=SimulationMode.FORECAST_DRIVEN,
        dates=forecast_input.dates,
    )

    fcs = fc_eval.summary
    ss = sched.summary
    fc_sat = (
        (fcs.total_delivered_liters / fcs.total_demand_liters * 100.0)
        if fcs.total_demand_liters > 0.0
        else 100.0
    )

    objectives = {
        "energy_kwh": ss.total_energy_kwh,
        "electricity_cost_inr": ss.total_electricity_cost_inr,
        "co2_kg": ss.total_co2_kg,
        "unmet_demand_liters": fcs.total_shortage_liters,
        "overflow_liters": fcs.total_overflow_liters,
        "days_below_reserve": float(fcs.days_below_reserve),
        "runtime_hours": ss.total_runtime_hours,
        "demand_satisfaction_pct": fc_sat,
    }

    is_feas, failed, violations = evaluate_constraints(
        objectives, ss.capacity_limited_days, constraints
    )

    # Forecast-origin robustness evaluation (ZERO future actual demand used)
    rob_dem, rob_basis, rob_degraded, rob_note = _resolve_robustness_demand(forecast_input, r_cfg)
    rob_eval = simulate_tank_balance(
        TankConfig(
            tank_capacity_liters=tank_capacity_liters,
            initial_storage_liters=eff_init,
            min_reserve_liters=min_res,
            daily_inflow_liters=planned_inflows,
            demand_source=f"{forecast_input.provenance}:robustness_{rob_basis}",
            simulation_days=forecast_input.n_days,
            enforce_reserve_floor=constraints.enforce_reserve_floor_in_tank,
            zone_id=forecast_input.zone_id,
        ),
        demand=rob_dem,
        mode=SimulationMode.FORECAST_DRIVEN,
        dates=forecast_input.dates,
    )
    rbs = rob_eval.summary
    rob_sat = (
        (rbs.total_delivered_liters / rbs.total_demand_liters * 100.0)
        if rbs.total_demand_liters > 0.0
        else 100.0
    )
    rob_objectives = {
        "energy_kwh": ss.total_energy_kwh,
        "electricity_cost_inr": ss.total_electricity_cost_inr,
        "co2_kg": ss.total_co2_kg,
        "unmet_demand_liters": rbs.total_shortage_liters,
        "overflow_liters": rbs.total_overflow_liters,
        "days_below_reserve": float(rbs.days_below_reserve),
        "demand_satisfaction_pct": rob_sat,
    }
    is_rob_feas, rob_failed, rob_violations = evaluate_robustness_constraints(rob_objectives, r_cfg)

    post_hoc: dict[str, Any] | None = None
    if actual_demand is not None:
        post_hoc = replay_schedule_on_actual_demand(
            sched,
            tank_capacity_liters=tank_capacity_liters,
            initial_storage_liters=eff_init,
            min_reserve_liters=min_res,
            actual_demand=actual_demand,
            enforce_reserve_floor=constraints.enforce_reserve_floor_in_tank,
            dates=forecast_input.dates,
            demand_source=f"{forecast_input.zone_id}:post_hoc_actual_demand",
        )

    entry = {
        "name": spec.name,
        "family": spec.family,
        "description": spec.description,
        "parameters": {
            "strategy": spec.strategy.value,
            "min_reserve_ratio": spec.min_reserve_ratio,
            "min_reserve_liters": min_res,
            "buffer_ratio": spec.buffer_ratio,
            "uncertainty_bound": spec.uncertainty_bound,
            "initial_storage_liters": eff_init,
        },
        "planning_demand_basis": planning_basis,
        "uncertainty_degraded_fallback": degraded,
        "uncertainty_note": fallback_reason,
        "forecast_basis_metrics": {
            "total_forecast_demand_liters": fcs.total_demand_liters,
            "total_pumped_liters": ss.total_pumped_liters,
            "total_delivered_liters": fcs.total_delivered_liters,
            "total_overflow_liters": fcs.total_overflow_liters,
            "total_shortage_liters": fcs.total_shortage_liters,
            "days_below_reserve": fcs.days_below_reserve,
            "capacity_limited_days": ss.capacity_limited_days,
            "runtime_hours": ss.total_runtime_hours,
            "energy_kwh": ss.total_energy_kwh,
            "electricity_cost_inr": ss.total_electricity_cost_inr,
            "co2_kg": ss.total_co2_kg,
            "demand_satisfaction_pct": fc_sat,
            "demand_satisfaction_display": format_demand_satisfaction(
                fc_sat, fcs.total_shortage_liters
            ),
        },
        "objectives": objectives,
        "is_feasible": is_feas,
        "failed_constraints": failed,
        "constraint_violations": violations,
        "infeasibility_reason": "; ".join(failed) if failed else "",
        "robustness_scenario_basis": rob_basis,
        "robustness_evaluation_degraded": rob_degraded,
        "robustness_note": rob_note,
        "robustness_metrics": {
            "total_robust_demand_liters": rbs.total_demand_liters,
            "total_delivered_liters": rbs.total_delivered_liters,
            "total_overflow_liters": rbs.total_overflow_liters,
            "total_shortage_liters": rbs.total_shortage_liters,
            "days_below_reserve": rbs.days_below_reserve,
            "demand_satisfaction_pct": rob_sat,
            "demand_satisfaction_display": format_demand_satisfaction(
                rob_sat, rbs.total_shortage_liters
            ),
            "schedule_energy_kwh": ss.total_energy_kwh,
            "schedule_electricity_cost_inr": ss.total_electricity_cost_inr,
            "schedule_co2_kg": ss.total_co2_kg,
        },
        "robust_objectives": rob_objectives,
        "is_robust_feasible": is_rob_feas,
        "robust_failed_constraints": rob_failed,
        "robust_constraint_violations": rob_violations,
        "robust_infeasibility_reason": "; ".join(rob_failed) if rob_failed else "",
        "is_combined_feasible": is_feas and is_rob_feas,
        "feasibility_classification": _feasibility_label(is_feas, is_rob_feas),
        "post_hoc_realized": post_hoc,
    }
    return entry, sched


def run_zone_integrated_evaluation(
    forecast_input: ForecastInput,
    tank_capacity_liters: float,
    initial_storage_liters: float,
    base_pump_config: PumpScheduleConfig,
    candidates: Sequence[CandidateSpec] | None = None,
    weights: ObjectiveWeights | None = None,
    constraints: OperationalConstraints | None = None,
    actual_demand: Sequence[float] | None = None,
    robustness_constraints: RobustnessConstraints | None = None,
) -> dict[str, Any]:
    """Run integrated multi-objective scenario evaluation for one zone."""
    w = weights or ObjectiveWeights()
    c_cfg = constraints or OperationalConstraints()
    r_cfg = robustness_constraints or RobustnessConstraints()
    w.validate()
    c_cfg.validate()
    r_cfg.validate()
    grid = tuple(candidates) if candidates is not None else build_default_candidate_grid()

    results: list[dict[str, Any]] = []
    for spec in grid:
        entry, _ = _evaluate_candidate(
            spec=spec,
            forecast_input=forecast_input,
            tank_capacity_liters=tank_capacity_liters,
            initial_storage_liters=initial_storage_liters,
            base_pump_config=base_pump_config,
            constraints=c_cfg,
            actual_demand=actual_demand,
            robustness_constraints=r_cfg,
        )
        results.append(entry)

    # Separate non-operational oracle benchmark (NEVER enters Pareto/recommendations)
    oracle_block: dict[str, Any] | None = None
    if actual_demand is not None:
        ref_res = round(tank_capacity_liters * DEFAULT_OPERATIONS["min_tank_reserve_ratio"], 2)
        oracle_sched = schedule_pumps(
            TankConfig(
                tank_capacity_liters=tank_capacity_liters,
                initial_storage_liters=initial_storage_liters,
                min_reserve_liters=ref_res,
                daily_inflow_liters=0.0,
                demand_source=f"{forecast_input.zone_id}:ORACLE_BENCHMARK_ONLY",
                simulation_days=forecast_input.n_days,
                enforce_reserve_floor=c_cfg.enforce_reserve_floor_in_tank,
                zone_id=forecast_input.zone_id,
            ),
            PumpScheduleConfig(
                pumps=base_pump_config.pumps,
                time_windows=base_pump_config.time_windows,
                grid_co2_kg_per_kwh=base_pump_config.grid_co2_kg_per_kwh,
                fixed_baseline_hours_per_day=base_pump_config.fixed_baseline_hours_per_day,
                max_total_station_hours_per_day=base_pump_config.max_total_station_hours_per_day,
                target_reserve_buffer_ratio=0.0,
            ),
            planning_demand=actual_demand,
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            data_mode=SimulationMode.ORACLE_ACTUAL,
            dates=forecast_input.dates,
        )
        oracle_block = {
            "label": "ORACLE_BENCHMARK_ONLY — Non-operational theoretical reference using actual future demand.",
            "summary": asdict(oracle_sched.summary),
        }

    norm_info = normalize_and_score_feasible(results, w)
    pareto_info = compute_pareto_front(results)
    rob_norm_info = normalize_and_score_robust_feasible(results, w)
    rob_pareto_info = compute_robustness_pareto_front(results)
    recs = generate_recommendations(results)

    return {
        "zone_id": forecast_input.zone_id,
        "date_range": [forecast_input.dates[0], forecast_input.dates[-1]],
        "n_days": forecast_input.n_days,
        "forecast_provenance": forecast_input.provenance,
        "uncertainty_availability": {
            "interval_80_status": forecast_input.interval_80_status,
            "interval_80_note": forecast_input.interval_80_reason,
            "interval_95_status": forecast_input.interval_95_status,
            "interval_95_note": forecast_input.interval_95_reason,
        },
        "robustness_constraints": asdict(r_cfg),
        "normalization": norm_info,
        "pareto_analysis": pareto_info,
        "robustness_normalization": rob_norm_info,
        "robustness_pareto_analysis": rob_pareto_info,
        "recommendations": recs,
        "candidates": results,
        "oracle_benchmark": oracle_block,
    }


def run_sensitivity_and_stress_analysis(
    forecast_input: ForecastInput,
    base_tank_capacity_liters: float,
    base_initial_ratio: float,
    base_pump_config: PumpScheduleConfig,
    base_reserve_ratio: float = 0.15,
    base_buffer_ratio: float = 0.10,
    capacity_multipliers: Sequence[float] = (0.75, 1.00, 1.25, 1.50),
    reserve_ratios: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.30),
    pump_capacity_multipliers: Sequence[float] = (0.60, 0.80, 1.00, 1.25),
    tariff_multipliers: Sequence[float] = (0.80, 1.00, 1.20, 1.50),
    buffer_ratios: Sequence[float] = (0.00, 0.05, 0.10, 0.20, 0.30),
    forecast_error_multipliers: Sequence[float] = (-0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15),
    constraints: OperationalConstraints | None = None,
) -> dict[str, Any]:
    """Deterministic OAT sensitivity sweep + synthetic forecast-error stress test."""
    c_cfg = constraints or OperationalConstraints()
    c_cfg.validate()

    def _run_one(
        cap: float,
        res_r: float,
        buf_r: float,
        p_cfg: PumpScheduleConfig,
        eval_demand_override: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        spec = CandidateSpec(
            name="sensitivity_point",
            family="reserve_aware",
            strategy=ScheduleStrategy.DEMAND_RESPONSIVE_HEURISTIC,
            min_reserve_ratio=res_r,
            buffer_ratio=buf_r,
        )
        init_s = round(cap * base_initial_ratio, 2)
        entry, sched = _evaluate_candidate(
            spec, forecast_input, cap, init_s, p_cfg, c_cfg, actual_demand=None
        )
        out = {
            "energy_kwh": entry["forecast_basis_metrics"]["energy_kwh"],
            "electricity_cost_inr": entry["forecast_basis_metrics"]["electricity_cost_inr"],
            "co2_kg": entry["forecast_basis_metrics"]["co2_kg"],
            "shortage_liters": entry["forecast_basis_metrics"]["total_shortage_liters"],
            "overflow_liters": entry["forecast_basis_metrics"]["total_overflow_liters"],
            "days_below_reserve": entry["forecast_basis_metrics"]["days_below_reserve"],
            "is_feasible": entry["is_feasible"],
            "failed_constraints": entry["failed_constraints"],
        }
        if eval_demand_override is not None:
            min_res = round(cap * res_r, 2)
            eff_init = max(init_s, min_res) if c_cfg.enforce_reserve_floor_in_tank else init_s
            stress_rep = replay_schedule_on_actual_demand(
                sched,
                tank_capacity_liters=cap,
                initial_storage_liters=eff_init,
                min_reserve_liters=min_res,
                actual_demand=eval_demand_override,
                enforce_reserve_floor=c_cfg.enforce_reserve_floor_in_tank,
                dates=forecast_input.dates,
                demand_source="SYNTHETIC_FORECAST_ERROR_STRESS_TEST",
            )
            out["stress_shortage_liters"] = stress_rep["realized_shortage_liters"]
            out["stress_overflow_liters"] = stress_rep["realized_overflow_liters"]
            out["stress_days_below_reserve"] = stress_rep["realized_days_below_reserve"]
            out["stress_satisfaction_display"] = stress_rep["realized_demand_satisfaction_display"]
            out["stress_is_feasible"] = stress_rep["is_feasible_realized"]
        return out

    cap_sweep = [
        {"multiplier": m, "tank_capacity_liters": round(base_tank_capacity_liters * m, 2), **_run_one(base_tank_capacity_liters * m, base_reserve_ratio, base_buffer_ratio, base_pump_config)}
        for m in capacity_multipliers
    ]
    res_sweep = [
        {"min_reserve_ratio": r, **_run_one(base_tank_capacity_liters, r, base_buffer_ratio, base_pump_config)}
        for r in reserve_ratios
    ]
    pump_sweep = []
    for m in pump_capacity_multipliers:
        scaled_pumps = tuple(
            PumpUnit(
                pump_id=p.pump_id,
                capacity_lph=p.capacity_lph * m,
                max_hours_per_day=p.max_hours_per_day,
                power_method=p.power_method,
                total_dynamic_head_m=p.total_dynamic_head_m,
                pump_efficiency=p.pump_efficiency,
                rated_electrical_power_kw=(
                    p.rated_electrical_power_kw * m
                    if p.power_method == PowerMethod.RATED_ELECTRICAL and p.rated_electrical_power_kw is not None
                    else None
                ),
            )
            for p in base_pump_config.pumps
        )
        p_cfg = PumpScheduleConfig(
            pumps=scaled_pumps,
            time_windows=base_pump_config.time_windows,
            grid_co2_kg_per_kwh=base_pump_config.grid_co2_kg_per_kwh,
            fixed_baseline_hours_per_day=base_pump_config.fixed_baseline_hours_per_day,
            max_total_station_hours_per_day=base_pump_config.max_total_station_hours_per_day,
        )
        pump_sweep.append({"multiplier": m, **_run_one(base_tank_capacity_liters, base_reserve_ratio, base_buffer_ratio, p_cfg)})

    tariff_sweep = []
    for m in tariff_multipliers:
        from water_intelligence.analytics.pump_optimization import TimeWindow

        scaled_w = tuple(
            TimeWindow(w.name, w.start_hour, w.end_hour, w.tariff_inr_per_kwh * m, w.is_permitted)
            for w in base_pump_config.time_windows
        )
        p_cfg = PumpScheduleConfig(
            pumps=base_pump_config.pumps,
            time_windows=scaled_w,
            grid_co2_kg_per_kwh=base_pump_config.grid_co2_kg_per_kwh,
            fixed_baseline_hours_per_day=base_pump_config.fixed_baseline_hours_per_day,
            max_total_station_hours_per_day=base_pump_config.max_total_station_hours_per_day,
        )
        tariff_sweep.append({"multiplier": m, **_run_one(base_tank_capacity_liters, base_reserve_ratio, base_buffer_ratio, p_cfg)})

    buf_sweep = [
        {"buffer_ratio": b, **_run_one(base_tank_capacity_liters, base_reserve_ratio, b, base_pump_config)}
        for b in buffer_ratios
    ]
    stress_sweep = [
        {
            "forecast_error_pct": round(e * 100.0, 2),
            "label": "SYNTHETIC_STRESS_TEST_NOT_PROBABILISTIC_GUARANTEE",
            **_run_one(
                base_tank_capacity_liters,
                base_reserve_ratio,
                base_buffer_ratio,
                base_pump_config,
                eval_demand_override=tuple(max(0.0, p * (1.0 + e)) for p in forecast_input.point_forecasts),
            ),
        }
        for e in forecast_error_multipliers
    ]

    def _cost_swing(rows: list[dict[str, Any]]) -> float:
        vals = [r["electricity_cost_inr"] for r in rows]
        return round(max(vals) - min(vals), 2)

    return {
        "zone_id": forecast_input.zone_id,
        "disclaimer": (
            "SYNTHETIC STRESS TESTS & OAT SENSITIVITY — Controlled positive/negative deviations "
            "from point forecasts are NOT probabilistic coverage guarantees."
        ),
        "tank_capacity_sensitivity": cap_sweep,
        "min_reserve_sensitivity": res_sweep,
        "pump_capacity_sensitivity": pump_sweep,
        "electricity_tariff_sensitivity": tariff_sweep,
        "forecast_buffer_sensitivity": buf_sweep,
        "forecast_error_stress_test": stress_sweep,
        "cost_swing_summary_inr": {
            "tank_capacity": _cost_swing(cap_sweep),
            "min_reserve": _cost_swing(res_sweep),
            "pump_capacity": _cost_swing(pump_sweep),
            "electricity_tariff": _cost_swing(tariff_sweep),
            "forecast_buffer": _cost_swing(buf_sweep),
        },
    }


def _aggregate_portfolio_candidates(
    zone_evals: dict[str, dict[str, Any]],
    constraints: OperationalConstraints,
    weights: ObjectiveWeights,
    robustness_constraints: RobustnessConstraints | None = None,
) -> dict[str, Any]:
    """Reconcile zone-level candidate metrics into exact portfolio totals and Pareto fronts."""
    r_cfg = robustness_constraints or RobustnessConstraints()
    cand_names = [c["name"] for c in next(iter(zone_evals.values()))["candidates"]]
    portfolio_cands: list[dict[str, Any]] = []

    for cname in cand_names:
        z_entries = [z["candidates"][i] for z in zone_evals.values() for i, c in enumerate(z["candidates"]) if c["name"] == cname]
        ref = z_entries[0]

        tot_fc_dem = sum(e["forecast_basis_metrics"]["total_forecast_demand_liters"] for e in z_entries)
        tot_pump = sum(e["forecast_basis_metrics"]["total_pumped_liters"] for e in z_entries)
        tot_deliv = sum(e["forecast_basis_metrics"]["total_delivered_liters"] for e in z_entries)
        tot_over = sum(e["forecast_basis_metrics"]["total_overflow_liters"] for e in z_entries)
        tot_short = sum(e["forecast_basis_metrics"]["total_shortage_liters"] for e in z_entries)
        tot_below = sum(e["forecast_basis_metrics"]["days_below_reserve"] for e in z_entries)
        tot_cap_lim = sum(e["forecast_basis_metrics"]["capacity_limited_days"] for e in z_entries)
        tot_h = sum(e["forecast_basis_metrics"]["runtime_hours"] for e in z_entries)
        tot_kwh = sum(e["forecast_basis_metrics"]["energy_kwh"] for e in z_entries)
        tot_cost = sum(e["forecast_basis_metrics"]["electricity_cost_inr"] for e in z_entries)
        tot_co2 = sum(e["forecast_basis_metrics"]["co2_kg"] for e in z_entries)
        fc_sat = (tot_deliv / tot_fc_dem * 100.0) if tot_fc_dem > 0.0 else 100.0

        objectives = {
            "energy_kwh": round(tot_kwh, 4),
            "electricity_cost_inr": round(tot_cost, 4),
            "co2_kg": round(tot_co2, 4),
            "unmet_demand_liters": round(tot_short, 4),
            "overflow_liters": round(tot_over, 4),
            "days_below_reserve": float(tot_below),
            "runtime_hours": round(tot_h, 4),
            "demand_satisfaction_pct": fc_sat,
        }
        is_feas, failed, violations = evaluate_constraints(objectives, tot_cap_lim, constraints)

        # Portfolio robustness aggregation (strictly forecast-origin uncertainty scenario)
        rob_dem = sum(e["robustness_metrics"]["total_robust_demand_liters"] for e in z_entries)
        rob_del = sum(e["robustness_metrics"]["total_delivered_liters"] for e in z_entries)
        rob_over = sum(e["robustness_metrics"]["total_overflow_liters"] for e in z_entries)
        rob_short = sum(e["robustness_metrics"]["total_shortage_liters"] for e in z_entries)
        rob_below = sum(e["robustness_metrics"]["days_below_reserve"] for e in z_entries)
        rob_sat = (rob_del / rob_dem * 100.0) if rob_dem > 0.0 else 100.0
        rob_objectives = {
            "energy_kwh": round(tot_kwh, 4),
            "electricity_cost_inr": round(tot_cost, 4),
            "co2_kg": round(tot_co2, 4),
            "unmet_demand_liters": round(rob_short, 4),
            "overflow_liters": round(rob_over, 4),
            "days_below_reserve": float(rob_below),
            "demand_satisfaction_pct": rob_sat,
        }
        is_rob_feas, rob_failed, rob_violations = evaluate_robustness_constraints(rob_objectives, r_cfg)

        ph_entries = [e["post_hoc_realized"] for e in z_entries if e["post_hoc_realized"] is not None]
        port_post_hoc: dict[str, Any] | None = None
        if len(ph_entries) == len(z_entries):
            ph_act = sum(p["total_actual_demand_liters"] for p in ph_entries)
            ph_pump = sum(p["scheduled_pumped_liters"] for p in ph_entries)
            ph_del = sum(p["total_delivered_liters"] for p in ph_entries)
            ph_short = sum(p["realized_shortage_liters"] for p in ph_entries)
            ph_over = sum(p["realized_overflow_liters"] for p in ph_entries)
            ph_below = sum(p["realized_days_below_reserve"] for p in ph_entries)
            ph_kwh = sum(p["schedule_energy_kwh"] for p in ph_entries)
            ph_cost = sum(p["schedule_electricity_cost_inr"] for p in ph_entries)
            ph_co2 = sum(p["schedule_co2_kg"] for p in ph_entries)
            ph_sat = (ph_del / ph_act * 100.0) if ph_act > 0.0 else 100.0
            port_post_hoc = {
                "total_actual_demand_liters": round(ph_act, 4),
                "scheduled_pumped_liters": round(ph_pump, 4),
                "total_delivered_liters": round(ph_del, 4),
                "realized_shortage_liters": round(ph_short, 4),
                "realized_overflow_liters": round(ph_over, 4),
                "realized_days_below_reserve_sum": int(ph_below),
                "schedule_energy_kwh": round(ph_kwh, 4),
                "schedule_electricity_cost_inr": round(ph_cost, 4),
                "schedule_co2_kg": round(ph_co2, 4),
                "realized_demand_satisfaction_pct": ph_sat,
                "realized_demand_satisfaction_display": format_demand_satisfaction(ph_sat, ph_short),
            }

        portfolio_cands.append(
            {
                "name": cname,
                "family": ref["family"],
                "description": ref["description"],
                "parameters": {
                    "strategy": ref["parameters"]["strategy"],
                    "min_reserve_ratio": ref["parameters"]["min_reserve_ratio"],
                    "buffer_ratio": ref["parameters"]["buffer_ratio"],
                    "uncertainty_bound": ref["parameters"]["uncertainty_bound"],
                },
                "any_zone_uncertainty_fallback": any(e["uncertainty_degraded_fallback"] for e in z_entries),
                "forecast_basis_metrics": {
                    "total_forecast_demand_liters": round(tot_fc_dem, 4),
                    "total_pumped_liters": round(tot_pump, 4),
                    "total_delivered_liters": round(tot_deliv, 4),
                    "total_overflow_liters": round(tot_over, 4),
                    "total_shortage_liters": round(tot_short, 4),
                    "days_below_reserve_sum": int(tot_below),
                    "capacity_limited_days_sum": int(tot_cap_lim),
                    "runtime_hours": round(tot_h, 4),
                    "energy_kwh": round(tot_kwh, 4),
                    "electricity_cost_inr": round(tot_cost, 4),
                    "co2_kg": round(tot_co2, 4),
                    "demand_satisfaction_pct": fc_sat,
                    "demand_satisfaction_display": format_demand_satisfaction(fc_sat, tot_short),
                },
                "objectives": objectives,
                "is_feasible": is_feas,
                "failed_constraints": failed,
                "constraint_violations": violations,
                "infeasibility_reason": "; ".join(failed) if failed else "",
                "robustness_scenario_basis": ref["robustness_scenario_basis"],
                "robustness_evaluation_degraded": any(e["robustness_evaluation_degraded"] for e in z_entries),
                "robustness_metrics": {
                    "total_robust_demand_liters": round(rob_dem, 4),
                    "total_delivered_liters": round(rob_del, 4),
                    "total_overflow_liters": round(rob_over, 4),
                    "total_shortage_liters": round(rob_short, 4),
                    "days_below_reserve_sum": int(rob_below),
                    "demand_satisfaction_pct": rob_sat,
                    "demand_satisfaction_display": format_demand_satisfaction(rob_sat, rob_short),
                    "schedule_energy_kwh": round(tot_kwh, 4),
                    "schedule_electricity_cost_inr": round(tot_cost, 4),
                    "schedule_co2_kg": round(tot_co2, 4),
                },
                "robust_objectives": rob_objectives,
                "is_robust_feasible": is_rob_feas,
                "robust_failed_constraints": rob_failed,
                "robust_constraint_violations": rob_violations,
                "robust_infeasibility_reason": "; ".join(rob_failed) if rob_failed else "",
                "is_combined_feasible": is_feas and is_rob_feas,
                "feasibility_classification": _feasibility_label(is_feas, is_rob_feas),
                "post_hoc_realized": port_post_hoc,
            }
        )

    norm_info = normalize_and_score_feasible(portfolio_cands, weights)
    pareto_info = compute_pareto_front(portfolio_cands)
    rob_norm_info = normalize_and_score_robust_feasible(portfolio_cands, weights)
    rob_pareto_info = compute_robustness_pareto_front(portfolio_cands)
    recs = generate_recommendations(portfolio_cands)

    feas_summary = {
        "both_feasible": sorted(c["name"] for c in portfolio_cands if c["feasibility_classification"] == "BOTH_FEASIBLE"),
        "forecast_only_feasible": sorted(c["name"] for c in portfolio_cands if c["feasibility_classification"] == "FORECAST_ONLY_FEASIBLE"),
        "robust_only_feasible": sorted(c["name"] for c in portfolio_cands if c["feasibility_classification"] == "ROBUST_ONLY_FEASIBLE"),
        "both_infeasible": sorted(c["name"] for c in portfolio_cands if c["feasibility_classification"] == "BOTH_INFEASIBLE"),
    }

    return {
        "normalization": norm_info,
        "pareto_analysis": pareto_info,
        "robustness_normalization": rob_norm_info,
        "robustness_pareto_analysis": rob_pareto_info,
        "feasibility_summary": feas_summary,
        "recommendations": recs,
        "candidates": portfolio_cands,
    }


def export_stage_253_report(output_dir: Path = PROCESSED_DIR) -> dict[str, Any]:
    """Run full integrated Stage 2.5.3 analysis across Z1-Z5 and export structured JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tou_windows = make_default_tou_windows(
        off_peak_tariff_inr_per_kwh=DEFAULT_OPERATIONS["off_peak_tariff_inr_per_kwh"],
        peak_tariff_inr_per_kwh=DEFAULT_OPERATIONS["peak_tariff_inr_per_kwh"],
    )
    weights = ObjectiveWeights()
    constraints = OperationalConstraints(
        min_demand_satisfaction_pct=99.0,
        max_unmet_demand_liters=0.0,
        max_days_below_reserve=0,
        enforce_reserve_floor_in_tank=False,
        require_pump_capacity_feasible=True,
    )
    rob_constraints = RobustnessConstraints(
        uncertainty_scenario="upper_80",
        fallback_stress_error_ratio=0.10,
        min_demand_satisfaction_pct=99.0,
        max_unmet_demand_liters=0.0,
        max_days_below_reserve=0,
        max_overflow_liters=None,
    )
    grid = build_default_candidate_grid()

    zone_evals: dict[str, dict[str, Any]] = {}
    zone_sensitivity: dict[str, dict[str, Any]] = {}

    for z in DEFAULT_ZONES:
        f_input, actuals = load_zone_inputs_from_artifacts(z.zone_id)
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
        )
        zone_evals[z.zone_id] = run_zone_integrated_evaluation(
            forecast_input=f_input,
            tank_capacity_liters=z.tank_capacity_liters,
            initial_storage_liters=round(z.tank_capacity_liters * 0.50, 2),
            base_pump_config=pump_cfg,
            candidates=grid,
            weights=weights,
            constraints=constraints,
            actual_demand=actuals,
            robustness_constraints=rob_constraints,
        )
        if z.zone_id == "Z1":
            zone_sensitivity["Z1"] = run_sensitivity_and_stress_analysis(
                forecast_input=f_input,
                base_tank_capacity_liters=z.tank_capacity_liters,
                base_initial_ratio=0.50,
                base_pump_config=pump_cfg,
                constraints=constraints,
            )

    portfolio = _aggregate_portfolio_candidates(zone_evals, constraints, weights, rob_constraints)

    payload = {
        "stage": "2.5.3 — Integrated Water-Energy Optimization and Multi-Objective Scenario Evaluation",
        "dataset": "synthetic_2y_5zones (110d held-out test split, 2025-09-12..2025-12-30)",
        "disclaimer": (
            "SYNTHETIC DATA & ILLUSTRATIVE ASSUMPTIONS — All tank sizes, pump ratings, tariffs, "
            "grid emissions factors, and forecasts are synthetic/assumed portfolio values. Results "
            "are NOT verified campus savings or globally optimal control policies."
        ),
        "method": "deterministic_grid_search_plus_dual_pareto_fronts_forecast_and_robustness",
        "is_globally_optimal": False,
        "constraints": asdict(constraints),
        "robustness_constraints": asdict(rob_constraints),
        "weights": weights.as_dict(),
        "infrastructure_assumptions": {
            "off_peak_tariff_inr_per_kwh": DEFAULT_OPERATIONS["off_peak_tariff_inr_per_kwh"],
            "peak_tariff_inr_per_kwh": DEFAULT_OPERATIONS["peak_tariff_inr_per_kwh"],
            "grid_co2_kg_per_kwh": DEFAULT_OPERATIONS["grid_co2_kg_per_kwh"],
            "initial_storage_ratio": 0.50,
            "max_hours_per_pump_per_day": 12.0,
            "power_method": PowerMethod.RATED_ELECTRICAL.value,
        },
        "limitations": [
            "Grid search explores 11 predefined deterministic strategies; it is NOT a globally optimal LP/MILP solver.",
            "Nominal 80%/95% conformal intervals assume approximate residual exchangeability and do NOT guarantee real-world coverage.",
            "Operational candidate selection (both forecast-basis and robustness-aware) uses forecast-origin information ONLY; post-hoc actual-demand replay is diagnostic only.",
            "With a constant grid emission factor and sufficient off-peak capacity, energy, cost, and CO2 move proportionally.",
        ],
        "portfolio": portfolio,
        "sensitivity_z1": zone_sensitivity["Z1"],
        "zones": zone_evals,
    }

    (output_dir / "integrated_optimization_stage_253.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    rep = export_stage_253_report()
    p = rep["portfolio"]
    print("=== STAGE 2.5.3 PORTFOLIO: FORECAST vs ROBUSTNESS (upper_80) vs POST-HOC REALIZED ===")
    print("Scenario               | Class                 | FPar | RPar | J_rob  | FC kWh   | RobShort  | RobBR | RealShort | RealBR")
    for c in p["candidates"]:
        fm = c["forecast_basis_metrics"]
        rm = c["robustness_metrics"]
        ph = c["post_hoc_realized"]
        jr = f"{c['robust_weighted_score']:.4f}" if c["robust_weighted_score"] is not None else "  None"
        print(
            f"{c['name']:22s} | {c['feasibility_classification']:21s} | "
            f"{str(c['is_pareto_optimal'])[0]}    | {str(c['is_robust_pareto_optimal'])[0]}    | "
            f"{jr} | {fm['energy_kwh']:8,.1f} | {rm['total_shortage_liters']:9,.0f} | "
            f"{rm['days_below_reserve_sum']:5d} | {ph['realized_shortage_liters']:9,.0f} | {ph['realized_days_below_reserve_sum']:6d}"
        )
    print("\nForecast Pareto:", p["pareto_analysis"]["pareto_optimal_scenarios"])
    print("Robustness Pareto:", p["robustness_pareto_analysis"]["robust_pareto_optimal_scenarios"])
    print("Recommendations:")
    for rk in ("best_feasible_low_cost", "best_feasible_low_energy", "best_feasible_low_emission", "best_balanced_weighted", "best_robust_feasible_balanced"):
        r = p["recommendations"][rk]
        print(f"  {rk}: {r['scenario_name'] if r else 'NONE'}")
