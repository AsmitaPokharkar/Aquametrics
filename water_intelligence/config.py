"""Project configuration loader compatible with both stdlib Python and PyYAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
BASELINE_DIR = DATA_DIR / "baseline"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"
POWERBI_DIR = DATA_DIR / "powerbi"
SQL_DIR = ROOT_DIR / "sql"
DEFAULT_DB_PATH = DATA_DIR / "water_intelligence.db"
ORIGINAL_NOTEBOOK_PATH = ROOT_DIR / "Al-Based Water Demand Forecasting for Campus Operations.ipynb"
DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "default_config.yaml"


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: str
    zone_name: str
    zone_type: str
    occupancy_capacity: int
    base_demand_liters: float
    tank_capacity_liters: float
    pump_power_kw: float
    pump_rate_lph: float
    fixed_hours_per_day: float


DEFAULT_ZONES: tuple[ZoneSpec, ...] = (
    ZoneSpec("Z1", "Hostel A", "Residential", 420, 50000, 75000, 10.0, 20000.0, 3.0),
    ZoneSpec("Z2", "Hostel B", "Residential", 360, 43000, 65000, 10.0, 20000.0, 2.75),
    ZoneSpec("Z3", "Academic Block", "Instructional", 1200, 38000, 60000, 7.5, 16000.0, 3.0),
    ZoneSpec("Z4", "Canteen", "Food Service", 600, 28000, 45000, 5.5, 12000.0, 3.0),
    ZoneSpec("Z5", "Gardens & Grounds", "Irrigation", 0, 22000, 40000, 5.5, 12000.0, 2.5),
)

DEFAULT_OPERATIONS: dict[str, float] = {
    "grid_co2_kg_per_kwh": 0.80,
    "off_peak_tariff_inr_per_kwh": 6.50,
    "peak_tariff_inr_per_kwh": 9.50,
    "water_supply_cost_inr_per_kl": 15.0,
    "safety_buffer_ratio": 0.10,
    "min_tank_reserve_ratio": 0.15,
}


def load_yaml_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML config when PyYAML is available, otherwise return built-in defaults."""
    try:
        import yaml  # type: ignore[import-untyped]

        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except ImportError:
        return {
            "project": {
                "name": "Smart Campus Water Intelligence: Demand Forecasting and Resource Analytics",
                "data_disclaimer": "SYNTHETIC DATA — NOT REAL-WORLD CAMPUS MEASUREMENTS",
                "currency": "INR",
            },
            "synthetic_dataset": {
                "seed": 2026,
                "start_date": "2024-01-01",
                "n_days": 730,
                "inject_anomalies": True,
            },
            "zones": [z.__dict__ for z in DEFAULT_ZONES],
            "operations_assumptions": dict(DEFAULT_OPERATIONS),
            "splitting": {
                "train_ratio": 0.70,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "forecast_horizons": [1, 2, 3, 4, 5, 6, 7],
            },
        }
