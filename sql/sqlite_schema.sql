-- Smart Campus Water Intelligence — SQLite Star Schema
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dim_zone (
    zone_id TEXT PRIMARY KEY,
    zone_name TEXT NOT NULL,
    zone_type TEXT NOT NULL,
    occupancy_capacity INTEGER NOT NULL,
    base_demand_liters REAL NOT NULL,
    tank_capacity_liters REAL NOT NULL,
    pump_power_kw REAL NOT NULL,
    pump_rate_lph REAL NOT NULL,
    fixed_hours_per_day REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_date (
    date_key INTEGER PRIMARY KEY,         -- YYYYMMDD integer key for BI joins
    full_date TEXT NOT NULL UNIQUE,       -- ISO YYYY-MM-DD
    year INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    month INTEGER NOT NULL,
    month_name TEXT NOT NULL,
    day INTEGER NOT NULL,
    dayofweek INTEGER NOT NULL,           -- 0=Mon .. 6=Sun
    day_name TEXT NOT NULL,
    is_weekend INTEGER NOT NULL CHECK (is_weekend IN (0, 1)),
    is_holiday INTEGER NOT NULL CHECK (is_holiday IN (0, 1)),
    holiday_name TEXT NOT NULL DEFAULT '',
    academic_period TEXT NOT NULL DEFAULT 'unknown'
);

CREATE TABLE IF NOT EXISTS fact_consumption (
    consumption_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,           -- 'baseline_100d' | 'synthetic_2y_5zones'
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id TEXT NOT NULL REFERENCES dim_zone(zone_id),
    demand_liters REAL NOT NULL CHECK (demand_liters >= 0),
    temperature_c REAL NOT NULL,
    humidity_pct REAL,
    rainfall_mm REAL,
    occupancy_factor REAL,
    occupancy_count INTEGER,
    is_injected_anomaly INTEGER NOT NULL DEFAULT 0 CHECK (is_injected_anomaly IN (0, 1)),
    anomaly_type TEXT NOT NULL DEFAULT 'none',
    data_origin TEXT NOT NULL,
    UNIQUE (dataset_name, date_key, zone_id)
);

CREATE TABLE IF NOT EXISTS fact_model_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_family TEXT NOT NULL,           -- 'baseline' | 'linear' | 'tree' | 'deep_learning'
    zone_scope TEXT NOT NULL,             -- e.g. 'Z1' or 'ALL_ZONES'
    horizon_days INTEGER NOT NULL DEFAULT 1,
    split_label TEXT NOT NULL,            -- 'original_test_13d' | 'corrected_test_20d' | 'test_2y'
    n_samples INTEGER NOT NULL,
    mae_liters REAL,
    rmse_liters REAL,
    mape_percent REAL,
    smape_percent REAL,
    r2 REAL,
    notes TEXT NOT NULL DEFAULT '',
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fact_forecast (
    forecast_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id TEXT NOT NULL REFERENCES dim_zone(zone_id),
    model_name TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    actual_liters REAL,
    predicted_liters REAL NOT NULL,
    lower_80_liters REAL,
    upper_80_liters REAL,
    residual_liters REAL
);

CREATE TABLE IF NOT EXISTS fact_anomaly (
    anomaly_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id TEXT NOT NULL REFERENCES dim_zone(zone_id),
    detector_name TEXT NOT NULL,
    demand_liters REAL NOT NULL,
    expected_liters REAL,
    score REAL NOT NULL,
    severity TEXT NOT NULL,               -- 'low' | 'medium' | 'high'
    is_flagged INTEGER NOT NULL CHECK (is_flagged IN (0, 1)),
    is_injected_truth INTEGER,
    reason TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS fact_pumping_plan (
    plan_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id TEXT NOT NULL REFERENCES dim_zone(zone_id),
    schedule_mode TEXT NOT NULL,          -- 'fixed_baseline' | 'forecast_driven' | 'oracle_bound'
    demand_liters REAL NOT NULL,
    tank_start_liters REAL,
    tank_end_liters REAL,
    pumped_liters REAL NOT NULL,
    pump_hours REAL NOT NULL,
    energy_kwh REAL NOT NULL,
    electricity_cost_inr REAL,
    co2_kg REAL NOT NULL,
    shortage_liters REAL NOT NULL DEFAULT 0,
    overflow_liters REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_consumption_dataset_zone_date
    ON fact_consumption(dataset_name, zone_id, date_key);
CREATE INDEX IF NOT EXISTS idx_forecast_model_zone_date
    ON fact_forecast(model_name, zone_id, date_key);
CREATE INDEX IF NOT EXISTS idx_anomaly_dataset_zone_date
    ON fact_anomaly(dataset_name, zone_id, date_key);
