-- Smart Campus Water Intelligence — PostgreSQL Equivalent Star Schema
-- Use when migrating from local SQLite (data/water_intelligence.db) to PostgreSQL.

CREATE TABLE IF NOT EXISTS dim_zone (
    zone_id VARCHAR(16) PRIMARY KEY,
    zone_name VARCHAR(128) NOT NULL,
    zone_type VARCHAR(64) NOT NULL,
    occupancy_capacity INTEGER NOT NULL,
    base_demand_liters DOUBLE PRECISION NOT NULL,
    tank_capacity_liters DOUBLE PRECISION NOT NULL,
    pump_power_kw DOUBLE PRECISION NOT NULL,
    pump_rate_lph DOUBLE PRECISION NOT NULL,
    fixed_hours_per_day DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS dim_date (
    date_key INTEGER PRIMARY KEY,
    full_date DATE NOT NULL UNIQUE,
    year SMALLINT NOT NULL,
    quarter SMALLINT NOT NULL,
    month SMALLINT NOT NULL,
    month_name VARCHAR(16) NOT NULL,
    day SMALLINT NOT NULL,
    dayofweek SMALLINT NOT NULL,
    day_name VARCHAR(16) NOT NULL,
    is_weekend SMALLINT NOT NULL CHECK (is_weekend IN (0, 1)),
    is_holiday SMALLINT NOT NULL CHECK (is_holiday IN (0, 1)),
    holiday_name VARCHAR(128) NOT NULL DEFAULT '',
    academic_period VARCHAR(64) NOT NULL DEFAULT 'unknown'
);

CREATE TABLE IF NOT EXISTS fact_consumption (
    consumption_id BIGSERIAL PRIMARY KEY,
    dataset_name VARCHAR(64) NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id VARCHAR(16) NOT NULL REFERENCES dim_zone(zone_id),
    demand_liters DOUBLE PRECISION NOT NULL CHECK (demand_liters >= 0),
    temperature_c DOUBLE PRECISION NOT NULL,
    humidity_pct DOUBLE PRECISION,
    rainfall_mm DOUBLE PRECISION,
    occupancy_factor DOUBLE PRECISION,
    occupancy_count INTEGER,
    is_injected_anomaly SMALLINT NOT NULL DEFAULT 0 CHECK (is_injected_anomaly IN (0, 1)),
    anomaly_type VARCHAR(64) NOT NULL DEFAULT 'none',
    data_origin VARCHAR(64) NOT NULL,
    UNIQUE (dataset_name, date_key, zone_id)
);

CREATE TABLE IF NOT EXISTS fact_model_runs (
    run_id BIGSERIAL PRIMARY KEY,
    dataset_name VARCHAR(64) NOT NULL,
    model_name VARCHAR(128) NOT NULL,
    model_family VARCHAR(64) NOT NULL,
    zone_scope VARCHAR(32) NOT NULL,
    horizon_days SMALLINT NOT NULL DEFAULT 1,
    split_label VARCHAR(64) NOT NULL,
    n_samples INTEGER NOT NULL,
    mae_liters DOUBLE PRECISION,
    rmse_liters DOUBLE PRECISION,
    mape_percent DOUBLE PRECISION,
    smape_percent DOUBLE PRECISION,
    r2 DOUBLE PRECISION,
    notes TEXT NOT NULL DEFAULT '',
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS fact_forecast (
    forecast_id BIGSERIAL PRIMARY KEY,
    dataset_name VARCHAR(64) NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id VARCHAR(16) NOT NULL REFERENCES dim_zone(zone_id),
    model_name VARCHAR(128) NOT NULL,
    horizon_days SMALLINT NOT NULL,
    actual_liters DOUBLE PRECISION,
    predicted_liters DOUBLE PRECISION NOT NULL,
    lower_80_liters DOUBLE PRECISION,
    upper_80_liters DOUBLE PRECISION,
    residual_liters DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS fact_anomaly (
    anomaly_id BIGSERIAL PRIMARY KEY,
    dataset_name VARCHAR(64) NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id VARCHAR(16) NOT NULL REFERENCES dim_zone(zone_id),
    detector_name VARCHAR(64) NOT NULL,
    demand_liters DOUBLE PRECISION NOT NULL,
    expected_liters DOUBLE PRECISION,
    score DOUBLE PRECISION NOT NULL,
    severity VARCHAR(16) NOT NULL,
    is_flagged SMALLINT NOT NULL CHECK (is_flagged IN (0, 1)),
    is_injected_truth SMALLINT,
    reason TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS fact_pumping_plan (
    plan_id BIGSERIAL PRIMARY KEY,
    dataset_name VARCHAR(64) NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    zone_id VARCHAR(16) NOT NULL REFERENCES dim_zone(zone_id),
    schedule_mode VARCHAR(32) NOT NULL,
    demand_liters DOUBLE PRECISION NOT NULL,
    tank_start_liters DOUBLE PRECISION,
    tank_end_liters DOUBLE PRECISION,
    pumped_liters DOUBLE PRECISION NOT NULL,
    pump_hours DOUBLE PRECISION NOT NULL,
    energy_kwh DOUBLE PRECISION NOT NULL,
    electricity_cost_inr DOUBLE PRECISION,
    co2_kg DOUBLE PRECISION NOT NULL,
    shortage_liters DOUBLE PRECISION NOT NULL DEFAULT 0,
    overflow_liters DOUBLE PRECISION NOT NULL DEFAULT 0
);
