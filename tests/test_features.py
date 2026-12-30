"""Temporal leakage and correctness tests for Stage 2.2 feature engineering."""

from __future__ import annotations

import copy
import unittest
from datetime import date, timedelta

from water_intelligence.config import BASELINE_DIR, SYNTHETIC_DIR
from water_intelligence.features.engineering import (
    FORBIDDEN_FEATURE_COLS,
    FeatureConfig,
    build_features,
    load_csv_records,
)


def _make_toy_records(n_days: int = 40, zone_id: str = "Z1", base_val: float = 100.0) -> list[dict]:
    start = date(2025, 1, 1)
    out = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        out.append(
            {
                "date": d.isoformat(),
                "zone_id": zone_id,
                "demand_liters": base_val + i * 10.0,
                "temperature_c": 24.0 + (i % 6),
                "humidity_pct": 55.0 + (i % 10),
                "rainfall_mm": 2.0 if i % 4 == 0 else 0.0,
                "is_holiday": 0,
                "academic_period": "regular_semester",
                "occupancy_factor": 1.0,
                "is_injected_anomaly": 1 if i == 25 else 0,
                "anomaly_type": "pipe_leak" if i == 25 else "none",
                "anomaly_label": "leak" if i == 25 else "normal",
            }
        )
    return out


class TestFeatureEngineeringLeakage(unittest.TestCase):
    def test_mutating_y_t_does_not_change_x_t_or_earlier(self) -> None:
        orig = _make_toy_records(40, "Z1")
        mutated = copy.deepcopy(orig)
        t_idx = 30
        target_date = mutated[t_idx]["date"]
        mutated[t_idx]["demand_liters"] = 999999.0  # Extreme shock at t

        ds_orig = build_features(orig, "toy")
        ds_mut = build_features(mutated, "toy")

        for r_orig, r_mut in zip(ds_orig.rows, ds_mut.rows):
            if r_orig.date <= target_date:
                # X[t] and all earlier X[<t] MUST be strictly identical
                self.assertEqual(r_orig.features, r_mut.features, f"Leakage detected on {r_orig.date}")

    def test_mutating_y_t_affects_only_valid_future_windows(self) -> None:
        orig = _make_toy_records(40, "Z1")
        mutated = copy.deepcopy(orig)
        t_idx = 10
        t_date = date.fromisoformat(mutated[t_idx]["date"])
        mutated[t_idx]["demand_liters"] = 50000.0

        ds_orig = build_features(orig, "toy")
        ds_mut = build_features(mutated, "toy")

        # Day t+1 MUST reflect changed demand_lag_1 and rolling means
        r_orig_p1 = next(r for r in ds_orig.rows if r.date == (t_date + timedelta(days=1)).isoformat())
        r_mut_p1 = next(r for r in ds_mut.rows if r.date == (t_date + timedelta(days=1)).isoformat())
        self.assertNotEqual(r_orig_p1.features["demand_lag_1"], r_mut_p1.features["demand_lag_1"])
        self.assertNotEqual(r_orig_p1.features["demand_roll_mean_7"], r_mut_p1.features["demand_roll_mean_7"])

        # Day t+29 (outside max 28-day rolling window and max 14-day lag) MUST be unaffected
        r_orig_p29 = next(r for r in ds_orig.rows if r.date == (t_date + timedelta(days=29)).isoformat())
        r_mut_p29 = next(r for r in ds_mut.rows if r.date == (t_date + timedelta(days=29)).isoformat())
        self.assertEqual(r_orig_p29.features, r_mut_p29.features)

    def test_mutating_one_zone_does_not_affect_other_zone(self) -> None:
        z1 = _make_toy_records(35, "Z1", 100.0)
        z2 = _make_toy_records(35, "Z2", 500.0)
        combined_orig = z1 + z2

        z1_mut = copy.deepcopy(z1)
        for rec in z1_mut:
            rec["demand_liters"] = 123456.0
        combined_mut = z1_mut + z2

        ds_orig = build_features(combined_orig, "two_zone")
        ds_mut = build_features(combined_mut, "two_zone")

        z2_orig = [r.features for r in ds_orig.rows if r.zone_id == "Z2"]
        z2_mut = [r.features for r in ds_mut.rows if r.zone_id == "Z2"]
        self.assertEqual(z2_orig, z2_mut)

    def test_anomaly_and_target_columns_excluded(self) -> None:
        recs = _make_toy_records(35, "Z1")
        ds = build_features(recs, "toy")
        self.assertNotIn(ds.target_column, ds.feature_columns)
        for col in ds.feature_columns:
            self.assertNotIn(col, FORBIDDEN_FEATURE_COLS)
            self.assertNotIn("anomaly", col.lower())

    def test_exact_lag_and_rolling_values(self) -> None:
        # demand[i] = 100 + 10*i for i=0..39
        recs = _make_toy_records(40, "Z1", 100.0)
        ds = build_features(recs, "toy")
        row_30 = ds.rows[30]  # demand[30] = 400
        self.assertEqual(row_30.target, 400.0)
        self.assertEqual(row_30.features["demand_lag_1"], 390.0)
        self.assertEqual(row_30.features["demand_lag_2"], 380.0)
        self.assertEqual(row_30.features["demand_lag_7"], 330.0)
        self.assertEqual(row_30.features["demand_lag_14"], 260.0)
        self.assertEqual(row_30.features["demand_diff_lag1_lag7"], 60.0)

        # Past 7 values: indices 23..29 -> demands 330..390 -> mean = 360.0
        self.assertAlmostEqual(row_30.features["demand_roll_mean_7"] or 0.0, 360.0, places=4)
        # Past 14 values: indices 16..29 -> demands 260..390 -> mean = 325.0
        self.assertAlmostEqual(row_30.features["demand_roll_mean_14"] or 0.0, 325.0, places=4)
        # Past 28 values: indices 2..29 -> demands 120..390 -> mean = 255.0
        self.assertAlmostEqual(row_30.features["demand_roll_mean_28"] or 0.0, 255.0, places=4)
        # Sample std of 7 consecutive values stepped by 10: sqrt(sum([-30,-20,-10,0,10,20,30]^2)/6) = sqrt(2800/6)
        self.assertAlmostEqual(row_30.features["demand_roll_std_7"] or 0.0, (2800.0 / 6.0) ** 0.5, places=4)

    def test_missing_date_gap_not_treated_as_consecutive(self) -> None:
        recs = _make_toy_records(25, "Z1", 100.0)
        # Delete index 15 (2025-01-16) to simulate a missing meter day
        del recs[15]
        ds = build_features(recs, "gapped")

        # Gap summary must record 2025-01-15 -> 2025-01-17 (1 missing day)
        self.assertEqual(len(ds.gap_summary["Z1"]), 1)
        self.assertEqual(ds.gap_summary["Z1"][0]["missing_days"], "1")

        # On 2025-01-17, demand_lag_1 MUST be None and date_gap_detected True
        row_after_gap = next(r for r in ds.rows if r.date == "2025-01-17")
        self.assertTrue(row_after_gap.date_gap_detected)
        self.assertTrue(row_after_gap.has_missing_history)
        self.assertIsNone(row_after_gap.features["demand_lag_1"])
        self.assertIsNone(row_after_gap.features["demand_roll_mean_7"])

    def test_deterministic_and_shuffled_input_invariant(self) -> None:
        recs = _make_toy_records(35, "Z1")
        rev = list(reversed(recs))
        ds_a = build_features(recs, "det")
        ds_b = build_features(rev, "det")
        self.assertEqual(ds_a.rows, ds_b.rows)

    def test_same_day_weather_excluded_by_default(self) -> None:
        recs = _make_toy_records(35, "Z1")
        ds_default = build_features(recs, "toy")
        self.assertFalse(any(c.startswith("same_day_") for c in ds_default.feature_columns))

        ds_oracle = build_features(recs, "toy", FeatureConfig(include_same_day_weather=True))
        self.assertIn("same_day_temp_c", ds_oracle.feature_columns)
        self.assertIn("same_day_rainfall_mm", ds_oracle.feature_columns)

    def test_real_workspace_datasets_build_cleanly(self) -> None:
        base_recs = load_csv_records(BASELINE_DIR / "hostel_a_baseline_100d.csv")
        base_ds = build_features(base_recs, "baseline_100d")
        self.assertEqual(len(base_ds.rows), 100)
        self.assertEqual(base_ds.gap_summary["Z1"], [])
        self.assertTrue(all("anomaly" not in c.lower() for c in base_ds.feature_columns))
        # Row 5 (2026-01-06) has lag_1 rainfall from row 4 (0.0); row 6 (2026-01-07) has NULL rainfall_lag_1
        self.assertEqual(base_ds.rows[5].features["rainfall_lag_1"], 0.0)
        self.assertIsNone(base_ds.rows[6].features["rainfall_lag_1"])

        syn_recs = load_csv_records(SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv")
        syn_ds = build_features(syn_recs, "synthetic_2y_5zones")
        self.assertEqual(len(syn_ds.rows), 3650)
        for zid in ("Z1", "Z2", "Z3", "Z4", "Z5"):
            self.assertEqual(syn_ds.gap_summary[zid], [])
        self.assertTrue(all("anomaly" not in c.lower() for c in syn_ds.feature_columns))


if __name__ == "__main__":
    unittest.main()
