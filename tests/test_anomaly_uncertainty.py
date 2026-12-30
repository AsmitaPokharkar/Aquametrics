"""Unit tests for Stage 2.4 anomaly detection and forecast uncertainty calibration."""

from __future__ import annotations

import copy
import json
import sqlite3
import unittest
from datetime import date, timedelta

from water_intelligence.config import DEFAULT_DB_PATH, PROCESSED_DIR

from water_intelligence.analytics.anomaly import (
    detect_rolling_iqr,
    detect_rolling_zscore,
    evaluate_predictions,
    fit_and_detect_regime_conditioned,
    strip_ground_truth_fields,
)
from water_intelligence.analytics.uncertainty import (
    conformal_half_width,
    evaluate_interval_coverage,
    min_required_calibration_n,
)


def _make_zone_series(n_days: int = 80, spike_idx: int | None = None) -> list[dict]:
    start = date(2025, 1, 1)
    out = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        base = 1000.0 if d.weekday() < 5 else 600.0
        demand = base + (i % 3) * 5.0
        if spike_idx is not None and i == spike_idx:
            demand = base * 2.5
        out.append(
            {
                "date": d.isoformat(),
                "zone_id": "Z1",
                "demand_liters": demand,
                "temperature_c": 26.0,
                "rainfall_mm": 0.0,
                "is_holiday": 0,
                "academic_period": "regular_semester",
                "occupancy_factor": 1.0,
                "is_injected_anomaly": 1 if (spike_idx is not None and i == spike_idx) else 0,
                "anomaly_type": "valve_burst" if (spike_idx is not None and i == spike_idx) else "none",
            }
        )
    return out


class TestAnomalyAndUncertainty(unittest.TestCase):
    def test_ground_truth_stripped_completely(self) -> None:
        raw = _make_zone_series(10, spike_idx=5)
        clean = strip_ground_truth_fields(raw)
        for r in clean:
            self.assertNotIn("is_injected_anomaly", r)
            self.assertNotIn("anomaly_type", r)

    def test_rolling_zscore_and_iqr_detect_spike_without_self_inclusion(self) -> None:
        raw = _make_zone_series(50, spike_idx=40)
        clean = strip_ground_truth_fields(raw)
        rz = detect_rolling_zscore(clean, window=28, threshold=3.0)
        ri = detect_rolling_iqr(clean, window=28, multiplier=2.0)
        self.assertEqual(rz[40]["is_flagged"], 1)
        self.assertEqual(ri[40]["is_flagged"], 1)

    def test_regime_detector_ignores_normal_weekend_shift_and_catches_burst(self) -> None:
        raw = _make_zone_series(80, spike_idx=70)
        clean = strip_ground_truth_fields(raw)
        train_dates = {r["date"] for r in clean[:50]}
        val_dates = {r["date"] for r in clean[50:65]}

        results, cal = fit_and_detect_regime_conditioned(
            clean, train_dates=train_dates, val_dates=val_dates, mad_multiplier=3.5
        )
        self.assertEqual(cal["calibration_split"], "validation")
        self.assertEqual(cal["calibration_n"], 15)
        # Normal weekend day in test should NOT be flagged
        normal_weekends = [r for r in results[65:] if date.fromisoformat(r["date"]).weekday() >= 5 and r["date"] != raw[70]["date"]]
        self.assertTrue(all(r["is_flagged"] == 0 for r in normal_weekends))
        # Injected burst at idx 70 MUST be flagged
        self.assertEqual(results[70]["is_flagged"], 1)

    def test_validation_only_calibration_unaffected_by_test_mutation(self) -> None:
        raw = _make_zone_series(80, spike_idx=70)
        mut = copy.deepcopy(raw)
        for i in range(65, 80):
            mut[i]["demand_liters"] = 999999.0

        train_dates = {r["date"] for r in raw[:50]}
        val_dates = {r["date"] for r in raw[50:65]}
        _, cal_orig = fit_and_detect_regime_conditioned(strip_ground_truth_fields(raw), train_dates, val_dates)
        _, cal_mut = fit_and_detect_regime_conditioned(strip_ground_truth_fields(mut), train_dates, val_dates)
        self.assertEqual(cal_orig, cal_mut)

    def test_evaluation_metrics_exact(self) -> None:
        truth = [
            {"zone_id": "Z1", "date": "2025-01-01", "is_injected_anomaly": 1, "anomaly_type": "pipe_leak"},
            {"zone_id": "Z1", "date": "2025-01-02", "is_injected_anomaly": 1, "anomaly_type": "pipe_leak"},
            {"zone_id": "Z1", "date": "2025-01-03", "is_injected_anomaly": 0, "anomaly_type": "none"},
            {"zone_id": "Z1", "date": "2025-01-04", "is_injected_anomaly": 0, "anomaly_type": "none"},
        ]
        preds = {
            ("Z1", "2025-01-01"): 1,  # TP
            ("Z1", "2025-01-02"): 0,  # FN
            ("Z1", "2025-01-03"): 1,  # FP
            ("Z1", "2025-01-04"): 0,  # TN
        }
        m = evaluate_predictions(preds, truth)
        self.assertEqual(m["confusion_matrix"], {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
        self.assertAlmostEqual(m["precision"], 0.5, places=4)
        self.assertAlmostEqual(m["recall"], 0.5, places=4)
        self.assertAlmostEqual(m["f1_score"], 0.5, places=4)
        self.assertAlmostEqual(m["false_positive_rate"], 0.5, places=4)

    def test_conformal_half_width_and_coverage(self) -> None:
        resids = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        # ceil((10+1)*0.8) = ceil(8.8) = 9 -> 9th value = 9.0
        hw80 = conformal_half_width(resids, 0.80)
        self.assertEqual(hw80, 9.0)
        cov = evaluate_interval_coverage([10.0, 20.0, 100.0], [10.0, 15.0, 50.0], hw80, 0.80)
        self.assertEqual(cov["covered_count"], 2)
        self.assertAlmostEqual(cov["empirical_coverage"], round(2 / 3, 4), places=4)
        # Non-negative clipping check: pred=5, hw=9 -> [0, 14] width=14
        clipped = evaluate_interval_coverage([5.0], [5.0], 9.0, 0.80)
        self.assertEqual(clipped["avg_interval_width_liters"], 14.0)

    def test_min_required_calibration_n_and_insufficient_sample(self) -> None:
        self.assertEqual(min_required_calibration_n(0.80), 4)
        self.assertEqual(min_required_calibration_n(0.95), 19)
        # n=15 at 95%: ceil((15+1)*0.95) = 16 > 15 -> None (never clamped)
        self.assertIsNone(conformal_half_width([float(i) for i in range(1, 16)], 0.95))
        # n=19 at 95%: ceil((19+1)*0.95) = 19 <= 19 -> finite 19.0
        self.assertEqual(conformal_half_width([float(i) for i in range(1, 20)], 0.95), 19.0)
        # n=4 at 80%: ceil((4+1)*0.80) = 4 <= 4 -> finite 4.0
        self.assertEqual(conformal_half_width([float(i) for i in range(1, 5)], 0.80), 4.0)

    def test_persisted_uncertainty_report_protocol_b_complete(self) -> None:
        path = PROCESSED_DIR / "uncertainty_intervals.json"
        if not path.exists():
            self.skipTest("uncertainty_intervals.json not yet generated")
        rep = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(rep["minimum_n_cal_requirements"]["80_percent"], 4)
        self.assertEqual(rep["minimum_n_cal_requirements"]["95_percent"], 19)
        self.assertEqual(rep["baseline_100d"]["status"], "INSUFFICIENT_VALIDATION_SAMPLE")

        proto_b = rep["synthetic_2y_5zones"]["protocol_b_fixed_origin_multi_step"]
        self.assertEqual(sorted(proto_b.keys()), ["Z1", "Z2", "Z3", "Z4", "Z5"])
        count = 0
        for zid, zinfo in proto_b.items():
            self.assertEqual(sorted(zinfo["horizons"].keys()), [f"h{h}" for h in range(1, 8)])
            for hk, hinfo in zinfo["horizons"].items():
                count += 1
                self.assertEqual(hinfo["n_calibration"], 15, f"{zid} {hk}")
                self.assertTrue(hinfo["small_sample_warning"], f"{zid} {hk}")
                i80 = hinfo["interval_80"]
                self.assertEqual(i80["status"], "VALID_CONFORMAL", f"{zid} {hk}")
                self.assertIn("validation_empirical_coverage", i80)
                self.assertIn("empirical_coverage", i80)
                i95 = hinfo["interval_95"]
                self.assertEqual(i95["status"], "INSUFFICIENT_CALIBRATION_SAMPLE", f"{zid} {hk}")
                self.assertEqual(i95["computed_rank"], 16)
                self.assertEqual(i95["required_min_n_cal"], 19)
                self.assertIsNone(i95["half_width_liters"])
                self.assertIsNone(i95["empirical_coverage"])
        self.assertEqual(count, 35)

    def test_persisted_anomaly_report_labels(self) -> None:
        path = PROCESSED_DIR / "anomaly_detection_report.json"
        if not path.exists():
            self.skipTest("anomaly_detection_report.json not yet generated")
        rep = json.loads(path.read_text(encoding="utf-8"))
        syn = rep["synthetic_2y_5zones"]
        self.assertEqual(syn["primary_evaluation_split"], "test")
        self.assertNotIn("metrics_full_dataset_reference", syn)
        desc = syn["metrics_full_dataset_descriptive_only"]
        self.assertTrue(desc["label"].startswith("DESCRIPTIVE_ONLY"))
        self.assertIn("warning", desc)
        self.assertIn("metrics", desc)

    def test_sqlite_fact_forecast_interval_isolation(self) -> None:
        if not DEFAULT_DB_PATH.exists():
            self.skipTest("SQLite DB not yet generated")
        with sqlite3.connect(DEFAULT_DB_PATH) as conn:
            orig_total, orig_non_null = conn.execute(
                """
                SELECT COUNT(*), SUM(CASE WHEN lower_80_liters IS NOT NULL OR upper_80_liters IS NOT NULL THEN 1 ELSE 0 END)
                FROM fact_forecast
                WHERE model_name = 'Original LSTM (Notebook)'
                """
            ).fetchone()
            self.assertEqual(orig_total, 13)
            self.assertEqual(orig_non_null or 0, 0)

            syn_total, syn_non_null = conn.execute(
                """
                SELECT COUNT(*), SUM(CASE WHEN lower_80_liters IS NOT NULL AND upper_80_liters IS NOT NULL THEN 1 ELSE 0 END)
                FROM fact_forecast
                WHERE dataset_name = 'synthetic_2y_5zones'
                  AND model_name = 'ridge_linear_stdlib'
                  AND horizon_days = 1
                """
            ).fetchone()
            self.assertEqual(syn_total, 550)
            self.assertEqual(syn_non_null, 550)


if __name__ == "__main__":
    unittest.main()
