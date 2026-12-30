"""Unit tests for EDA and statistical analysis module (stdlib unittest)."""

from __future__ import annotations

import json
import unittest

from water_intelligence.config import PROCESSED_DIR
from water_intelligence.eda.analysis import (
    analyze_baseline_dataset,
    analyze_synthetic_dataset,
    describe_series,
    lag_autocorr,
    pearson_corr,
    write_eda_outputs,
)


class TestEDAAnalysis(unittest.TestCase):
    def test_describe_series_quantiles_and_outliers(self) -> None:
        stats = describe_series([10, 12, 13, 14, 15, 16, 100])
        self.assertEqual(stats["count"], 7)
        self.assertLessEqual(stats["min"], stats["q1"])
        self.assertLessEqual(stats["q1"], stats["median"])
        self.assertLessEqual(stats["median"], stats["q3"])
        self.assertLessEqual(stats["q3"], stats["max"])
        self.assertEqual(stats["iqr_outliers_high"], 1)
        self.assertEqual(stats["iqr_outliers_low"], 0)

    def test_pearson_and_autocorr_bounds(self) -> None:
        self.assertAlmostEqual(pearson_corr([1, 2, 3, 4], [2, 4, 6, 8]) or 0.0, 1.0, places=4)
        self.assertAlmostEqual(pearson_corr([1, 2, 3, 4], [8, 6, 4, 2]) or 0.0, -1.0, places=4)
        self.assertIsNone(pearson_corr([5, 5, 5], [1, 2, 3]))
        self.assertIsNone(lag_autocorr([1, 2], 5))

    def test_baseline_and_synthetic_kept_separate(self) -> None:
        base = analyze_baseline_dataset()
        syn = analyze_synthetic_dataset()
        self.assertEqual(base["dataset_name"], "baseline_100d")
        self.assertEqual(syn["dataset_name"], "synthetic_2y_5zones")
        self.assertIn("SYNTHETIC DATA", base["disclaimer"])
        self.assertIn("SYNTHETIC DATA", syn["disclaimer"])
        self.assertEqual(base["total_rows"], 100)
        self.assertEqual(base["zones"]["Z1"]["missing_counts"]["rainfall_mm"], 95)
        self.assertEqual(base["zones"]["Z1"]["calendar_breakdowns"]["by_day_type"]["holiday"]["count"], 2)
        self.assertAlmostEqual(base["zones"]["Z1"]["demand_stats"]["mean"], 46335.10, places=2)

    def test_cross_zone_matrix_diagonal_is_one(self) -> None:
        syn = analyze_synthetic_dataset()
        corr = syn["cross_zone_correlation"]
        self.assertEqual(len(corr), 5)
        for zid in corr:
            self.assertAlmostEqual(corr[zid][zid] or 0.0, 1.0, places=4)

    def test_eda_json_artifacts_written(self) -> None:
        write_eda_outputs(PROCESSED_DIR)
        b_path = PROCESSED_DIR / "eda_baseline_100d.json"
        s_path = PROCESSED_DIR / "eda_synthetic_2y_5zones.json"
        self.assertTrue(b_path.exists())
        self.assertTrue(s_path.exists())
        b_data = json.loads(b_path.read_text(encoding="utf-8"))
        s_data = json.loads(s_path.read_text(encoding="utf-8"))
        self.assertEqual(b_data["data_origin"], "original_notebook_synthetic")
        self.assertEqual(s_data["data_origin"], "upgraded_synthetic_v2")


if __name__ == "__main__":
    unittest.main()
