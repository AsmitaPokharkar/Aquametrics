"""Unit tests verifying original baseline notebook extraction integrity (stdlib unittest)."""

from __future__ import annotations

import csv
import json
import unittest

from water_intelligence.config import BASELINE_DIR


class TestBaselineIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.meta = json.loads((BASELINE_DIR / "baseline_metadata.json").read_text(encoding="utf-8"))
        with (BASELINE_DIR / "hostel_a_baseline_100d.csv").open("r", encoding="utf-8") as fh:
            self.rows = list(csv.DictReader(fh))

    def test_row_count_and_date_range(self) -> None:
        self.assertEqual(len(self.rows), 100)
        self.assertEqual(self.rows[0]["date"], "2026-01-01")
        self.assertEqual(self.rows[-1]["date"], "2026-04-10")

    def test_exact_total_and_mean_demand(self) -> None:
        total = sum(int(r["demand_liters"]) for r in self.rows)
        self.assertEqual(total, 4633510)
        self.assertAlmostEqual(total / len(self.rows), 46335.10, places=2)

    def test_missing_rainfall_not_fabricated(self) -> None:
        # Notebook Cell 5 printed rows 0..4 only; rows 5..99 must remain blank/NULL
        for i in range(5):
            self.assertNotEqual(self.rows[i]["rainfall_mm"], "")
        null_count = sum(1 for r in self.rows[5:] if r["rainfall_mm"] == "")
        self.assertEqual(null_count, 95)

    def test_recorded_lstm_metrics_verified(self) -> None:
        m = self.meta["original_lstm_metrics"]
        self.assertEqual(m["n"], 13)
        self.assertAlmostEqual(m["mae_liters"], 2448.86, places=2)
        self.assertAlmostEqual(m["rmse_liters"], 3325.40, places=2)
        self.assertAlmostEqual(m["r2"], -0.4598, places=4)

    def test_dropped_test_dates_documented(self) -> None:
        self.assertEqual(len(self.meta["dropped_test_dates"]), 7)
        self.assertEqual(self.meta["dropped_test_dates"][0], "2026-03-22")
        self.assertEqual(self.meta["dropped_test_dates"][-1], "2026-03-28")

    def test_energy_oracle_math_matches_notebook(self) -> None:
        e = self.meta["energy_oracle_100d"]
        self.assertAlmostEqual(e["baseline_kwh"], 3000.0, places=1)
        self.assertAlmostEqual(e["optimized_kwh"], 2316.76, places=2)
        self.assertAlmostEqual(e["savings_kwh"], 683.24, places=2)
        self.assertAlmostEqual(e["co2_avoided_kg"], 546.60, places=2)


if __name__ == "__main__":
    unittest.main()
