"""Unit tests for data validation rules and SQLite star-schema integrity (stdlib unittest)."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from water_intelligence.config import DEFAULT_DB_PATH, PROCESSED_DIR
from water_intelligence.data.validation import run_all_validations
from water_intelligence.database.db import load_dimensions_and_consumption, query_table_counts


class TestValidationAndDatabase(unittest.TestCase):
    def test_validation_reports_pass(self) -> None:
        report = run_all_validations(output_dir=PROCESSED_DIR)
        self.assertTrue(report["baseline_100d"]["passed"])
        self.assertTrue(report["synthetic_2y_5zones"]["passed"])
        self.assertEqual(report["synthetic_2y_5zones"]["row_count"], 3650)
        self.assertEqual(report["synthetic_2y_5zones"]["zone_count"], 5)
        self.assertEqual(report["baseline_100d"]["duplicate_keys"], 0)
        self.assertEqual(report["synthetic_2y_5zones"]["duplicate_keys"], 0)

    def test_sqlite_loads_cleanly_in_temp_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            loaded = load_dimensions_and_consumption(db_path=db_path)
            self.assertEqual(loaded["dim_zone"], 5)
            self.assertEqual(loaded["baseline_100d_rows"], 100)
            self.assertEqual(loaded["synthetic_2y_5zones_rows"], 3650)
            self.assertEqual(loaded["original_model_runs"], 3)
            self.assertEqual(loaded["original_forecast_rows"], 13)

            counts = query_table_counts(db_path=db_path)
            self.assertEqual(counts["fact_consumption"], 3750)

            with sqlite3.connect(db_path) as conn:
                # Verify zero foreign key violations
                fk_errors = conn.execute("PRAGMA foreign_key_check;").fetchall()
                self.assertEqual(fk_errors, [])
                # Verify baseline rainfall NULLs preserved
                null_rain = conn.execute(
                    "SELECT COUNT(*) FROM fact_consumption WHERE dataset_name='baseline_100d' AND rainfall_mm IS NULL"
                ).fetchone()[0]
                self.assertEqual(null_rain, 95)

    def test_workspace_sqlite_populated(self) -> None:
        self.assertTrue(DEFAULT_DB_PATH.exists())
        counts = query_table_counts(DEFAULT_DB_PATH)
        self.assertEqual(counts["dim_zone"], 5)
        self.assertEqual(counts["fact_consumption"], 3750)


if __name__ == "__main__":
    unittest.main()
