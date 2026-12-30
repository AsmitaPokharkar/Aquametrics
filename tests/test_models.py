"""Unit tests for Stage 2.3 splits, sequence context, metrics, baselines, and leakage immunity."""

from __future__ import annotations

import copy
import unittest
from datetime import date, timedelta

from water_intelligence.config import BASELINE_DIR
from water_intelligence.features.engineering import build_features, load_csv_records
from water_intelligence.models.baselines import fixed_origin_baseline, rolling_one_step_baseline
from water_intelligence.models.evaluation import compute_metrics, relative_mae_improvement
from water_intelligence.models.forecasting import fixed_origin_ridge_forecast
from water_intelligence.models.lstm_model import prepare_lstm_eval_sequences_corrected
from water_intelligence.models.splits import (
    TrainOnlyStandardImputerScaler,
    build_context_preserved_sequences,
    make_chronological_split_dates,
)
from water_intelligence.models.tabular import RidgeLinearModel


class TestModelsAndProtocols(unittest.TestCase):
    def test_chronological_split_boundaries_strict(self) -> None:
        dates = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(100)]
        split = make_chronological_split_dates(dates, train_ratio=0.70, val_ratio=0.15)
        self.assertEqual(len(split.train_dates), 70)
        self.assertEqual(len(split.val_dates), 15)
        self.assertEqual(len(split.test_dates), 15)
        self.assertLess(max(split.train_dates), min(split.val_dates))
        self.assertLess(max(split.val_dates), min(split.test_dates))
        self.assertEqual(len(set(split.train_dates) & set(split.test_dates)), 0)

    def test_context_preserved_sequence_alignment_keeps_all_20_test_days(self) -> None:
        prior = [[float(i)] for i in range(80)]
        eval_rows = [[float(80 + i)] for i in range(20)]
        eval_dates = [(date(2026, 3, 22) + timedelta(days=i)).isoformat() for i in range(20)]

        X_seq, y_target, aligned = prepare_lstm_eval_sequences_corrected(
            prior, eval_rows, eval_dates, lookback=7, target_col_idx=0
        )
        self.assertEqual(len(X_seq), 20)
        self.assertEqual(len(y_target), 20)
        self.assertEqual(aligned[0], "2026-03-22")
        self.assertEqual(aligned[-1], "2026-04-10")
        # First test prediction uses last 7 training observations [73..79]
        self.assertEqual([r[0] for r in X_seq[0]], [73.0, 74.0, 75.0, 76.0, 77.0, 78.0, 79.0])
        self.assertEqual(y_target[0], 80.0)

    def test_metrics_hand_computed_and_zero_mape_exclusion(self) -> None:
        # Errors: [1, -1, 2, 0] -> MAE = 1.0, RMSE = sqrt(6/4)=1.2247
        y_true = [10.0, 20.0, 0.0, 30.0]
        y_pred = [9.0, 21.0, -2.0, 30.0]
        m = compute_metrics(y_true, y_pred)
        self.assertEqual(m["n"], 4)
        self.assertAlmostEqual(m["mae_liters"], 1.0, places=4)
        self.assertAlmostEqual(m["rmse_liters"], round((6.0 / 4.0) ** 0.5, 2), places=2)
        # MAPE excludes actual=0.0 -> mean([1/10, 1/20, 0/30]) * 100 = 5.0%
        self.assertEqual(m["mape_excluded_zero_count"], 1)
        self.assertAlmostEqual(m["mape_percent"] or 0.0, 5.0, places=4)
        self.assertAlmostEqual(relative_mae_improvement(80.0, 100.0) or 0.0, 20.0, places=2)

    def test_train_only_scaler_ignores_test_outliers(self) -> None:
        X_train = [[10.0, 1.0], [20.0, None], [30.0, 3.0]]
        X_test = [[1000000.0, None]]
        scaler = TrainOnlyStandardImputerScaler().fit(X_train)
        # Median of [1.0, 3.0] is 2.0; mean of col 0 is 20.0 — unaffected by test transform
        means_before = list(scaler.means)
        medians_before = list(scaler.medians)
        scaler.transform(X_test)
        self.assertEqual(scaler.means, means_before)
        self.assertEqual(scaler.medians, medians_before)
        self.assertEqual(medians_before[1], 2.0)

    def test_fixed_origin_baselines_invariant_to_future_actuals(self) -> None:
        start = date(2025, 1, 1)
        series = {start + timedelta(days=i): 100.0 + i for i in range(30)}
        origin = (start + timedelta(days=19)).isoformat()

        mutated = copy.deepcopy(series)
        for i in range(20, 30):
            mutated[start + timedelta(days=i)] = 999999.0

        for model_name in ("naive_lag_1", "seasonal_naive_lag_7", "train_mean"):
            f_orig = fixed_origin_baseline(series, origin, 7, 110.0, model_name)
            f_mut = fixed_origin_baseline(mutated, origin, 7, 110.0, model_name)
            self.assertEqual(f_orig, f_mut, f"Future leakage detected in {model_name}!")

    def test_fixed_origin_ridge_invariant_to_future_actuals_and_weather(self) -> None:
        recs = load_csv_records(BASELINE_DIR / "hostel_a_baseline_100d.csv")
        fds = build_features(recs, "baseline_100d")
        fcols = tuple(c for c in fds.feature_columns if c not in {"rainfall_lag_1", "is_rainy_lag_1"})
        train_rows = [r for r in fds.rows[:80] if not r.has_missing_history]
        X_tr = [[r.features[c] for c in fcols] for r in train_rows]
        y_tr = [r.target for r in train_rows]
        model = RidgeLinearModel(alpha=10.0).fit(X_tr, y_tr)

        origin = "2026-03-21"
        origin_dt = date.fromisoformat(origin)
        series_orig = {date.fromisoformat(r["date"]): float(r["demand_liters"]) for r in recs}
        by_date_orig = {date.fromisoformat(r["date"]): r for r in recs}

        # Mutate ALL future demand and weather strictly after origin
        series_mut = dict(series_orig)
        by_date_mut = copy.deepcopy(by_date_orig)
        for d in series_mut:
            if d > origin_dt:
                series_mut[d] = 999999.0
                by_date_mut[d]["demand_liters"] = "999999"
                by_date_mut[d]["temperature_c"] = "55.0"

        f_orig = fixed_origin_ridge_forecast(model, series_orig, origin, 7, by_date_orig, fcols)
        f_mut = fixed_origin_ridge_forecast(model, series_mut, origin, 7, by_date_mut, fcols)
        self.assertEqual(f_orig, f_mut)
        self.assertEqual([d for d, _ in f_orig], ["2026-03-22", "2026-03-23", "2026-03-24", "2026-03-25", "2026-03-26", "2026-03-27", "2026-03-28"])

    def test_rolling_vs_fixed_origin_differ_when_actuals_move(self) -> None:
        start = date(2025, 1, 1)
        series = {start + timedelta(days=i): float(100 + i * 50) for i in range(20)}
        origin = (start + timedelta(days=10)).isoformat()
        eval_dates = [(start + timedelta(days=11 + h)).isoformat() for h in range(5)]

        rolling_preds = rolling_one_step_baseline(series, eval_dates, 100.0, "naive_lag_1")
        fixed_preds = [p for _, p in fixed_origin_baseline(series, origin, 5, 100.0, "naive_lag_1")]
        # h=1 matches (uses actual at origin); h>=2 diverges because rolling updates with actuals
        self.assertEqual(rolling_preds[0], fixed_preds[0])
        self.assertNotEqual(rolling_preds[1], fixed_preds[1])

    def test_generic_context_sequence_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_context_preserved_sequences([[1.0], [2.0]], [[3.0]], lookback=5)


if __name__ == "__main__":
    unittest.main()
