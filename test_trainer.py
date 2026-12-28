import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


spec = importlib.util.spec_from_file_location(
    "trainer", Path(__file__).with_name("train_gold_onnx.py")
)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


class TripleBarrierTests(unittest.TestCase):
    def test_buy_target(self):
        close = pd.Series([100, 130, 80, 80, 80])
        atr_values = pd.Series([10.0] * 5)
        buy, sell = trainer.triple_barrier_labels(
            close, atr_values, 3, 1.5, 3.0
        )
        self.assertEqual(buy[0], 1)
        self.assertEqual(sell[0], 0)

    def test_buy_stop(self):
        close = pd.Series([100, 90, 85, 130, 130])
        atr_values = pd.Series([10.0] * 5)
        buy, _ = trainer.triple_barrier_labels(
            close, atr_values, 3, 1.5, 3.0
        )
        self.assertEqual(buy[0], 0)

    def test_sell_target(self):
        close = pd.Series([100, 70, 130, 130, 130])
        atr_values = pd.Series([10.0] * 5)
        _, sell = trainer.triple_barrier_labels(
            close, atr_values, 3, 1.5, 3.0
        )
        self.assertEqual(sell[0], 1)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        count = 3000
        timestamps = pd.date_range(
            "2024-01-01", periods=count, freq="15min", tz="UTC"
        )
        close = 2000 + np.cumsum(rng.normal(0.01, 1.0, count))
        open_values = np.r_[close[0], close[:-1]]
        high = np.maximum(open_values, close) + rng.uniform(0.2, 1.5, count)
        low = np.minimum(open_values, close) - rng.uniform(0.2, 1.5, count)
        spread = rng.uniform(0.05, 0.6, count)
        self.df = pd.DataFrame({
            "timestamp": timestamps,
            "open": open_values,
            "high": high,
            "low": low,
            "close": close,
            "spread": spread,
        })

    def test_feature_shape_and_labels(self):
        X, y = trainer.build_features(
            self.df, 21, 50, 14, 14, 0.60
        )
        self.assertEqual(X.shape[1], 6)
        self.assertEqual(X.shape[0], y.shape[0])
        self.assertTrue(np.isfinite(X).all())
        self.assertTrue(set(np.unique(y)).issubset({0, 1}))

    def test_missing_column(self):
        bad = self.df.drop(columns=["close"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_gold_test.csv"
            bad.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                trainer.load_data(path)

    def test_mt5_timestamp_format(self):
        frame = self.df.iloc[:500].copy()
        frame["timestamp"] = frame["timestamp"].dt.strftime("%Y.%m.%d %H:%M")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "XAUUSD_M15.csv"
            frame.to_csv(path, index=False)
            loaded = trainer.load_data(path)
        self.assertEqual(len(loaded), 500)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(loaded["timestamp"]))

    def test_feature_shape_and_labels_nonempty(self):
        X, y = trainer.build_features(
            self.df, 21, 50, 14, 14, 0.60
        )
        self.assertEqual(X.shape[1], 6)
        self.assertGreater(X.shape[0], 0)
        self.assertEqual(X.shape[0], y.shape[0])
        self.assertTrue(np.isfinite(X).all())
        self.assertTrue(set(np.unique(y)).issubset({0, 1}))


class WindowTests(unittest.TestCase):
    def test_quarterly_24_month_selection(self):
        timestamps = pd.date_range(
            "2024-01-01", "2026-01-31", freq="1D", tz="UTC"
        )
        df = pd.DataFrame({
            "timestamp": timestamps,
            "close": np.arange(len(timestamps), dtype=float),
        })
        window = trainer.select_training_window(
            df, days=7, history_months=24, month_step=3
        )
        selected_periods = sorted(
            set(window["timestamp"].dt.to_period("M").astype(str))
        )
        latest_period = df["timestamp"].max().to_period("M")
        expected = [
            str((latest_period - offset).to_timestamp().to_period("M"))
            for offset in range(0, 25, 3)
            if latest_period.ordinal - (latest_period - offset).ordinal <= 24
        ]
        self.assertEqual(selected_periods, sorted(set(expected)))


class WalkForwardTests(unittest.TestCase):
    def test_walk_forward_splits_are_chronological(self):
        X = np.arange(300).reshape(-1, 1).astype(np.float32)
        y = (np.arange(300) % 2).astype(np.int64)
        splits = trainer.walk_forward_splits(X, y, 3)
        self.assertEqual(len(splits), 3)
        for X_train, X_test, y_train, y_test, test_indices in splits:
            self.assertLess(len(X_train), len(X))
            self.assertGreater(len(X_test), 0)
            self.assertEqual(len(test_indices), len(X_test))
            self.assertEqual(X_train[-1][0] < X_test[0][0], True)

    def test_walk_forward_purges_overlapping_label_horizon(self):
        X = np.arange(600).reshape(-1, 1).astype(np.float32)
        y = (np.arange(600) % 2).astype(np.int64)
        event_rows = np.arange(600) * 2
        splits = trainer.walk_forward_splits(
            X, y, 3, event_rows=event_rows, purge_bars=24
        )
        self.assertEqual(len(splits), 3)
        for X_train, X_test, _, _, test_indices in splits:
            first_test_row = event_rows[test_indices[0]]
            self.assertLess(event_rows[int(X_train[-1][0])], first_test_row - 24)

    def test_walk_forward_refuses_to_silently_drop_folds(self):
        X = np.arange(60).reshape(-1, 1).astype(np.float32)
        y = (np.arange(60) % 2).astype(np.int64)
        with self.assertRaisesRegex(ValueError, "of 3 walk-forward folds"):
            trainer.walk_forward_splits(X, y, 3)

    def test_cost_adjusted_expectancy_penalizes_round_trip_cost(self):
        y = np.array([1, 0, 1, 0])
        probabilities = np.array([0.9, 0.8, 0.7, 0.2])
        without_cost = trainer.cost_adjusted_expectancy(
            y, probabilities, 0.60, 3.0, 1.5, 0.0
        )
        with_cost = trainer.cost_adjusted_expectancy(
            y, probabilities, 0.60, 3.0, 1.5, 0.02
        )
        self.assertLess(with_cost, without_cost)

    def test_non_overlapping_simulation_applies_costs_and_drawdown(self):
        metrics = trainer.simulate_non_overlapping_trades(
            y_true=np.array([1, 0, 0]),
            probabilities=np.array([0.9, 0.8, 0.95]),
            event_rows=np.array([0, 1, 30]),
            spread_prices=np.array([0.2, 0.2, 0.2]),
            atr_prices=np.array([2.0, 2.0, 2.0]),
            threshold=0.6,
            stop_r=1.5,
            target_r=3.0,
            slippage_price_per_side=0.05,
            commission_r_per_roundtrip=0.01,
            horizon_bars=24,
        )
        self.assertEqual(metrics["trades"], 2)
        self.assertGreater(metrics["total_cost_r"], 0)
        self.assertGreater(metrics["max_drawdown_r"], 0)

    def test_calibration_error_is_zero_for_perfect_calibration(self):
        y = np.array([0, 0, 1, 1])
        probabilities = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertEqual(trainer.expected_calibration_error(y, probabilities), 0.0)


if __name__ == "__main__":
    unittest.main()
