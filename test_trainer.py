import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import model_integrity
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
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 130.0, 100.0, 100.0],
            "low": [95.0, 95.0, 90.0, 90.0],
        })
        atr_values = pd.Series([10.0] * 4)
        buy, sell, buy_resolved, sell_resolved, buy_exit, sell_exit = (
            trainer.triple_barrier_labels(
                frame["open"], frame["high"], frame["low"], atr_values,
                3, 1.5, 3.0,
            )
        )
        self.assertEqual(buy[0], 1)
        self.assertEqual(sell[0], 0)
        self.assertTrue(buy_resolved[0])
        self.assertAlmostEqual(float(buy_exit[0]), 130.0)

    def test_buy_stop(self):
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 100.0, 100.0, 100.0],
            "low": [95.0, 90.0, 85.0, 130.0],
        })
        atr_values = pd.Series([10.0] * 4)
        buy, _, buy_resolved, _, buy_exit, _ = trainer.triple_barrier_labels(
            frame["open"], frame["high"], frame["low"], atr_values,
            3, 1.5, 3.0,
        )
        self.assertEqual(buy[0], 0)
        self.assertTrue(buy_resolved[0])
        self.assertAlmostEqual(float(buy_exit[0]), 85.0)

    def test_sell_target(self):
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 100.0, 100.0, 100.0],
            "low": [95.0, 70.0, 130.0, 130.0],
        })
        atr_values = pd.Series([10.0] * 4)
        _, sell, _, sell_resolved, _, sell_exit = trainer.triple_barrier_labels(
            frame["open"], frame["high"], frame["low"], atr_values,
            3, 1.5, 3.0,
        )
        self.assertEqual(sell[0], 1)
        self.assertTrue(sell_resolved[0])
        self.assertAlmostEqual(float(sell_exit[0]), 70.0)

    def test_intrabar_stop_is_respected(self):
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0],
            "high": [100.0, 100.0, 100.0],
            "low": [95.0, 80.0, 90.0],
        })
        atr_values = pd.Series([10.0] * 3)
        buy, _, buy_resolved, _, buy_exit, _ = trainer.triple_barrier_labels(
            frame["open"], frame["high"], frame["low"], atr_values,
            2, 1.5, 3.0,
        )
        self.assertEqual(buy[0], 0)
        self.assertTrue(buy_resolved[0])
        self.assertAlmostEqual(float(buy_exit[0]), 85.0)

    def test_unresolved_is_not_a_negative_label(self):
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0],
            "high": [100.0, 105.0, 105.0],
            "low": [95.0, 95.0, 95.0],
        })
        atr_values = pd.Series([10.0] * 3)
        buy, _, buy_resolved, _, buy_exit, _ = trainer.triple_barrier_labels(
            frame["open"], frame["high"], frame["low"], atr_values,
            2, 1.5, 3.0,
        )
        self.assertEqual(buy[0], 0)
        self.assertFalse(buy_resolved[0])
        self.assertTrue(math.isnan(float(buy_exit[0])))

    def test_expiry_uses_next_open(self):
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 102.0, 102.0],
            "high": [100.0, 105.0, 102.0, 102.0],
            "low": [95.0, 95.0, 102.0, 102.0],
        })
        atr_values = pd.Series([10.0] * 4)
        buy, _, buy_resolved, _, buy_exit, _ = trainer.triple_barrier_labels(
            frame["open"], frame["high"], frame["low"], atr_values,
            2, 1.5, 3.0, include_expiry=True,
        )
        self.assertTrue(buy_resolved[0])
        self.assertEqual(int(buy[0]), 1)
        self.assertAlmostEqual(float(buy_exit[0]), 102.0)

    def test_adverse_gap_fills_at_open(self):
        frame = pd.DataFrame({
            "open": [100.0, 80.0, 80.0],
            "high": [100.0, 90.0, 80.0],
            "low": [95.0, 70.0, 80.0],
        })
        atr_values = pd.Series([10.0] * 3)
        buy, _, buy_resolved, _, buy_exit, _ = trainer.triple_barrier_labels(
            frame["open"], frame["high"], frame["low"], atr_values,
            2, 1.5, 3.0,
        )
        self.assertEqual(buy[0], 0)
        self.assertTrue(buy_resolved[0])
        self.assertAlmostEqual(float(buy_exit[0]), 80.0)

    def test_close_mode_uses_closes_not_intrabar_high_low(self):
        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0],
            "high": [100.0, 200.0, 100.0],
            "low": [95.0, 80.0, 100.0],
            "close": [100.0, 100.0, 100.0],
        })
        atr_values = pd.Series([10.0] * 3)
        buy, _, buy_resolved, _, buy_exit, _ = trainer.triple_barrier_labels(
            frame["open"], frame["close"], frame["close"], atr_values,
            1, 1.5, 3.0, intrabar=False, include_expiry=True,
        )
        self.assertTrue(buy_resolved[0])
        self.assertAlmostEqual(float(buy_exit[0]), 100.0)
        self.assertEqual(int(buy[0]), 0)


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
        self.assertEqual(X.shape[1], 10)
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
        self.assertEqual(X.shape[1], 10)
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

    def test_simulation_uses_actual_exit_prices_and_r_normalization(self):
        metrics = trainer.simulate_non_overlapping_trades(
            y_true=np.array([1, 0]),
            probabilities=np.array([0.9, 0.95]),
            event_rows=np.array([0, 30]),
            spread_prices=np.array([0.0, 0.0]),
            atr_prices=np.array([10.0, 10.0]),
            threshold=0.6,
            stop_r=1.5,
            target_r=3.0,
            slippage_price_per_side=0.0,
            commission_r_per_roundtrip=0.0,
            horizon_bars=24,
            entry_prices=np.array([100.0, 100.0]),
            exit_prices=np.array([130.0, 110.0]),
            directions=np.array([1.0, -1.0]),
        )
        self.assertEqual(metrics["trades"], 2)
        self.assertAlmostEqual(metrics["total_net_r"], 2.0 - 10.0 / 15.0)

    def test_simulation_adverse_gap_worse_than_one_r(self):
        metrics = trainer.simulate_non_overlapping_trades(
            y_true=np.array([0]),
            probabilities=np.array([0.95]),
            event_rows=np.array([0]),
            spread_prices=np.array([0.0]),
            atr_prices=np.array([10.0]),
            threshold=0.6,
            stop_r=1.5,
            target_r=3.0,
            slippage_price_per_side=0.0,
            commission_r_per_roundtrip=0.0,
            horizon_bars=24,
            entry_prices=np.array([100.0]),
            exit_prices=np.array([80.0]),
            directions=np.array([1.0]),
        )
        self.assertAlmostEqual(metrics["total_net_r"], -20.0 / 15.0)
        self.assertLess(metrics["total_net_r"], -1.0)

    def test_calibration_error_is_zero_for_perfect_calibration(self):
        y = np.array([0, 0, 1, 1])
        probabilities = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertEqual(trainer.expected_calibration_error(y, probabilities), 0.0)


class LeakageAndExportTests(unittest.TestCase):
    def test_chronological_split_purges_overlap(self):
        X = np.arange(100).reshape(-1, 1).astype(np.float32)
        y = (np.arange(100) % 2).astype(np.int64)
        event_rows = np.arange(100) * 2
        X_train, X_test, y_train, y_test, test_indices = trainer.chronological_split(
            X, y, 0.20, event_rows=event_rows, purge_bars=24
        )
        self.assertEqual(len(X_train), 68)
        self.assertEqual(len(X_test), 20)
        self.assertEqual(test_indices[0], 80)
        self.assertEqual(X_test[0, 0], 80)
        self.assertLess(event_rows[67], event_rows[80] - 24)
        self.assertNotIn(68, np.concatenate([np.arange(len(X_train)), test_indices]))

    def test_cost_expectancy_uses_risk_normalized_returns(self):
        y = np.array([1, 0])
        probabilities = np.array([0.9, 0.9])
        no_cost = trainer.cost_adjusted_expectancy(
            y, probabilities, 0.60, 3.0, 1.5, 0.0
        )
        with_cost = trainer.cost_adjusted_expectancy(
            y, probabilities, 0.60, 3.0, 1.5, 0.02
        )
        self.assertAlmostEqual(no_cost, 0.5)
        self.assertAlmostEqual(with_cost, 0.48)

    def test_export_classifier_has_single_probability_output(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(300, 10))
        y = (X[:, 0] + rng.normal(scale=0.7, size=300) > 0).astype(int)
        model = trainer.make_calibrated_classifier(
            X, y, quick=True, chronological=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calibrated.onnx"
            trainer.export_onnx(model, path)
            trainer.validate_onnx_contract(path)
            import onnxruntime as ort

            session = ort.InferenceSession(path.read_bytes())
            self.assertEqual(len(session.get_outputs()), 1)
            output = session.run(
                None, {session.get_inputs()[0].name: np.zeros((4, 10), dtype=np.float32)}
            )[0]
            self.assertEqual(output.shape, (4, 1))
            self.assertTrue(np.isfinite(output).all())

    def test_export_rejects_evaluation_only_feature_subset(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(100, 10))
        y = (np.arange(100) % 2).astype(int)
        model = trainer.make_model("classifier").fit(X[:, :8], y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "subset.onnx"
            with self.assertRaisesRegex(ValueError, "ten-feature"):
                trainer.export_onnx(model, path)

    def test_build_features_month_filter_keeps_continuous_features(self):
        rng = np.random.default_rng(9)
        count = 800
        timestamps = pd.date_range(
            "2023-01-01", periods=count, freq="D"
        )
        close = 2000 + np.cumsum(rng.normal(0.01, 1.0, count))
        open_values = np.r_[close[0], close[:-1]]
        high = np.maximum(open_values, close) + rng.uniform(0.2, 1.5, count)
        low = np.minimum(open_values, close) - rng.uniform(0.2, 1.5, count)
        df = pd.DataFrame({
            "timestamp": timestamps,
            "open": open_values,
            "high": high,
            "low": low,
            "close": close,
            "spread": rng.uniform(0.05, 0.4, count),
        })
        kwargs = dict(
            fast_period=21,
            slow_period=50,
            rsi_period=14,
            atr_period=14,
            max_spread=0.60,
            horizon=24,
            candidate_mode="all",
            history_months=24,
            include_validation_data=True,
        )
        X_all, y_all, val_all = trainer.build_features(
            df, month_step=1, **kwargs
        )
        X_step, y_step, val_step = trainer.build_features(
            df, month_step=12, **kwargs
        )
        self.assertLess(len(X_step), len(X_all))
        all_by_row = {
            int(row): index for index, row in enumerate(val_all[:, 0])
        }
        self.assertGreater(len(val_step), 0)
        for index, row in enumerate(val_step[:, 0].astype(np.int64)):
            source = all_by_row[int(row)]
            np.testing.assert_allclose(
                X_step[index], X_all[source], rtol=0, atol=0
            )
            self.assertEqual(int(y_step[index]), int(y_all[source]))


class ExportArtifactTests(unittest.TestCase):
    def test_export_writes_manifest(self):
        import tempfile

        from sklearn.linear_model import LinearRegression

        X = np.arange(100).reshape(-1, 10) + np.arange(10)
        y = np.arange(10) * 3
        model = LinearRegression().fit(X[:10], y[:10])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.onnx"
            trainer.export_onnx(model, path)
            self.assertTrue(path.is_file())
            manifest = Path(tmp) / "ONNX_MANIFEST.json"
            self.assertTrue(manifest.is_file())
            problems = model_integrity.verify_manifest(tmp, manifest)
            self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
