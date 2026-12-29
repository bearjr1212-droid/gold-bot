import argparse
import json
import unittest

import numpy as np

import train_gold_onnx as trainer
import tune_gold_model as tuner


class TunerTests(unittest.TestCase):
    def test_chronological_holdout_rows_purges_overlap(self):
        event_rows = np.arange(200)
        selection_rows, holdout_rows = tuner.chronological_holdout_rows(
            event_rows, 0.20, 24
        )
        self.assertEqual(int(holdout_rows[0]), 160)
        self.assertLess(
            int(event_rows[selection_rows[-1]]),
            int(event_rows[holdout_rows[0]]) - 24,
        )
        self.assertEqual(len(selection_rows), 136)

    def test_resolve_spread_prices_prefers_csv(self):
        spread = np.array([0.0, 0.0, 0.4])
        resolved, source = trainer.resolve_spread_prices(spread, 0.35)
        self.assertEqual(source, "csv")
        np.testing.assert_array_equal(resolved, spread)

    def test_resolve_spread_prices_uses_assumption_for_zero_csv(self):
        spread = np.zeros(5)
        resolved, source = trainer.resolve_spread_prices(spread, 0.35)
        self.assertEqual(source, "assumed")
        np.testing.assert_array_equal(resolved, np.full(5, 0.35))

    def test_resolve_spread_prices_disabled_without_assumption(self):
        spread = np.zeros(5)
        resolved, source = trainer.resolve_spread_prices(spread, 0.0)
        self.assertEqual(source, "none")
        np.testing.assert_array_equal(resolved, spread)

    def test_walk_forward_report_is_json_safe_without_self_cycle(self):
        rng = np.random.default_rng(0)
        n = 240
        X = rng.normal(size=(n, 10)).astype(np.float32)
        y = (X[:, 0] + rng.normal(scale=1.0, size=n) > 0).astype(int)
        dataset = tuner.Dataset(
            X=X,
            y=y,
            event_rows=np.arange(n) * 2,
            spread=np.full(n, 0.35),
            atr=np.full(n, 1.0),
            entry=np.full(n, 100.0),
            exit=np.full(n, 100.0),
            direction=np.ones(n),
            target_hit=np.zeros(n),
            spread_source="assumed",
        )
        args = argparse.Namespace(
            threshold=0.60,
            folds=2,
            min_trades=0,
            quick=True,
            calibrate=False,
            slippage_per_side=0.0,
            commission_r=0.0,
        )
        report = tuner.evaluate_walk_forward(
            dataset,
            {"model_type": "regressor"},
            args,
            np.arange(n),
            horizon=24,
            sl=1.5,
            tp=3.0,
        )
        json.dumps(report)
        self.assertTrue(np.isfinite(report["walk_forward_mean_auc"]))


if __name__ == "__main__":
    unittest.main()