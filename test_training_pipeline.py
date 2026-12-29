import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import train_gold_onnx as trainer


class TrainingPipelineTests(unittest.TestCase):
    def _synthetic_frame(self, count=12000):
        rng = np.random.default_rng(123)
        timestamps = pd.date_range(
            "2024-01-01", periods=count, freq="15min", tz="UTC"
        )
        close = 2000 + np.cumsum(rng.normal(0.01, 1.0, count))
        open_values = np.r_[close[0], close[:-1]]
        high = np.maximum(open_values, close) + rng.uniform(0.2, 1.5, count)
        low = np.minimum(open_values, close) - rng.uniform(0.2, 1.5, count)
        return pd.DataFrame({
            "timestamp": timestamps,
            "open": open_values,
            "high": high,
            "low": low,
            "close": close,
            "spread": rng.uniform(0.05, 0.4, count),
        })

    def test_final_model_retrains_on_all_data_and_preserves_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv = tmp_path / "synthetic.csv"
            self._synthetic_frame().to_csv(csv, index=False)
            out = tmp_path / "model.onnx"
            report = tmp_path / "validation.json"
            argv = [
                "train_gold_onnx.py",
                "--csv", str(csv),
                "--out", str(out),
                "--validation-report", str(report),
                "--walk-folds", "2",
                "--test-fraction", "0.10",
                "--quick",
                "--calibrate",
                "--assumed-spread-usd", "0.35",
            ]
            with mock.patch.object(sys, "argv", argv):
                trainer.main()

            self.assertTrue(out.is_file())
            trainer.validate_onnx_contract(out)
            metadata = json.loads(out.with_suffix(".json").read_text())
            self.assertTrue(metadata["trained_on_all_data"])
            self.assertFalse(metadata["resolved_only_labels"])
            self.assertTrue(metadata["include_expiry_exits"])
            self.assertIn("holdout_metrics", metadata)
            self.assertIn("brier_score", metadata["holdout_metrics"])
            report_data = json.loads(report.read_text())
            self.assertFalse(report_data["resolved_only_labels"])
            self.assertTrue(report_data["include_expiry_exits"])
            self.assertEqual(report_data["purge_bars"], 24)


if __name__ == "__main__":
    unittest.main()