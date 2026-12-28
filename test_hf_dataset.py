import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import load_from_disk

from prepare_hf_market_data import normalize_row, prepare_symbol


class HuggingFaceDatasetTests(unittest.TestCase):
    def test_normalizes_hf_ohlc_row_without_fabricating_spread(self):
        candle = normalize_row({
            "Time": "2024-01-02 12:15:00",
            "Open": 2050.0,
            "High": 2052.0,
            "Low": 2048.0,
            "Close": 2051.0,
        })
        self.assertEqual(candle["open"], 2050.0)
        self.assertTrue(candle["timestamp"].startswith("2024-01-02T12:15:00"))
        self.assertNotIn("spread", candle)

    def test_rejects_impossible_candles(self):
        with self.assertRaisesRegex(ValueError, "high is below"):
            normalize_row({
                "Date": "2024-01-02 12:15:00",
                "Open": 2050.0,
                "High": 2049.0,
                "Low": 2048.0,
                "Close": 2051.0,
            })

    def test_streams_source_rows_to_csv_arrow_and_provenance(self):
        source = iter([
            {
                "Date": "2024-01-02 12:15:00",
                "Open": 2050,
                "High": 2052,
                "Low": 2048,
                "Close": 2051,
            },
            {
                "Date": "2024-01-02 12:30:00",
                "Open": 2051,
                "High": 2053,
                "Low": 2050,
                "Close": 2052,
            },
        ])
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch("datasets.load_dataset", return_value=source):
                count = prepare_symbol(
                    "example/gold",
                    "abc123",
                    "gold-jsonl",
                    "XAUUSD",
                    "M1",
                    5_000_000,
                    Path(temporary_directory),
                )
            self.assertEqual(count, 2)
            csv_path = Path(temporary_directory) / "XAUUSD_M1.csv"
            self.assertEqual(len(csv_path.read_text(encoding="utf-8").splitlines()), 3)
            arrow = load_from_disk(
                str(Path(temporary_directory) / "XAUUSD_M1_dataset")
            )
            self.assertEqual(len(arrow), 2)
            provenance = json.loads(
                (Path(temporary_directory) / "XAUUSD_M1.provenance.json")
                .read_text(encoding="utf-8")
            )
            self.assertEqual(provenance["rows_written"], 2)
            self.assertFalse(provenance["spread_available"])


if __name__ == "__main__":
    unittest.main()
