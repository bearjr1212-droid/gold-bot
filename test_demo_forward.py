import unittest

import pandas as pd

from analyze_demo_forward import analyze_demo_log


class DemoForwardReportTests(unittest.TestCase):
    def test_report_includes_costs_drawdown_and_failed_attempts(self):
        frame = pd.DataFrame([
            {
                "timestamp": "2026-01-01T10:00:00Z",
                "execution_status": "filled",
                "gross_pnl": 120,
                "commission": -4,
                "swap": 0,
                "spread_cost": 2,
                "slippage_cost": 1,
            },
            {
                "timestamp": "2026-01-02T10:00:00Z",
                "execution_status": "rejected",
                "gross_pnl": None,
                "commission": None,
                "swap": None,
                "spread_cost": None,
                "slippage_cost": None,
                "failure_reason": "invalid stops",
            },
            {
                "timestamp": "2026-01-03T10:00:00Z",
                "execution_status": "filled",
                "gross_pnl": -70,
                "commission": -4,
                "swap": -1,
                "spread_cost": 2,
                "slippage_cost": 3,
            },
        ])
        report = analyze_demo_log(frame, 1000, pnl_basis="mid_price")
        self.assertEqual(report["filled_or_partial"], 2)
        self.assertEqual(report["rejected"], 1)
        self.assertEqual(report["net_pnl"], 33)
        self.assertEqual(report["max_drawdown"], 80)
        self.assertEqual(report["failure_rows"][0]["failure_reason"], "invalid stops")

    def test_broker_fill_pnl_does_not_double_count_spread_and_slippage(self):
        frame = pd.DataFrame([{
            "timestamp": "2026-01-01T10:00:00Z",
            "execution_status": "filled",
            "gross_pnl": 100,
            "commission": -4,
            "swap": -1,
            "spread_cost": 2,
            "slippage_cost": 3,
        }])
        report = analyze_demo_log(frame, 1000)
        self.assertEqual(report["net_pnl"], 95)
        self.assertTrue(report["spread_slippage_embedded_in_gross_pnl"])

    def test_requires_execution_cost_columns(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            analyze_demo_log(pd.DataFrame([{"timestamp": "2026-01-01"}]), 1000)


if __name__ == "__main__":
    unittest.main()
