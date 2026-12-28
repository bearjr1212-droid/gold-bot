import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

from mt5_control_lock import acquire_terminal_lock, release_terminal_lock

fake_mt5 = types.SimpleNamespace(
    ORDER_TYPE_BUY=0,
    ORDER_TYPE_SELL=1,
    TRADE_ACTION_DEAL=1,
    ORDER_TIME_GTC=0,
    ORDER_FILLING_FOK=0,
    ORDER_FILLING_IOC=1,
    ORDER_FILLING_RETURN=2,
    SYMBOL_TRADE_EXECUTION_MARKET=2,
    SYMBOL_FILLING_FOK=1,
    SYMBOL_FILLING_IOC=2,
    TRADE_RETCODE_DONE=10009,
    TRADE_RETCODE_DONE_PARTIAL=10010,
)
sys.modules.setdefault("MetaTrader5", fake_mt5)
spec = importlib.util.spec_from_file_location(
    "mt5_bridge", Path(__file__).with_name("mt5_bridge.py")
)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class MarketOrderValidationTests(unittest.TestCase):
    def setUp(self):
        self.symbol = types.SimpleNamespace(
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            point=0.01,
            trade_tick_size=0.01,
            digits=2,
            trade_stops_level=10,
            trade_exemode=fake_mt5.SYMBOL_TRADE_EXECUTION_MARKET,
            filling_mode=fake_mt5.SYMBOL_FILLING_IOC,
        )
        self.tick = types.SimpleNamespace(bid=2000.00, ask=2000.20)

    def request(self, direction="buy", volume=0.02, sl=2.0, tp=4.0):
        return bridge.build_market_order_request(
            "XAUUSD", direction, volume, sl, tp, self.symbol, self.tick
        )

    def test_buy_has_protective_prices_rounded_to_tick(self):
        order = self.request()
        self.assertEqual(order["sl"], 1998.20)
        self.assertEqual(order["tp"], 2004.20)

    def test_sell_has_protective_prices(self):
        order = self.request(direction="sell")
        self.assertEqual(order["sl"], 2002.00)
        self.assertEqual(order["tp"], 1996.00)

    def test_market_order_uses_supported_ioc_fill_policy(self):
        self.assertEqual(
            self.request()["type_filling"],
            fake_mt5.ORDER_FILLING_IOC,
        )

    def test_market_order_falls_back_to_fok_when_ioc_is_not_supported(self):
        self.symbol.filling_mode = fake_mt5.SYMBOL_FILLING_FOK
        self.assertEqual(
            self.request()["type_filling"],
            fake_mt5.ORDER_FILLING_FOK,
        )

    def test_non_market_execution_uses_return_fill_policy(self):
        self.symbol.trade_exemode = 0
        self.symbol.filling_mode = 0
        self.assertEqual(
            self.request()["type_filling"],
            fake_mt5.ORDER_FILLING_RETURN,
        )

    def test_market_order_rejects_missing_supported_fill_policy(self):
        self.symbol.filling_mode = 0
        with self.assertRaisesRegex(ValueError, "does not support"):
            self.request()

    def test_invalid_volume_step_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            self.request(volume=0.015)

    def test_order_must_include_positive_stop_and_target_distances(self):
        with self.assertRaisesRegex(ValueError, "stop-loss distance"):
            self.request(sl=0)

    def test_stops_must_meet_broker_minimum(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            self.request(sl=0.05)

    def test_rounding_cannot_collapse_a_stop_onto_entry(self):
        self.symbol.trade_stops_level = 0
        with self.assertRaisesRegex(ValueError, "correct side"):
            self.request(sl=0.001)

    def test_invalid_side_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "type must"):
            self.request(direction="hold")

    def test_ea_kill_switch_file_fails_safe_and_can_unlock(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            fake_mt5.terminal_info = lambda: types.SimpleNamespace(
                data_path=temporary_directory
            )
            bridge.write_ea_kill_switch(fake_mt5, True)
            path = Path(temporary_directory) / "MQL5" / "Files" / "GoldBotKillSwitch.txt"
            self.assertEqual(path.read_text(encoding="ascii"), "LOCKED")
            bridge.write_ea_kill_switch(fake_mt5, False)
            state = path.read_text(encoding="ascii").split(":")
            self.assertEqual(state[0], "ENABLED")
            self.assertTrue(state[1].isdigit())

    def test_only_one_controller_can_lock_a_terminal(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            fake_mt5.terminal_info = lambda: types.SimpleNamespace(
                data_path=temporary_directory
            )
            first = acquire_terminal_lock(fake_mt5)
            try:
                with self.assertRaisesRegex(RuntimeError, "already owns"):
                    acquire_terminal_lock(fake_mt5)
            finally:
                release_terminal_lock(first)
            second = acquire_terminal_lock(fake_mt5)
            release_terminal_lock(second)


if __name__ == "__main__":
    unittest.main()
