import importlib.util
import http.client
import json
import sys
import threading
import types
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.modules.setdefault(
    "MetaTrader5",
    types.SimpleNamespace(
        ORDER_TYPE_BUY=0,
        ORDER_TYPE_SELL=1,
        TRADE_ACTION_DEAL=1,
        ORDER_TIME_GTC=0,
        ORDER_FILLING_IOC=1,
        TRADE_RETCODE_DONE=10009,
        TRADE_RETCODE_DONE_PARTIAL=10010,
    ),
)
spec = importlib.util.spec_from_file_location("web_app", ROOT / "web_app.py")
web_app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web_app)


class WebDashboardContractTests(unittest.TestCase):
    def test_dashboard_is_loopback_only_and_has_protected_order_flow(self):
        source = (ROOT / "web_app.py").read_text(encoding="utf-8")
        self.assertIn('DashboardServer(("127.0.0.1", args.port)', source)
        self.assertIn('"/api/kill-switch"', source)
        self.assertIn('"/api/order"', source)
        self.assertIn('body.get("confirmed") is not True', source)
        self.assertIn("build_market_order_request(", source)

    def test_web_ui_starts_with_order_switch_locked(self):
        self.assertIn("let orderLocked = true;", web_app.PAGE)
        self.assertIn("Stop distance (price units)", web_app.PAGE)
        self.assertIn("Target distance (price units)", web_app.PAGE)

    def test_local_dashboard_serves_page_and_rejects_order_while_locked(self):
        server = web_app.DashboardServer(("127.0.0.1", 0), web_app.Handler)
        server.kill_switch_enabled = True
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            port = server.server_port
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            connection.request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})
            page = connection.getresponse()
            self.assertEqual(page.status, 200)
            self.assertIn("GoldSwing MT5".encode(), page.read())

            body = json.dumps({
                "confirmed": True,
                "symbol": "XAUUSD",
                "type": "buy",
                "volume": 0.01,
                "sl_distance": 2.0,
                "tp_distance": 4.0,
            })
            connection.request(
                "POST",
                "/api/order",
                body=body,
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
            )
            response = connection.getresponse()
            self.assertEqual(response.status, 423)
            self.assertIn("kill switch", response.read().decode().lower())

            connection.request("GET", "/", headers={"Host": "attacker.invalid"})
            rejected = connection.getresponse()
            self.assertEqual(rejected.status, 403)
            connection.close()
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
