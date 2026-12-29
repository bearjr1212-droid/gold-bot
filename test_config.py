import os
import unittest

from config import load_settings


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        for key in ("DASHBOARD_HOST", "DASHBOARD_PORT", "ALLOW_NETWORK_DASHBOARD", "LOG_LEVEL", "MT5_DIR", "MT5_MQL5_ROOT"):
            os.environ.pop(key, None)
        s = load_settings()
        self.assertEqual(s.dashboard_host, "127.0.0.1")
        self.assertEqual(s.dashboard_port, 8765)
        self.assertFalse(s.allow_network_dashboard)

    def test_non_loopback_requires_opt_in(self):
        os.environ["DASHBOARD_HOST"] = "0.0.0.0"
        os.environ.pop("ALLOW_NETWORK_DASHBOARD", None)
        with self.assertRaises(ValueError):
            load_settings()
        os.environ["ALLOW_NETWORK_DASHBOARD"] = "true"
        s = load_settings()
        self.assertTrue(s.allow_network_dashboard)
        for key in ("DASHBOARD_HOST", "ALLOW_NETWORK_DASHBOARD"):
            os.environ.pop(key, None)

    def test_port_validation(self):
        os.environ["DASHBOARD_PORT"] = "80"
        with self.assertRaises(ValueError):
            load_settings()
        os.environ.pop("DASHBOARD_PORT", None)


if __name__ == "__main__":
    unittest.main()