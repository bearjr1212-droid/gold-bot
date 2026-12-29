import unittest

from retry import retry


class RetryTests(unittest.TestCase):
    def test_succeeds_after_retry(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return "ok"

        self.assertEqual(retry(flaky, attempts=3, base_delay=0), "ok")
        self.assertEqual(calls["n"], 3)

    def test_exhausts_attempts(self):
        def always():
            raise RuntimeError("always")

        with self.assertRaises(RuntimeError):
            retry(always, attempts=2, base_delay=0)
        with self.assertRaises(ValueError):
            retry(lambda: None, attempts=0)


if __name__ == "__main__":
    unittest.main()