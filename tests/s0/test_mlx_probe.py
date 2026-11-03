import unittest

from bench.s0 import mlx_probe


class MetalExchangeTests(unittest.TestCase):
    def test_actual_device_contracts(self):
        results = mlx_probe.contracts()
        if all(r["status"] == "unavailable" for r in results):
            self.skipTest("Build S0 native probe and install optional dependencies")
        for result in results:
            with self.subTest(contract=result["name"]):
                self.assertEqual(result["status"], "pass", result)


if __name__ == "__main__":
    unittest.main()
