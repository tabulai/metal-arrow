"""Exercise the report reader on the checked-in 16M-row physical measurement."""
import json
import unittest

from bench.polars_relational.baseline import ROOT
from bench.polars_relational.verify_engine import verify


class EngineReportTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "bench/results/polars-engine/m4-max-2026-11-23-star-16m-pr.json"
        self.report = json.loads(path.read_text())

    def test_complete_report_checks_all_pairs(self):
        result = verify(self.report)
        self.assertEqual(result["blocks"], 5)
        self.assertFalse(result["provenance_gaps"])
        for regime in ("first", "repeated"):
            for sample in self.report["samples"]:
                if sample["regime"] == regime:
                    sample["elapsed_ms"] = {"lazy": 8, "fused": 1, "engine": 2}[sample["mode"]]
        self.assertEqual(verify(self.report)["timings"]["first"]["median_paired_stock_over_engine"], 4)

    def test_direct_results_do_not_qualify_engine(self):
        self.report["samples"] = [s for s in self.report["samples"] if s["mode"] != "engine"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(self.report)

    def test_outputs_and_timed_gpu_dispatches_must_match(self):
        sample = next(s for s in self.report["samples"] if s["mode"] == "engine")
        with self.subTest("CPU fallback"):
            sample["engine_execution"]["backend"] = "polars"
            with self.assertRaisesRegex(ValueError, "delegated"):
                verify(self.report)
            sample["engine_execution"]["backend"] = "metal"
        with self.subTest("no actual dispatch"):
            sample["native_counters"]["gpu_dispatches"] = 0
            with self.assertRaisesRegex(ValueError, "dispatch"):
                verify(self.report)
            sample["native_counters"]["gpu_dispatches"] = 2
        with self.subTest("mismatched result"):
            sample["verification"]["output_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "ordered result"):
                verify(self.report)


if __name__ == "__main__":
    unittest.main()
