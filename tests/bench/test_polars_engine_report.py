"""Check the report reader without using synthetic timings as hardware evidence."""
from copy import deepcopy
import gzip
import json
import unittest

from bench.polars_relational.baseline import ROOT
from bench.polars_relational.verify_engine import verify


class EngineReportTests(unittest.TestCase):
    def setUp(self):
        # This archived physical run predates MetalEngine.
        path = ROOT / "bench/results/polars-relational/m4-max-2026-11-06-fused-import.json.gz"
        with gzip.open(path, "rt") as data:
            self.report = json.load(data)
        self.report["samples"] = [s for s in self.report["samples"] if s["block"] == 1
                                  and s["version"] == "1.44.2" and s["mode"] in ("lazy", "fused")]

    def add_mock_engine_samples(self):
        for sample in self.report["samples"].copy():
            if sample["mode"] == "fused":
                self.report["samples"].append({**deepcopy(sample), "mode": "engine",
                                               "engine_execution": {"backend": "metal"}})

    def test_direct_results_do_not_qualify_engine(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(self.report)

    def test_engine_report_checks_receipts_and_raw_paired_samples(self):
        self.add_mock_engine_samples()
        for sample in self.report["samples"]:
            sample["elapsed_ms"] = {"lazy": 8, "fused": 1, "engine": 2}[sample["mode"]]
        result = verify(self.report)
        self.assertEqual(result["blocks"], 1)
        self.assertEqual(result["timings"]["first"]["median_paired_stock_over_engine"], 4)
        self.assertTrue(result["provenance_gaps"])  # older report layout
        self.report["requested_star_blocks"] = 2
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(self.report)

    def test_outputs_and_timed_gpu_dispatches_must_match(self):
        self.add_mock_engine_samples()
        sample = self.report["samples"][-1]
        with self.subTest("CPU fallback"):
            sample["engine_execution"]["backend"] = "polars"
            with self.assertRaisesRegex(ValueError, "delegated"):
                verify(self.report)
            sample["engine_execution"]["backend"] = "metal"
        with self.subTest("no actual dispatch"):
            sample["native_counters"]["gpu_dispatches"] = 0
            with self.assertRaisesRegex(ValueError, "dispatch"):
                verify(self.report)
            sample["native_counters"]["gpu_dispatches"] = 1
        with self.subTest("mismatched result"):
            sample["verification"]["output_sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "ordered result"):
                verify(self.report)


if __name__ == "__main__":
    unittest.main()
