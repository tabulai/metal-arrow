"""Exercise the report reader on the checked-in 16M-row physical measurements."""
from importlib.util import find_spec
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

    def test_each_revenue_variant_requires_its_own_results_and_dispatch(self):
        for query in ("revenue", "orders_revenue"):
            with self.subTest(query=query):
                path = ROOT / f"bench/results/polars-engine/m4-max-2026-11-23-{query}-16m.json"
                report = json.loads(path.read_text())
                result = verify(report)
                self.assertEqual(result["blocks"], 5)
                self.assertTrue(result["physical_engine_dispatch_verified"])
                self.assertNotIn("physical_engine_and_direct_dispatch_verified", result)
                self.assertEqual(result["query"], query)
                sample = next(s for s in report["samples"] if s["mode"] == "engine")
                sample["native_counters"]["gpu_dispatches"] = 0
                with self.assertRaisesRegex(ValueError, "dispatch"):
                    verify(report)
                sample["native_counters"]["gpu_dispatches"] = 2
                sample["verification"]["output_sha256"] = report["oracle"]["output_sha256"]["star"]
                with self.assertRaisesRegex(ValueError, "ordered result"):
                    verify(report)
                sample["workload"] = "star"
                with self.assertRaisesRegex(ValueError, "unexpected trial"):
                    verify(report)

    @unittest.skipUnless(find_spec("polars"), "requires Polars")
    def test_revenue_query_and_oracle_match_on_chunked_inputs(self):
        from bench.polars_relational import fixture, queries

        fact, dim = fixture.make_frames("smoke")
        oracle = fixture.build_oracle("smoke", fact, dim)
        for query, names in (("revenue", ["region_id", "revenue"]),
                             ("orders_revenue", ["region_id", "orders", "revenue"])):
            with self.subTest(query=query):
                stock = queries.lazy_query(fact, dim, query).collect()
                self.assertEqual(stock.columns, names)
                self.assertIsNone(stock.rows()[-1][0])
                self.assertEqual(oracle.verify(query, stock)["output_sha256"], oracle.summary()["output_sha256"][query])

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
