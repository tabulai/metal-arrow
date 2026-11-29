"""Keep the recorded Polars cum_sum page in step with its report, and run the benchmark on a small column."""
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "bench/results/polars-poc/m4-max-2026-11-24-cum-sum.json"


@unittest.skipUnless(find_spec("polars"), "requires Polars")
class CumSumReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bench.polars_poc import cum_sum

        cls.bench = cum_sum
        cls.report = json.loads(REPORT.read_text())

    def test_recorded_page_is_rendered_from_its_report(self):
        self.assertEqual(self.bench.markdown(self.report), REPORT.with_suffix(".md").read_text())

    def test_recorded_summary_follows_the_samples(self):
        report = self.report
        self.assertEqual([case["rows"] for case in report["results"]],
                         [1 << 18, 1 << 20, 1 << 22, 1 << 24, 1 << 26])
        for case in report["results"]:
            self.assertEqual(len(case["passes"]), report["passes"])
            for run in case["passes"]:
                self.assertEqual(sorted(run["order"]), sorted(self.bench.LABELS))
                for name in self.bench.LABELS:
                    route = run["routes"][name]
                    self.assertEqual(len(route["back_to_back"]["wall_ms"]), report["repeat"])
                    self.assertEqual(len(route["after_busy"]["wall_ms"]), report["busy_repeat"])
                    for regime in self.bench.REGIMES:
                        self.bench.check_counters(name, route[regime]["counters_per_call"])
            self.assertEqual(self.bench.summarize(case["passes"]), case["summary"])

    def test_summary_keeps_the_slowest_pass_and_the_smallest_speedup(self):
        def one_pass(polars, scan):
            times = {**dict.fromkeys(self.bench.LABELS, 4.0), "polars": polars, "scan_cpu": scan}
            return {"routes": {name: {regime: {"wall_ms": [times[name]] * 3} for regime in self.bench.REGIMES}
                               for name in self.bench.LABELS}}

        # 20 times as fast in the first pass and 12 in the second; the slowest medians alone would give 16.
        summary = self.bench.summarize([one_pass(40.0, 2.0), one_pass(30.0, 2.5)])
        for regime in self.bench.REGIMES:
            self.assertEqual(summary[regime]["scan_cpu"],
                             {"pass_median_ms": [2.0, 2.5], "slowest_ms": 2.5, "speedup": 12.0})
            self.assertEqual(summary[regime]["polars"]["speedup"], 1.0)

    def test_a_route_must_run_where_its_label_says(self):
        idle = dict.fromkeys(self.bench.COUNTERS, 0)
        on_gpu = {**idle, "gpu_dispatches": 3}
        self.bench.check_counters("polars", idle)
        self.bench.check_counters("scan_cpu", {**idle, "native_allocations": 1})
        self.bench.check_counters("series_gpu", on_gpu)
        self.bench.check_counters("scan_gpu_recycled", {**on_gpu, "cached_reuses": 3})
        self.bench.check_counters("scan_gpu_new", {**on_gpu, "native_allocations": 3})
        for name, counters in (("polars", on_gpu), ("series_cpu", on_gpu), ("series_gpu", idle),
                               ("scan_gpu_recycled", {**on_gpu, "cached_reuses": 2, "native_allocations": 1}),
                               ("scan_gpu_recycled", on_gpu),
                               ("scan_gpu_new", {**on_gpu, "cached_reuses": 1, "native_allocations": 2}),
                               ("scan_gpu_new", on_gpu)):
            with self.subTest(name=name, counters=counters), self.assertRaises(RuntimeError):
                self.bench.check_counters(name, counters)

    def test_small_run_checks_and_times_every_route(self):
        from metal_arrow._context import get_context

        if not get_context().metal or not self.bench.abi.LIBRARY.exists():
            self.skipTest("requires a Metal-enabled checkout build and GPU")
        args = SimpleNamespace(seed=7, repeat=2, busy_repeat=1, busy_ms=1, warmup=1, passes=2)
        case = self.bench.measure(4099, args, self.bench.abi.load())
        self.assertEqual(case["rows"], 4099)
        self.assertEqual(case["summary"], self.bench.summarize(case["passes"]))
        for regime in self.bench.REGIMES:
            self.assertEqual(set(case["summary"][regime]), set(self.bench.LABELS))
        types = self.bench.polars_types(4099, args)
        self.assertEqual(list(types["median_ms"]), list(self.bench.TYPES))
        page = self.bench.markdown({**self.report, **vars(args), "results": [case], "polars_types": types})
        self.assertIn("At 4,099 rows Polars' `cum_sum` took", page)
        self.assertIn("| 4,099 |", page)
        self.assertIn("| Float32 |", page)


if __name__ == "__main__":
    unittest.main()
