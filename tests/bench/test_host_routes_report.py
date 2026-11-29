"""Keep the recorded host-routes page in step with its report, and run the benchmark on small columns."""
from importlib.util import find_spec
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "bench/results/polars-poc/m4-max-2026-11-24-host-routes.json"


@unittest.skipUnless(find_spec("polars"), "requires Polars")
class HostRoutesReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bench.polars_poc import host_routes

        cls.bench = host_routes
        cls.report = json.loads(REPORT.read_text())

    def cases(self):
        yield from self.report["cum_sum"]
        for case in self.report["where"]:
            yield from case["operations"].values()
        for case in self.report["rank"]:
            yield from case["methods"].values()

    def test_recorded_page_is_rendered_from_its_report(self):
        self.assertEqual(self.bench.markdown(self.report), REPORT.with_suffix(".md").read_text())

    def test_recorded_summaries_follow_the_samples(self):
        report, count = self.report, 0
        for case in self.cases():
            self.assertEqual(len(case["passes"]), report["passes"])
            for run in case["passes"]:
                self.assertIn("after", run)
                for samples in run.values():
                    self.assertEqual(len(samples["back_to_back"]), report["repeat"])
                    self.assertEqual(len(samples["after_busy"]), report["busy_repeat"])
            self.assertEqual(self.bench.summarize(case["passes"]), case["summary"])
            count += 1
        self.assertEqual(count, 5 + 5 * 4 + 6 * 5)  # sizes of cum_sum, where cases by operation, rank cases by method

    def test_a_gain_is_the_smallest_over_the_passes(self):
        def one_pass(before, after):
            return {name: {regime: [value] * 3 for regime in self.bench.REGIMES}
                    for name, value in (("polars", 50.0), ("before_gpu", before), ("after", after))}

        # 4 times in the first pass and 3 in the second; the slowest medians alone would give 3.2.
        summary = self.bench.summarize([one_pass(8.0, 2.0), one_pass(7.5, 2.5)])
        for regime in self.bench.REGIMES:
            self.assertEqual(summary[regime]["before_gpu"],
                             {"pass_median_ms": [8.0, 7.5], "slowest_ms": 8.0, "gain": 3.0})
            self.assertEqual(summary[regime]["after"], {"pass_median_ms": [2.0, 2.5], "slowest_ms": 2.5})
            self.assertEqual(summary[regime]["polars"]["gain"], 20.0)

    def test_small_run_checks_and_times_every_route(self):
        from metal_arrow._context import get_context

        context = get_context()
        if not context.metal or not hasattr(context.lib, "ma_host_rank") or not self.bench.abi.LIBRARY.exists():
            self.skipTest("requires a Metal-enabled checkout build with host routes and a GPU")
        args = SimpleNamespace(seed=7, repeat=2, busy_repeat=1, busy_ms=1, warmup=1, passes=2)
        report = {**self.report, **vars(args),
                  "cum_sum": [self.bench.cum_sum_case(70_001, args)],
                  "where": [self.bench.where_case(70_001, 0.5, args)],
                  "rank": [self.bench.rank_case(kind, 70_001, args, self.bench.load_abi())
                           for kind in ("distinct", "thousand")]}
        page = self.bench.markdown(report)
        for expected in ("| 70,001 |", "`filter_where`, four columns", "`ordinal`", "keys with 1,000 distinct values"):
            self.assertIn(expected, page)


if __name__ == "__main__":
    unittest.main()
