"""Exercise sweep auditing on synthetic receipts; these timings are not hardware measurements."""
from copy import deepcopy
import hashlib
import unittest

from bench.polars_relational.revenue_sweep import QUERIES, schedule
from bench.polars_relational.verify_revenue_sweep import verify


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def oracle(rows, seed):
    hashes = {table: {name: digest((table, name, rows, seed)) for name in columns}
              for table, columns in (("fact", ("customer_id", "amount")), ("dimension", ("customer_id", "region_id")))}
    return {"size": rows, "fact_rows": rows, "dimension_rows": rows // 8, "selected_rows": 5, "matched_rows": 4,
            "unmatched_rows": 1, "groups": 2, "input_sha256": hashes,
            "output_sha256": {q: digest((q, rows, seed)) for q in QUERIES}}


def result(expected, query):
    fields = [("region_id", "Int64")]
    if query == "orders_revenue":
        fields.append(("orders", "UInt32"))
    fields.append(("revenue", "Int64"))
    return {"rows": expected["groups"], "schema": [{"name": n, "dtype": t} for n, t in fields],
            "output_sha256": expected["output_sha256"][query]}


def make_report():
    sizes = [4096, 8192, 16384]
    provenance = {"git_head": "0" * 40, "library_sha256": digest("library"),
                  "adapter_sha256": {f"python/metal_arrow/{name}.py": digest(name)
                                     for name in ("_polars_engine", "_polars_star_plan", "_polars_join_validation", "polars")}}
    report = {"workload": "polars-revenue-size-sweep", "revision": 1, "utc_start": "start", "utc_end": "end",
              "versions": {"1.44.2": {"polars": "1.44.2"}}, "queries": list(QUERIES), "sizes": sizes,
              "blocks": 3, "input_seed": 20261106, "schedule_seed": 42, "samples": [], "engine_provenance": provenance,
              "git_head": provenance["git_head"], "library_sha256": provenance["library_sha256"],
              "source_sha256": {f"bench/polars_relational/{name}.py": digest(name)
                                for name in ("revenue_sweep", "queries", "fixture", "baseline")}}
    for i, job in enumerate(schedule(sizes, 3, 42, 20261106)):
        rows, query = job["fact_rows"], job["query"]
        timed = oracle(rows, job["seed"])
        sample = {**job, "pid": i + 1, "oracle": timed, "verification": result(timed, query)}
        if job["mode"] == "engine":
            sample.update(engine_execution={"backend": "metal"}, native_counters={"gpu_dispatches": 2},
                          native_extension_sha256=digest("extension"))
        if "warm_seed" in job:
            warm = oracle(rows, job["warm_seed"])
            sample.update(warm_oracle=warm, warm_verification=result(warm, query), warm_inputs_disjoint=True)
            if job["mode"] == "engine":
                sample.update(warm_engine_execution={"backend": "metal"}, warm_gpu_dispatches=2)
        # The middle size has pairwise ratios 0.1, 0.5, 100, while the ratio of the medians is 1.
        if rows == 8192:
            times = (1, 10, 100) if job["mode"] == "lazy" else (10, 20, 1)
            sample["elapsed_ms"] = times[job["block"] - 1]
        else:
            sample["elapsed_ms"] = 4 if job["mode"] == "lazy" else 2
        report["samples"].append(sample)
    return report


class RevenueSweepReportTests(unittest.TestCase):
    def setUp(self):
        self.report = make_report()

    def test_paired_ratios_and_first_vs_sustained_wins(self):
        summary = verify(self.report)
        for row in summary["timings"]:
            if row["fact_rows"] == 8192:
                self.assertEqual((row["stock_median_ms"], row["engine_median_ms"]), (10, 10))
                self.assertEqual(row["median_paired_stock_over_engine"], 0.5)
                self.assertEqual(row["engine_beats_stock_blocks"], 1)
        for row in summary["crossovers"]:
            self.assertEqual(row["first_median_win_rows"], 4096)
            self.assertEqual(row["sustained_median_win_rows"], 16384)
        for sample in self.report["samples"]:
            sample["elapsed_ms"] = 1
        for row in verify(self.report)["crossovers"]:
            self.assertIsNone(row["first_median_win_rows"])
            self.assertIsNone(row["sustained_median_win_rows"])

    def test_complete_seeded_pairs_and_separate_workers_required(self):
        samples = self.report["samples"]
        samples[0], samples[1] = samples[1], samples[0]
        with self.assertRaisesRegex(ValueError, "schedule"):
            verify(self.report)
        samples[0], samples[1] = samples[1], samples[0]
        first, second = samples[:2]
        second["pid"] = first["pid"]
        with self.assertRaisesRegex(ValueError, "fresh worker"):
            verify(self.report)
        samples[1] = first
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify(self.report)
        samples.pop(1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(self.report)

    def test_compare_fingerprints_and_fresh_allocation_on_both_arms(self):
        for mode in ("lazy", "engine"):
            for key in ("oracle", "warm_oracle"):
                report = deepcopy(self.report)
                sample = next(s for s in report["samples"] if "warm_seed" in s and s["mode"] == mode)
                sample[key]["input_sha256"]["fact"]["amount"] = digest("changed input")
                with self.subTest(mode=mode, key=key), self.assertRaisesRegex(ValueError, "paired"):
                    verify(report)
            sample = next(s for s in self.report["samples"] if "warm_seed" in s and s["mode"] == mode)
            sample["warm_inputs_disjoint"] = False
            with self.assertRaisesRegex(ValueError, "disjoint"):
                verify(self.report)
            sample["warm_inputs_disjoint"] = True
        for table in ("fact", "dimension"):
            report = deepcopy(self.report)
            for sample in report["samples"]:
                if "warm_seed" in sample:
                    sample["warm_oracle"]["input_sha256"][table] = sample["oracle"]["input_sha256"][table]
            with self.subTest(table=table), self.assertRaisesRegex(ValueError, f"timed {table} input hashes"):
                verify(report)

    def test_timed_engine_dispatch_required_even_after_gpu_warm_up(self):
        sample = next(s for s in self.report["samples"] if "warm_seed" in s and s["mode"] == "engine")
        sample["native_counters"]["gpu_dispatches"] = 0
        with self.assertRaisesRegex(ValueError, "dispatch"):
            verify(self.report)
        sample["native_counters"]["gpu_dispatches"] = 2
        sample["engine_execution"]["backend"] = "polars"
        with self.assertRaisesRegex(ValueError, "fallback"):
            verify(self.report)

    def test_native_provenance_and_fresh_seeds(self):
        sample = next(s for s in self.report["samples"] if "warm_seed" in s and s["mode"] == "engine")
        sample["warm_seed"] = sample["seed"]
        with self.assertRaisesRegex(ValueError, "warm-up seed"):
            verify(self.report)
        sample["warm_seed"] += 1
        sample["native_extension_sha256"] = digest("changed extension")
        with self.assertRaisesRegex(ValueError, "different native extensions"):
            verify(self.report)
        self.report["library_sha256"] = digest("changed native library")
        with self.assertRaisesRegex(ValueError, "provenance"):
            verify(self.report)

    def test_elapsed_times_and_query_specific_verification(self):
        sample = next(s for s in self.report["samples"] if "warm_seed" in s and s["query"] == "orders_revenue")
        for elapsed in (0, -1, float("inf"), float("nan"), True):
            sample["elapsed_ms"] = elapsed
            with self.subTest(elapsed=elapsed), self.assertRaisesRegex(ValueError, "timing"):
                verify(self.report)
        sample["elapsed_ms"] = 2
        for key in ("verification", "warm_verification"):
            original = sample[key].copy()
            sample[key]["output_sha256"] = sample["oracle"]["output_sha256"]["revenue"]
            with self.assertRaisesRegex(ValueError, "ordered output"):
                verify(self.report)
            sample[key] = original
        sample["verification"]["schema"][1]["dtype"] = "Int64"
        with self.assertRaisesRegex(ValueError, "schema"):
            verify(self.report)


if __name__ == "__main__":
    unittest.main()
