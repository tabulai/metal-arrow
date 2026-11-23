"""Check multi-size Parquet qualification on real small files with synthetic timing and dispatch receipts."""
from argparse import Namespace
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bench.polars_relational import parquet_revenue as bench, parquet_revenue_fixture as fixture
from bench.polars_relational import parquet_revenue_sweep as sweep
from bench.polars_relational.verify_parquet_revenue_sweep import verify


class ParquetSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            args = Namespace(directory=root, library=Path(__file__), sizes=[1024, 2048, 4096], blocks=3,
                             seed=17, input_seed=1980, threads=1, out=root / "sweep.json.gz")
            for rows in args.sizes:
                fixture.generate(root / str(rows), rows, sweep.row_group_rows(rows), args.blocks, args.input_seed)
            pids = iter(range(1, 73))

            def trial(directory, manifest, job, env):
                metal = job["mode"] == "engine"
                sample = {**job, "pid": next(pids), "pre_read_sha256": {}}
                if job["fact_rows"] == 2048:
                    # Paired median 0.5, unlike the ratio of marginal medians (1).
                    times = (10, 20, 1) if metal else (1, 10, 100)
                    sample["elapsed_ms"] = times[job["block"] - 1]
                else:
                    sample["elapsed_ms"] = 1 if metal else 2
                for kind, key in (("timed", "seed"), ("warm", "warm_seed")):
                    if key not in job:
                        continue
                    dataset = manifest["datasets"][str(job[key])]
                    sample["pre_read_sha256"][kind] = bench.pre_read(directory, dataset)
                    frame = bench.scan_query(directory, dataset, job["query"]).collect()
                    receipt = bench.verify_frame(frame, dataset["oracle"], job["query"])
                    sample["verification" if kind == "timed" else "warm_verification"] = receipt
                if metal:
                    sample.update(engine_execution={"backend": "metal"}, native_counters={"gpu_dispatches": 2},
                                  native_extension_sha256=None)
                    if "warm_seed" in job:
                        sample.update(warm_engine_execution={"backend": "metal"}, warm_gpu_dispatches=2)
                return sample

            with (patch.object(bench, "timed_trial", side_effect=trial),
                  patch.object(bench, "benchmark_environment", return_value=({}, {"polars": "1.44.2"})),
                  patch.object(sweep.baseline, "gpu_inventory", return_value=[])):
                sweep.benchmark(args)
            with gzip.open(args.out, "rt") as stream:
                cls.report = json.load(stream)

    def test_bracket_reports_paired_wins_and_handles_early_reversal(self):
        summary = verify(self.report)
        for cell in summary["timings"]:
            if cell["fact_rows"] == 2048:
                self.assertEqual((cell["stock_median_ms"], cell["engine_median_ms"]), (10, 10))
                self.assertEqual(cell["median_paired_stock_over_engine"], 0.5)
        for bracket in summary["crossovers"]:
            self.assertEqual(bracket["first_median_win_rows"], 1024)
            self.assertEqual(bracket["last_median_nonwin_rows"], 2048)
            self.assertEqual(bracket["last_nonwin_engine_beats_stock_blocks"], 1)
            self.assertEqual(bracket["sustained_median_win_rows"], 4096)
            self.assertEqual(bracket["sustained_start_engine_beats_stock_blocks"], 3)

    def test_bracket_handles_ties_and_query_specific_outcomes(self):
        report = deepcopy(self.report)
        for sample in report["samples"]:
            wins = sample["query"] == "revenue" and sample["regime"] == "repeated_fresh"
            sample["elapsed_ms"] = 2 if wins and sample["mode"] == "lazy" else 1
        for bracket in verify(report)["crossovers"]:
            wins = bracket["query"] == "revenue" and bracket["regime"] == "repeated_fresh"
            self.assertEqual(bracket["sustained_median_win_rows"], 1024 if wins else None)
            self.assertEqual(bracket["last_median_nonwin_rows"], None if wins else 4096)

    def test_enforces_global_schedule_and_workers_across_sizes(self):
        report = deepcopy(self.report)
        samples = report["samples"]
        samples[0], samples[1] = samples[1], samples[0]
        with self.assertRaisesRegex(ValueError, "schedule"):
            verify(report)
        samples[0], samples[1] = samples[1], samples[0]
        other = next(s for s in samples if s["fact_rows"] != samples[0]["fact_rows"])
        other["pid"] = samples[0]["pid"]
        with self.assertRaisesRegex(ValueError, "PID"):
            verify(report)

    def test_rejects_wrong_size_files_warm_only_dispatch_and_missing_source(self):
        report = deepcopy(self.report)
        engine = next(s for s in report["samples"] if s["mode"] == "engine" and "warm_seed" in s)
        wrong = next(s for s in report["samples"] if s["seed"] == engine["seed"] and s["fact_rows"] != engine["fact_rows"])
        engine["native_counters"]["gpu_dispatches"] = 0
        with self.assertRaisesRegex(ValueError, "dispatch"):
            verify(report)
        engine["native_counters"]["gpu_dispatches"] = 2
        engine["pre_read_sha256"]["timed"] = wrong["pre_read_sha256"]["timed"]
        with self.assertRaisesRegex(ValueError, "pre-read"):
            verify(report)
        del report["source_sha256"]["bench/polars_relational/parquet_revenue_sweep.py"]
        with self.assertRaisesRegex(ValueError, "runner hash"):
            verify(report)
