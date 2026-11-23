"""Check Parquet fixture and report validation on small real files and synthetic timing receipts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.polars_relational import baseline, parquet_revenue as bench, parquet_revenue_fixture as fixture
from bench.polars_relational.parquet_revenue_verify import verify
from bench.polars_relational.revenue_sweep import schedule


class ParquetRevenueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.directory = Path(temp.name)
        manifest = fixture.generate(cls.directory, 4096, 256, 1)
        report = {"workload": "polars-parquet-revenue", "revision": 1, "utc_start": "start", "utc_end": "end",
                  "cache_policy": bench.CACHE_POLICY, "versions": {"1.44.2": {"polars": "1.44.2"}},
                  "fixture_manifest_sha256": baseline.digest(cls.directory / "manifest.json"),
                  "fixture": manifest, "samples": [], "schedule_seed": 1234,
                  **bench.provenance(Path(__file__))}  # Synthetic native fingerprint for verifier tests.
        for pid, job in enumerate(schedule([4096], 1, 1234, manifest["input_seed"]), 1):
            sample = {**job, "pid": pid, "elapsed_ms": 2.0 if job["mode"] == "lazy" else 1.0, "pre_read_sha256": {}}
            sources = {"timed": job["seed"]}
            if "warm_seed" in job:
                sources["warm"] = job["warm_seed"]
            for purpose, seed in sources.items():
                dataset = manifest["datasets"][str(seed)]
                sample["pre_read_sha256"][purpose] = bench.pre_read(cls.directory, dataset)
                actual = bench.scan_query(cls.directory, dataset, job["query"]).collect()
                sample["verification" if purpose == "timed" else "warm_verification"] = bench.verify_frame(
                    actual, dataset["oracle"], job["query"])
            if job["mode"] == "engine":
                sample.update(engine_execution={"backend": "metal"}, native_counters={"gpu_dispatches": 2},
                              native_extension_sha256=None)
                if "warm_seed" in job:
                    sample.update(warm_engine_execution={"backend": "metal"}, warm_gpu_dispatches=2)
            report["samples"].append(sample)
        cls.report = report

    def test_stock_scans_match_numpy_oracle_and_prunable_fixture(self):
        summary = verify(self.report)
        fact = self.report["fixture"]["datasets"]["20261106"]["fact"]
        self.assertEqual((fact["prunable_row_groups"], fact["mixed_row_groups"]), (4, 12))
        self.assertEqual([r["median_paired_stock_over_engine"] for r in summary["timings"]], [2] * 4)

    def test_first_and_repeat_require_timed_metal_and_fresh_correct_files(self):
        report = deepcopy(self.report)
        sample = next(s for s in report["samples"] if s["regime"] == "repeated_fresh" and s["mode"] == "engine")
        sample["native_counters"]["gpu_dispatches"] = 0
        with self.assertRaisesRegex(ValueError, "dispatch"):
            verify(report)
        sample["native_counters"]["gpu_dispatches"] = 2
        sample["pre_read_sha256"]["timed"] = sample["pre_read_sha256"]["warm"]
        with self.assertRaisesRegex(ValueError, "pre-read"):
            verify(report)

    def test_reject_stale_result_and_manifest(self):
        report = deepcopy(self.report)
        report["samples"][0]["verification"]["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "oracle"):
            verify(report)
        report["fixture"]["fact_rows"] = 5000
        with self.assertRaisesRegex(ValueError, "manifest"):
            verify(report)

    def test_require_parquet_adapter_provenance(self):
        report = deepcopy(self.report)
        del report["engine_provenance"]["adapter_sha256"]["python/metal_arrow/_polars_parquet.py"]
        with self.assertRaisesRegex(ValueError, "adapter hash"):
            verify(report)


if __name__ == "__main__":
    unittest.main()
