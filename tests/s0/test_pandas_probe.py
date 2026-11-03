"""Semantic and reporting tests for the optional S0 pandas reference probe."""

import unittest
from unittest.mock import patch

from bench.s0 import pandas_probe as probe


class ProbeReportingTests(unittest.TestCase):
    def test_missing_dependency_is_explicitly_unavailable(self):
        with patch.object(probe, "_dependencies", side_effect=ModuleNotFoundError("pandas")):
            self.assertEqual(probe.contracts()[0]["status"], "unavailable")
            result = probe.workload("smoke", 1)
            self.assertEqual(result["status"], "unavailable")
            self.assertIsNone(result["output_sha256"])
            self.assertEqual(result["iterations_ms"], [])

    def test_broken_dependency_is_a_failure(self):
        with patch.object(probe, "_dependencies", side_effect=ImportError("broken binary")):
            self.assertEqual(probe.contracts()[0]["status"], "fail")
            self.assertEqual(probe.workload("smoke", 1)["status"], "fail")

    def test_invalid_requests_are_rejected(self):
        for repeat in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                probe.workload("smoke", repeat)
        with self.assertRaises(ValueError):
            probe.workload("unknown", 1)


class PandasContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.pd, cls.pa, cls.pc = probe._dependencies()
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f"Optional pandas/pyarrow dependency unavailable: {exc}")

    def test_reference_contracts(self):
        results = probe.contracts()
        self.assertEqual(len(results), 5)
        for result in results:
            with self.subTest(contract=result["name"]):
                self.assertEqual(result["status"], "pass", result["details"])

    def test_contract_errors_are_not_reported_as_unavailable(self):
        with patch.object(probe, "_metadata_contract", side_effect=AssertionError("bad index")):
            result = next(item for item in probe.contracts()
                          if item["name"] == "pandas.metadata_roundtrip")
            self.assertEqual(result["status"], "fail")
            self.assertIn("bad index", result["details"]["message"])

    def test_smoke_is_consumed_deterministic_and_does_not_patch_pandas(self):
        original_read = self.pd.read_parquet
        original_compute = self.pc.match_substring
        pool_backend = self.pa.default_memory_pool().backend_name
        first = probe.workload("smoke", 2)
        second = probe.workload("smoke", 1)
        self.assertEqual(first["status"], "pass", first["details"])
        self.assertEqual(second["status"], "pass", second["details"])
        self.assertEqual(first["output_sha256"], second["output_sha256"])
        self.assertEqual(first["output_sha256"],
                         probe._manifest()["output_oracle"]["smoke_sha256"])
        self.assertEqual(len(first["iterations_ms"]), 2)
        self.assertEqual(first["details"]["workload_revision"], 2)
        self.assertEqual(len(first["details"]["verification_ms"]), 2)
        self.assertTrue(all(first["checks"].values()))
        self.assertFalse(first["details"]["speedup_claim"])
        self.assertFalse(first["details"]["hooks_activated"])
        self.assertEqual(set(first["details"]["variants"]), {"default", "arrow", "mixed"})
        for variant, details in first["details"]["variants"].items():
            with self.subTest(variant=variant):
                self.assertTrue(all(details["checks"].values()))
                self.assertEqual(details["output_sha256"], first["output_sha256"])
                self.assertEqual(len(details["iterations_ms"]), 2)
                self.assertEqual(len(details["verification_ms"]), 2)
                self.assertGreater(details["selected_rows"], 0)
                self.assertLess(details["selected_rows"], first["rows"])
        for durations in first["phases_ms"].values():
            self.assertEqual(len(durations), 2)
            self.assertTrue(all(duration >= 0 for duration in durations))
        for i, verification_ms in enumerate(first["details"]["verification_ms"]):
            self.assertAlmostEqual(verification_ms, sum(
                variant["verification_ms"][i]
                for variant in first["details"]["variants"].values()))
        self.assertIs(self.pd.read_parquet, original_read)
        self.assertIs(self.pc.match_substring, original_compute)
        self.assertEqual(self.pa.default_memory_pool().backend_name, pool_backend)

    def test_expensive_verification_does_not_inflate_pipeline_timing(self):
        """Inject ten seconds into real hashing without sleeping or timing pandas."""
        data = probe._input_data(37, probe._manifest())
        frame = probe._frame(data, "arrow", self.pd, self.pa)
        table = self.pa.Table.from_pandas(frame, preserve_index=True)

        class Clock:
            now = 0

            def __call__(self):
                self.now += 1000
                return self.now

        clock = Clock()
        with patch.object(probe.time, "perf_counter_ns", side_effect=clock):
            baseline = probe._pipeline(table, frame, self.pd)

        clock = Clock()
        digest = probe._digest

        def expensive_digest(*args):
            clock.now += 10_000_000_000
            return digest(*args)

        with patch.object(probe.time, "perf_counter_ns", side_effect=clock), \
                patch.object(probe, "_digest", side_effect=expensive_digest):
            delayed = probe._pipeline(table, frame, self.pd)

        self.assertEqual(delayed["sha256"], baseline["sha256"])
        self.assertTrue(all(delayed["checks"].values()))
        self.assertEqual(delayed["elapsed_ms"], baseline["elapsed_ms"])
        self.assertEqual(delayed["phases"], baseline["phases"])
        self.assertAlmostEqual(
            delayed["verification_ms"] - baseline["verification_ms"], 10_000)

    def test_oracle_mismatch_fails_workload(self):
        oracle = probe._oracle

        def wrong_oracle(data):
            return {**oracle(data), "sha256": "0" * 64}

        with patch.object(probe, "_oracle", side_effect=wrong_oracle):
            result = probe.workload("smoke", 1)
        self.assertEqual(result["status"], "fail")
        self.assertIn("checksum", result["details"]["message"])

    def test_empty_selection_and_duplicate_index_order(self):
        data = {"url": ["plain", None], "group": ["a", None],
                "quantity": [1, None], "measurement": [1.0, None]}
        for variant in ("default", "arrow", "mixed"):
            with self.subTest(variant=variant):
                frame = probe._frame(data, variant, self.pd, self.pa)
                result = probe._pipeline(
                    self.pa.Table.from_pandas(frame, preserve_index=True), frame, self.pd)
                self.assertEqual(result["rows"], 0)
                self.assertEqual(result["sha256"], probe._oracle(data)["sha256"])
                self.assertTrue(all(result["checks"].values()))

    def test_stable_ties_and_null_keys_preserve_positional_rows(self):
        data = {"url": ["東京"] * 6, "group": ["b", "a", "b", None, "a", "b"],
                "quantity": [0, 1, 2, 3, 4, 5], "measurement": [0.0] * 6}
        oracle = probe._oracle(data)
        for variant in ("default", "arrow", "mixed"):
            with self.subTest(variant=variant):
                frame = probe._frame(data, variant, self.pd, self.pa)
                result = probe._pipeline(
                    self.pa.Table.from_pandas(frame, preserve_index=True), frame, self.pd)
                self.assertEqual(result["rows"], 6)
                self.assertEqual(result["sha256"], oracle["sha256"])
                self.assertEqual(oracle["counts"], [3, 2])
                self.assertTrue(all(result["checks"].values()))


if __name__ == "__main__":
    unittest.main()
