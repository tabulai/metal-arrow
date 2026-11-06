"""Check the frozen P2 contract and failures that a matching final group sum can hide."""
import hashlib
import unittest

import numpy as np
import pandas as pd

from bench.pandas_dropin import p2_fixture as p2


class P2FixtureTests(unittest.TestCase):
    def test_manifest_and_both_ordinary_input_classes(self):
        # Changing the release gate requires an explicit workload revision (ADR 0008).
        self.assertEqual(hashlib.sha256(p2.MANIFEST_PATH.read_bytes()).hexdigest(),
                         "339fcdf18c7dd1d833591f3b3a7194467559bcc4464629a67d152c1a37ca2b48")
        manifest = p2.load_manifest()
        self.assertEqual({key: case["fact_rows"] for key, case in manifest["cases"].items()}, p2.SIZES)
        self.assertEqual(manifest["cases"]["16M"]["dimension_rows"], 2_097_152)
        for variant in p2.VARIANTS:
            with self.subTest(variant=variant):
                fact, dim = p2.make_frames("smoke", variant)
                expected = manifest["cases"]["smoke"]
                checked = p2.verify_inputs("smoke", variant, fact, dim)
                self.assertEqual(int(fact["amount"].isna().sum()), expected["null_amounts"])
                self.assertGreater(checked["unmatched_rows"], 0)
                self.assertTrue(dim["customer_id"].is_unique)
                if variant == "arrow":
                    for name, frame in [("fact", fact), ("dimension", dim)]:
                        for column in frame:
                            chunks = frame[column].array.__arrow_array__().chunks
                            boundaries = [0, *np.cumsum([len(part) for part in chunks])]
                            self.assertEqual(boundaries, expected["arrow_chunk_boundaries"][name][column])
                filtered = fact[fact["amount"] > 0]
                merged = filtered.merge(dim, on="customer_id", how="left", sort=False)
                stage = p2.verify_stages("smoke", variant, fact, dim, filtered, merged)
                self.assertEqual(stage["matched_rows"], checked["matched_rows"])
                result = p2.run_pipeline(fact, dim)
                proof = p2.verify_result("smoke", variant, result)
                self.assertEqual(proof["output_sha256"], checked["output_sha256"])

    def test_input_hash_detects_owner_mutation_outside_selected_rows(self):
        fact, dim = p2.make_frames("smoke", "arrow")
        # Mutate the actual writable owner of a negative amount. It still fails the predicate.
        first = fact["amount"].array.__arrow_array__().chunk(0)
        raw = np.frombuffer(first.buffers()[1], dtype=np.int64)
        pos = next(i for i in range(1, len(raw)) if raw[i] < -1)
        raw[pos] += 1
        p2.verify_result("smoke", "arrow", p2.run_pipeline(fact, dim))
        with self.assertRaisesRegex(AssertionError, "input hashes"):
            p2.verify_inputs("smoke", "arrow", fact, dim)

    def test_stage_oracle_catches_a_misaligned_index_with_equal_values(self):
        fact, dim = p2.make_frames("smoke", "default")
        filtered = fact[fact["amount"] > 0]
        merged = filtered.merge(dim, on="customer_id", how="left", sort=False)
        filtered.index = pd.Index(filtered.index.to_numpy()[::-1])
        with self.assertRaises(AssertionError):
            p2.verify_stages("smoke", "default", fact, dim, filtered, merged)

    def test_result_oracle_checks_order_names_width_and_fractional_values(self):
        fact, dim = p2.make_frames("smoke", "default")
        expected = p2.run_pipeline(fact, dim)
        fractional = expected.copy()
        fractional.iloc[0] += 0.125
        for invalid in [expected.iloc[::-1], expected.rename("total"), expected.astype("int64"), fractional]:
            with self.assertRaises(AssertionError):
                p2.verify_result("smoke", "default", invalid)


if __name__ == "__main__":
    unittest.main()
