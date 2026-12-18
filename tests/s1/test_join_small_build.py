"""Semi and anti joins that build on a much smaller left side."""

import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _table


def _routes():
    return ["cpu", "gpu"] if ma.get_context().metal else ["cpu"]


class SmallBuildJoinTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        n_right, n_left = 1_200_000, 20_000
        right_keys = rng.integers(0, 60_000, n_right)
        self.right = ma.table(pa.table({
            "k": pa.array(right_keys, mask=rng.random(n_right) < 0.01),
            "j": pa.array((right_keys % 7).astype(np.int32)),
            "payload": pa.array(rng.integers(0, 9, n_right)),
        }))
        # Duplicate and null left keys, plus keys absent on the right.
        left_keys = rng.integers(0, 120_000, n_left)
        self.left = ma.table(pa.table({
            "key": pa.array(left_keys, mask=rng.random(n_left) < 0.05),
            "j": pa.array((left_keys % 7).astype(np.int32)),
            "row": pa.array(np.arange(n_left)),
        }))

    def compare(self, on, right_on, how, execution, uniqueness="any", right=None):
        right = right or self.right
        calls = []
        original = _table.Table._join_small_build

        def spy(*args, **kwargs):
            calls.append(args)
            return original(*args, **kwargs)

        with patch.object(_table.Table, "_join_small_build", spy):
            flipped = self.left.join(right, on, right_on=right_on, how=how, uniqueness=uniqueness,
                                     execution=execution).to_arrow()
        self.assertEqual(len(calls), 1, "expected the small-build route")
        # A nonzero output limit keeps the original route.
        direct = self.left.join(right, on, right_on=right_on, how=how, uniqueness=uniqueness,
                                max_output_rows=10**9, execution=execution).to_arrow()
        self.assertTrue(flipped.equals(direct), f"{how} join differs")
        return flipped

    def test_single_and_multiple_keys(self):
        for execution in _routes():
            for how in ("semi", "anti"):
                with self.subTest(execution=execution, how=how):
                    one = self.compare("key", "k", how, execution)
                    two = self.compare(["key", "j"], ["k", "j"], how, execution)
                    self.assertGreater(one.num_rows, 0)
                    self.assertGreater(two.num_rows, 0)

    def test_unique_right_keys_skip_deduplication(self):
        unique = ma.table(pa.table({"k": pa.array(np.arange(0, 2_400_000, 2))}))
        for execution in _routes():
            for how in ("semi", "anti"):
                with self.subTest(execution=execution, how=how):
                    self.compare("key", "k", how, execution, uniqueness="build_unique", right=unique)

    def test_small_or_comparable_right_keeps_original_route(self):
        with patch.object(_table.Table, "_join_small_build", side_effect=AssertionError("flipped")):
            small = ma.table(pa.table({"k": pa.array(np.arange(1000))}))
            self.left.join(small, "key", right_on="k", how="semi")
            self.right.join(self.left, "k", right_on="key", how="anti")
            self.left.join(self.right, "key", right_on="k", how="semi", null_keys="match")
            self.left.join(self.right, "key", right_on="k", how="inner").num_rows


if __name__ == "__main__":
    unittest.main()
