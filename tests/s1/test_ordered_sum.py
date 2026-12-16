"""Sparse sorted-key reduction and fallback checks for the scan extension."""

import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

import metal_arrow as ma
from metal_arrow._ordered_sum import ordered_sum_gt
from metal_arrow.parquet import _plugin


def pair(keys, values):
    return ma.table(pa.table({"key": pa.array(keys, pa.int64()), "value": pa.array(values, pa.int64())}))


class OrderedSumTests(unittest.TestCase):
    def test_run_across_multiple_worker_ranges(self):
        items = pair(np.repeat([-3, 4, 5, 6], [1, 300001, 1, 2]), np.ones(300005, dtype=np.int64))
        if not hasattr(_plugin(items.context.lib), "metal_arrow_ordered_sum_gt"):
            self.skipTest("native ordered sum is not built")
        with patch.object(ma.Table, "groupby", side_effect=AssertionError("unexpected fallback")):
            result = ordered_sum_gt(items, 1)
        self.assertEqual(result.to_arrow().to_pydict(), {"key": [4, 6], "value": [300001, 2]})

    def test_final_sum_only_and_strict_cutoff(self):
        items = pair([-2, -2, 0, 1, 1, 8], [9, -7, 2, 1, 2, 5])
        self.assertEqual(ordered_sum_gt(items, 2).to_arrow().to_pydict(), {"key": [1, 8], "value": [3, 5]})
        self.assertEqual(ordered_sum_gt(items, 5).num_rows, 0)

    def test_unsorted_dense_nullable_and_empty_inputs(self):
        for items in (
            pair([4, 5, 4], [3, 1, 3]),
            pair(range(5000), [7] * 5000),
            pair([1, 1, 2], [None, 8, 5]),
            pair([], []),
        ):
            expected = items.groupby("key", order="sorted").sum("value").filter(ma.col("value") > 4)
            self.assertTrue(ordered_sum_gt(items, 4).to_arrow().equals(expected.to_arrow()))

    def test_overflow_is_not_wrapped(self):
        with self.assertRaises(ma.NativeError):
            ordered_sum_gt(pair([0, 0], [2**63 - 1, 1]), 0)
