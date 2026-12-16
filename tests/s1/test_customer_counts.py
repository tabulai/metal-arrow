"""Exercise the dense customer-count kernels and fast-path rejection."""

from collections import Counter
import unittest

import pyarrow as pa

import metal_arrow as ma
from metal_arrow._customer_counts import try_customer_counts
from metal_arrow.parquet import _plugin


def orders(keys, exclusions):
    return ma.table(pa.table({"key": pa.array(keys, pa.int64()), "exclude": pa.array(exclusions, pa.bool_())}))


def customers(keys):
    return ma.table(pa.table({"key": pa.array(keys, pa.int64())}))


class CustomerCountsTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_customer_counts"):
            self.skipTest("requires the Metal customer count kernels")

    def test_exclusions_zero_count_and_ties(self):
        facts = orders([2, 1, 2, 3, 2, 6, 3, 4, 3], [False, False, True, False, False, True, False, False, True])
        ids = customers(range(1, 7))
        before = facts.context.counters()
        result = try_customer_counts(facts, ids)
        after = facts.context.counters()
        self.assertEqual(after["gpu_dispatches"] - before["gpu_dispatches"], 2)
        self.assertEqual(after["gpu_operations"] - before["gpu_operations"], 1)
        self.assertEqual(result.to_pydict(), {"c_count": [2, 1, 0], "custdist": [2, 2, 2]})
        result = try_customer_counts(orders([1, 5], [True, True]), ids)
        self.assertEqual(result.to_pydict(), {"c_count": [0], "custdist": [6]})

    def test_multiple_tiles_and_partial_bytes(self):
        ids = range(1, 8198)
        keys = [1 + i * 37 % len(ids) for i in range(78003)]
        mask = [i % 17 in (0, 2, 9, 16) for i in range(len(keys))]
        counts = Counter(k for k, excluded in zip(keys, mask, strict=True) if not excluded)
        histogram = Counter(counts[k] for k in ids)
        result = try_customer_counts(orders(keys, mask), customers(ids))
        rows = [(r["custdist"], r["c_count"]) for r in result.to_pylist()]
        self.assertEqual(rows, sorted(((freq, n) for n, freq in histogram.items()), reverse=True))

    def test_bounds_and_unsupported_inputs(self):
        one = customers([1])
        last = try_customer_counts(orders([1] * 255, [False] * 255), one)
        self.assertEqual(last.to_pydict(), {"c_count": [255], "custdist": [1]})
        for keys, mask in [([1] * 256, [False] * 256), ([2], [False]), ([0], [False]), ([-1], [False]),
                           ([2**32 + 1], [False]), ([None], [False]), ([1], [None]), ([], [])]:
            self.assertIsNone(try_customer_counts(orders(keys, mask), one))
        for keys in ([2, 1], [1, 3], [1, 1], [1, None], []):
            self.assertIsNone(try_customer_counts(orders([1], [False]), customers(keys)))
