"""Ordinary pandas groupby sums and retained GroupBy objects on the R3 route."""
import unittest
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas.core.groupby.generic import DataFrameGroupBy, SeriesGroupBy

import metal_arrow.pandas as mp
from r4_pilot_test_support import staged_pilot


def frame(keys, values):
    def array(items):
        data = items if isinstance(items, pa.ChunkedArray) else pa.array(items, type=pa.int64())
        return pd.arrays.ArrowExtensionArray(data)

    return pd.DataFrame({"key": array(keys), "amount": array(values)}, copy=False)


def grouped(f):
    return f.groupby("key", sort=False, dropna=True)["amount"]


class PandasGroupSumTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(staged_pilot())
        mp.enable(operations=["group_sum"], min_rows=0, strict=True)
        if mp.status()["relational_hooks"].get("group_sum") != "installed":
            self.skipTest("pandas group sum is unqualified in this environment")
        mp.reset_stats()

    def compare(self, op, native):
        with mp.disabled(), warnings.catch_warnings(record=True) as stock_warnings:
            warnings.simplefilter("always")
            expected = op()
        mp.reset_stats()
        with warnings.catch_warnings(record=True) as actual_warnings:
            warnings.simplefilter("always")
            actual = op()
        if isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(actual, expected, check_exact=True)
            for a, e in [(actual, expected), (actual.index, expected.index)]:
                if isinstance(a.dtype, pd.ArrowDtype):
                    self.assertEqual([len(c) for c in a.array._pa_array.chunks],
                                     [len(c) for c in e.array._pa_array.chunks])
        else:
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(actual.attrs, expected.attrs)
        self.assertEqual([(w.category, str(w.message)) for w in actual_warnings],
                         [(w.category, str(w.message)) for w in stock_warnings])
        self.assertEqual(mp.status()["calls"].get("group_sum", {}).get("native", 0), int(native))
        return actual

    def test_sliced_chunks_wrapped_sum_metadata_and_order(self):
        hi, lo = (1 << 63) - 1, -(1 << 63)
        keys = pa.chunked_array([pa.array([-9, 4, 3, 6, None]).slice(1), pa.array([4, 3, 6])])
        values = pa.chunked_array([pa.array([1, hi, lo]).slice(1),
                                   pa.array([None, 11, 1, -1, None])])
        f = frame(keys, values)
        f.index = pd.Index(list("abcdefg"), name="input")
        f.flags.allows_duplicate_labels = False
        f.attrs = {"source": ["amounts"]}
        actual = self.compare(lambda: grouped(f).sum(min_count=0), True)
        self.assertEqual(actual.index.tolist(), [4, 3, 6])
        self.assertEqual(actual.tolist(), [lo, hi, 0])
        self.assertFalse(actual.flags.allows_duplicate_labels)
        actual.attrs["source"].append("changed")
        self.assertEqual(f.attrs["source"], ["amounts"])

    def test_empty_all_null_and_singleton(self):
        for keys, values in [([], []), ([None, None], [1, 2]), ([7], [None])]:
            with self.subTest(keys=keys):
                f = frame(keys, values)
                self.compare(lambda: grouped(f).sum(), True)

    def test_aggregation_and_transform_through_seriesgroupby_sum(self):
        f = frame([3, 1, None, 3], [10, None, 20, 40])
        f.index = pd.MultiIndex.from_arrays([["a", "a", "b", "c"], [0, 1, 1, 2]],
                                            names=["label", "row"])
        f.attrs = {"source": "fixture"}
        self.compare(lambda: grouped(f).agg(total="sum", count="count"), True)
        self.compare(lambda: grouped(f).transform("sum"), True)

    def test_sparse_high_cardinality_and_pandas_aggregation_assembly(self):
        keys = np.random.default_rng(17).permutation(4096).astype(np.int64) * 2**38
        keys = np.tile(keys, 2)
        f = frame(keys, np.arange(len(keys), dtype=np.int64))
        self.compare(lambda: grouped(f).sum(), True)
        # pandas dispatches eligible inner sums from agg and transform; their
        # outer tabular layout and row-wise result indexing stay in pandas.
        self.compare(lambda: grouped(f).agg(["sum", "min"]), True)
        self.compare(lambda: grouped(f).transform("sum"), True)

    def test_reused_groupby_and_fresh_groupby_after_aliased_writes(self):
        keys, values = np.array([2, 3, 2]), np.array([7, 10, 1])
        f = frame(keys, values)
        saved = grouped(f)
        with mp.disabled():
            stock = grouped(f)
            expected = stock.sum()
        mp.reset_stats()
        first = saved.sum()
        pd.testing.assert_series_equal(first, expected)
        self.assertEqual(mp.status()["calls"]["group_sum"]["native"], 1)
        keys[0], values[0] = 9, 20
        with mp.disabled():
            expected = stock.sum()
        actual = saved.sum()
        pd.testing.assert_series_equal(actual, expected)
        self.assertEqual(actual.to_dict(), {2: 21, 3: 10})
        self.assertEqual(first.to_dict(), {2: 8, 3: 10})
        self.assertIn("group_sum: previously factorized grouper", mp.status()["fallback_reasons"])
        fresh = self.compare(lambda: grouped(f).sum(), True)
        self.assertEqual(fresh.to_dict(), {9: 20, 3: 10, 2: 1})

    def test_layout_options_and_dtypes_delegate(self):
        f = frame([3, 4, None, 3], [None, 10, 1, 11])
        ops = [
            lambda: f.groupby("key")["amount"].sum(),
            lambda: f.groupby("key", sort=False, dropna=False)["amount"].sum(),
            lambda: f.groupby("key", sort=False, as_index=False)["amount"].sum(),
            lambda: f.groupby(["key", "amount"], sort=False)["amount"].sum(),
            lambda: f["amount"].groupby(f["key"], sort=False).sum(),
            lambda: f["amount"].groupby(level=0, sort=False).sum(),
            lambda: grouped(f).sum(min_count=1),
            lambda: grouped(f).sum(skipna=False),
            lambda: grouped(f).sum(numeric_only=True),
            lambda: grouped(f).sum(engine="cython"),
            lambda: grouped(f.astype({"amount": "Int64"})).sum(),
            lambda: grouped(f.astype({"key": "float64[pyarrow]"})).sum(),
            lambda: f.groupby("key", sort=False).sum(),
        ]
        for op in ops:
            with self.subTest(line=op.__code__.co_firstlineno):
                self.compare(op, False)
        with mp.disabled(), self.assertRaises(ValueError) as stock:
            grouped(f).sum(numeric_only="invalid")
        with self.assertRaises(ValueError) as patched:
            grouped(f).sum(numeric_only="invalid")
        self.assertEqual(str(patched.exception), str(stock.exception))

    def test_deferred_factorization_and_method_restoration(self):
        f = frame([3, None, 1, 3], [5, 2, None, 12])
        retained = grouped(f)
        self.assertEqual(retained.ngroups, 2)
        self.compare(retained.sum, False)
        self.assertNotEqual(SeriesGroupBy.sum, DataFrameGroupBy.sum)
        mp.disable(restore=True)
        self.assertNotIn("sum", SeriesGroupBy.__dict__)
        self.assertIs(SeriesGroupBy.sum, DataFrameGroupBy.sum)


if __name__ == "__main__":
    unittest.main()
