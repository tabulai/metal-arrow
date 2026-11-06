"""Parity of the qualified unchanged pandas left-merge call and its fallbacks."""

from contextlib import contextmanager
import unittest
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa

import metal_arrow.pandas as mp
from r4_pilot_test_support import staged_pilot


def frame(keys, values, name):
    return pd.DataFrame({"id": pd.array(keys, dtype="int64[pyarrow]"), name: values})


class PandasLeftJoinTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(staged_pilot())
        mp.enable(operations=["left_join"], min_rows=0, strict=True)
        if mp.status()["relational_hooks"].get("left_join") != "installed":
            self.skipTest("pandas left-join hook is unqualified in this environment")
        mp.reset_stats()

    @contextmanager
    def stock(self):
        with mp.disabled(), warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            yield seen

    def compare(self, op, *, native):
        with self.stock() as stock_warnings:
            expected = op()
        mp.reset_stats()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            actual = op()
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        for column in actual:
            if isinstance(actual[column].dtype, pd.ArrowDtype):
                lengths = lambda frame: [len(c) for c in frame[column].array._pa_array.chunks]
                self.assertEqual(lengths(actual), lengths(expected))
        self.assertEqual([(w.category, str(w.message)) for w in seen],
                         [(w.category, str(w.message)) for w in stock_warnings])
        self.assertEqual(mp.status()["calls"].get("left_join", {}).get("native", 0), int(native))
        return actual

    def test_pandas_owns_suffixes_missing_rows_and_validation(self):
        edge = (1 << 63) - 1
        left = frame([None, -4, 9, 8, edge, edge - 1, -4], list("abcdefg"), "payload")
        right = frame([edge, None, -4, edge - 1], [4, 3, 2, 1], "payload")
        left.index = list("zyxxwvu")
        right.index = [9, 8, 7, 6]
        result = self.compare(lambda: left.merge(right, on="id", how="left", sort=False,
                                                 suffixes=("_fact", "_dim"), validate="many_to_one"), native=True)
        self.assertEqual(result.columns.tolist(), ["id", "payload_fact", "payload_dim"])
        self.assertTrue(result.index.identical(pd.RangeIndex(len(left))))

    def test_contiguous_and_shuffled_intp_indexers(self):
        left = frame([2, 0, 1], [0, 1, 2], "L")
        for keys in ([2, 0, 1], [1, 2, 0]):
            with self.subTest(keys=keys):
                right = frame(keys, pd.array([11, pd.NA, 33], dtype="int64[pyarrow]"), "R")
                self.compare(lambda: pd.merge(left, right, on="id", how="left"), native=True)

    def test_sliced_chunked_keys_dispatch_and_copy_on_write(self):
        from metal_arrow._context import get_context

        probe = pa.chunked_array([pa.array([88, 2, None, 5]).slice(1), pa.array([3, 1, 2])])
        build = pa.chunked_array([pa.array([99, 3]).slice(1), pa.array([None, 2, 1])])
        left = frame(pd.arrays.ArrowExtensionArray(probe), range(6), "L")
        right = frame(pd.arrays.ArrowExtensionArray(build), range(4), "R")
        metal = get_context().metal
        mp.configure(execution="gpu" if metal else "cpu")
        actual = self.compare(lambda: left.merge(right, on="id", how="left"), native=True)
        dispatches = mp.status()["calls"]["left_join"].get("gpu_dispatches", 0)
        self.assertEqual(dispatches > 0, metal)
        actual.loc[0, ["L", "R"]] = -42
        self.assertEqual(left["L"].tolist(), list(range(6)))
        self.assertEqual(right["R"].tolist(), list(range(4)))

    def test_duplicate_dimensions_delegate_under_strict(self):
        left = frame([7, 9, None], [0, 1, 2], "L")
        for keys in ([7, 9, 7], [None, 9, None]):
            with self.subTest(keys=keys):
                right = frame(keys, [0, 1, 2], "position")
                self.compare(lambda: left.merge(right, on="id", how="left"), native=False)
                self.assertIn("left_join: duplicate right keys", mp.status()["fallback_reasons"])
                with self.stock(), self.assertRaises(pd.errors.MergeError) as stock:
                    left.merge(right, on="id", how="left", validate="many_to_one")
                with self.assertRaises(pd.errors.MergeError) as patched:
                    left.merge(right, on="id", how="left", validate="many_to_one")
                self.assertEqual(str(patched.exception), str(stock.exception))

    def test_other_merges_delegate(self):
        left = frame([1, 2], [1, 2], "a")
        right = frame([2, 3], [2, 3], "a")
        cases = [
            lambda: left.merge(right, on="id", how="inner"),
            lambda: left.merge(right, on="id", how="left_anti"),
            lambda: left.merge(right, on="id", how="left", sort=True),
            lambda: left.merge(right, on="id", how="left", indicator=True),
            lambda: left.merge(right, left_on="id", right_on="id", how="left"),
            lambda: left.merge(right, on=["id", "a"], how="left"),
            lambda: left.merge(right.iloc[:0], on="id", how="left"),
            lambda: left.iloc[:0].merge(right, on="id", how="left"),
            lambda: left.set_index("id").merge(right.set_index("id"), on="id", how="left"),
            lambda: left.astype({"id": "int64"}).merge(right.astype({"id": "int64"}), on="id", how="left"),
        ]
        for op in cases:
            with self.subTest(operation=op.__code__.co_firstlineno):
                self.compare(op, native=False)

    def test_dimension_mutation_visible_across_calls(self):
        keys = np.array([4, 1], dtype=np.int64)
        right = pd.DataFrame({"id": pd.arrays.ArrowExtensionArray(pa.array(keys)), "R": [8, 9]}, copy=False)
        left = frame([1, 2, 4], [1, 2, 3], "L")
        op = lambda: left.merge(right, on="id", how="left")
        first = self.compare(op, native=True)
        keys[1] = 2
        next_result = self.compare(op, native=True)
        self.assertEqual(first["R"].isna().tolist(), [False, True, False])
        self.assertEqual(next_result["R"].isna().tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
