"""Check mixed pandas and Arrow group reductions against explicit group results."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma


def routes():
    return ("cpu", "gpu") if ma.get_context().metal else ("cpu",)


class GroupAggregateTest(unittest.TestCase):
    def test_independent_missing_measures_and_first_seen_groups(self):
        labels = ["unused", "third", "first", "second"]
        frame = pd.DataFrame({
            "key": pd.Categorical(["third", "first", None, "third", "second", "first"],
                                  categories=labels, ordered=True),
            "n": pd.array([7, None, 500, -9, None, None], dtype="Int32"),
            "x": np.array([np.nan, 1.5, 99., 4., np.nan, -0.5]),
        })
        plan = {"n": ("n", "sum"), "n_avg": ("n", "mean"), "mean": ("x", "mean"),
                "total": ("x", "sum"), "size": ("x", "size")}
        for route in routes():
            for source in (frame, pa.Table.from_pandas(frame, preserve_index=False)):
                with self.subTest(route=route, source=type(source).__name__):
                    answer = ma.group_aggregate(source, "key", plan, output="pandas", execution=route)
                    self.assertEqual(answer["key"].tolist(), ["third", "first", "second"])
                    self.assertEqual(answer["key"].cat.categories.tolist(), labels)
                    self.assertTrue(answer["key"].cat.ordered)
                    self.assertEqual(answer["n"].tolist(), [-2, 0, 0])
                    self.assertEqual(answer["size"].tolist(), [2, 2, 1])
                    np.testing.assert_allclose(answer["n_avg"], [-1., np.nan, np.nan], equal_nan=True)
                    np.testing.assert_allclose(answer["mean"], [4., .5, np.nan], equal_nan=True)
                    self.assertEqual(answer["total"].tolist(), [4., 1., 0.])

    def test_wide_keys_sign_bits_duplicates_and_singletons(self):
        lo, hi = -(2**31), 2**31-1
        keys = ["a", "b", "c", "d", "e", "f"]
        rng = np.random.default_rng(77)
        frame = pd.DataFrame(rng.choice(np.array([lo, -1, 0, 9, hi], dtype="int32"),
                                        (100, len(keys))), columns=keys)
        frame = pd.concat([frame, frame.iloc[2:15], frame.iloc[:5]], ignore_index=True)
        frame["x"] = np.arange(len(frame), dtype=np.float64) / 2 - 5
        expected = frame.groupby(keys, as_index=False, sort=False).agg(v=("x", "sum"), n=("x", "size"))
        source = frame.assign(unrelated=[object()] * len(frame))
        for route in routes():
            result = ma.group_aggregate(source, keys, {"v": ("x", "sum"), "n": ("x", "size")},
                                        execution=route, output="pandas")
            pd.testing.assert_frame_equal(result, expected)
            result.loc[0, "a"] = 27
            self.assertNotEqual(frame.loc[0, "a"], 27)

    def test_aliases_and_output_snapshots(self):
        labels = np.array(["beta", "alpha", "unused"], dtype=object)
        codes = np.array([1, 0, 1], dtype=np.int8)
        values = np.array([3., -4., 0.5])
        frame = pd.DataFrame({
            "key": pd.Categorical.from_codes(codes, categories=pd.Index(labels, dtype=object, copy=False)),
            "x": values}, copy=False)
        plan = {"x": ("x", "sum")}
        old = ma.group_aggregate(frame, "key", plan, output="pandas")
        old_arrow = ma.group_aggregate(frame, "key", plan)
        labels[1], codes[1], values[1] = "new", 1, 5.
        new = ma.group_aggregate(frame, "key", plan, output="pandas")
        self.assertEqual(new.to_dict("list"), {"key": ["new"], "x": [8.5]})
        self.assertEqual(old.to_dict("list"), {"key": ["alpha", "beta"], "x": [3.5, -4.]})
        self.assertEqual(old_arrow.to_pydict(), old.to_dict("list"))
        old.loc[0, "x"] = 11.
        self.assertEqual(old_arrow["x"][0].as_py(), 3.5)
        labels[1] = labels[0]
        with self.assertRaises((ValueError, ma.NativeError)):
            ma.group_aggregate(frame, "key", plan)

    def test_label_mutation_during_code_snapshot(self):
        from metal_arrow import _aggregate
        backing = bytearray(b"ab")
        labels = pa.Array.from_buffers(pa.string(), 2, [None, pa.py_buffer(np.array([0, 1, 2], np.int32)),
                                                       pa.py_buffer(backing)])
        codes = pa.array([1, 0, 1], type=pa.int8())
        table = pa.table({"key": pa.DictionaryArray.from_arrays(codes, labels),
                          "v": pa.array([2, 7, 4], type=pa.int32())})
        original = _aggregate._snapshot

        def mutate_then_copy(context, column, capture=None):
            backing[1] = ord("a")
            return original(context, column, capture)

        with patch.object(_aggregate, "_snapshot", side_effect=mutate_then_copy):
            answer = ma.group_aggregate(table, "key", {"sum": ("v", "sum")}, output="pandas")
        self.assertEqual(answer.to_dict("list"), {"key": ["b", "a"], "sum": [6, 7]})
        with self.assertRaises(ValueError):
            ma.group_aggregate(table, "key", {"sum": ("v", "sum")})

    def test_unmasked_single_key_reuses_captured_buffers(self):
        from metal_arrow import primitives
        if not hasattr(ma.get_context().lib, "ma_column_get_values_buffer"):
            self.skipTest("loaded library predates native values-buffer access")
        frame = pd.DataFrame({"k": np.array([5, -4, -4, 5, 12], np.int32),
                              "i": np.array([2**31-1, 1, -10, 2**31-1, -7], np.int32),
                              "x": np.array([1., 3., -1., 4., 7.])})
        plan = {"n": ("i", "sum"), "avg": ("x", "mean"), "size": ("i", "size")}
        with patch.object(primitives._Call, "buffer", side_effect=AssertionError("unexpected second import")):
            for route in routes():
                got = ma.group_aggregate(frame, "k", plan, execution=route, output="pandas")
                self.assertEqual(got.to_dict("list"), {"k": [5, -4, 12], "n": [2**32-2, -9, -7],
                                                     "avg": [2.5, 1., 7.], "size": [2, 2, 1]})

    def test_empty_and_all_missing_groups(self):
        frame = pd.DataFrame({"key": pd.Categorical([None, None], categories=["later"]),
                              "value": np.array([1, 2], dtype=np.int32)})
        for source in (frame, frame.iloc[:0]):
            for route in routes():
                answer = ma.group_aggregate(source, ["key"], {"total": ("value", "sum")},
                                            output="pandas", execution=route)
                self.assertEqual(answer.shape, (0, 2))
                self.assertEqual(answer["key"].cat.categories.tolist(), ["later"])
                self.assertEqual(answer["total"].dtype, np.dtype("int64"))
