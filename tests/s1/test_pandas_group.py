"""Regression coverage for fresh categorical snapshots and large native imports."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma


class PandasGroupTest(unittest.TestCase):
    def test_projected_columns_slices_and_unused_categories(self):
        df = pd.DataFrame({"k": pd.Categorical(["b", None, "a", "b", "a", None],
                                               categories=["a", "unused", "b"], ordered=True),
                           "h": np.array([3, 0, -4, 2, 5, 8], dtype=np.int32),
                           "l": np.array([5, 1, 8, 4, -2, 2], dtype=np.int32)})
        for selection in (df.iloc[::-1], df.iloc[::2], df.iloc[:0]):
            arrow = pa.Table.from_pandas(selection, preserve_index=False)
            wider = selection.assign(unused=[object() for _ in range(len(selection))])
            for route in (["cpu", "gpu"] if ma.get_context().metal else ["cpu"]):
                expected = ma.group_max_minus_min(arrow, "k", "h", "l", execution=route)
                actual = ma.group_max_minus_min(wider, "k", "h", "l", execution=route)
                self.assertTrue(expected.equals(actual))
                result = ma.group_max_minus_min(wider, "k", "h", "l", execution=route, output="pandas")
                pd.testing.assert_frame_equal(result, expected.to_pandas())

    def test_mutable_aliases_are_snapshotted_each_call(self):
        labels = np.array(["b", "a"], dtype=object)
        categories = pd.Index(labels, dtype=object, copy=False)
        codes = np.array([0, 1, 0, -1], dtype=np.int8)
        k = pd.Categorical.from_codes(codes, categories=categories)
        high = np.array([5, -3, 2, 7], dtype=np.int32)
        frame = pd.DataFrame({"k": k, "h": high, "l": np.zeros(4, dtype=np.int32)}, copy=False)
        query = lambda fmt: ma.group_max_minus_min(frame, "k", "h", "l", output=fmt)
        previous, arrow = query("pandas"), query("arrow")
        labels[0], high[0], codes[3] = "new", 21, 1
        current = query("pandas")
        self.assertEqual(previous.k.tolist(), ["b", "a"])
        self.assertEqual(previous.max_minus_min.tolist(), [5, -3])
        self.assertEqual(arrow.to_pydict(), {"k": ["b", "a"], "max_minus_min": [5, -3]})
        self.assertEqual(current.k.tolist(), ["new", "a"])
        self.assertEqual(current.max_minus_min.tolist(), [21, 7])
        current.loc[0, "max_minus_min"] = 19
        current.loc[0, "k"] = "a"
        self.assertEqual(current.iloc[0].tolist(), ["a", 19])
        for invalid in ("a", None):
            labels[0] = invalid
            for fmt in ("pandas", "arrow"):
                with self.assertRaises(ValueError):
                    query(fmt)
        labels[0] = "b"
        for invalid in (-2, 2):
            codes[0] = invalid
            with self.assertRaises(ma.NativeError):
                query("pandas")

    def test_arrow_backed_string_labels_keep_their_own_bytes(self):
        data = bytearray(b"ab")
        array = pa.Array.from_buffers(pa.large_string(), 2, [
            None, pa.py_buffer(np.array([0, 1, 2], dtype=np.int64)), pa.py_buffer(data)])
        labels = pd.Index(pd.array(array, dtype=pd.StringDtype(storage="pyarrow")))
        f = pd.DataFrame({"k": pd.Categorical.from_codes([0, 1], categories=labels),
                          "v": np.array([1, 2], dtype=np.int32)})
        original = ma.group_max_minus_min(pa.Table.from_pandas(f), "k", "v", "v").to_pandas()
        pandas_result = ma.group_max_minus_min(f, "k", "v", "v", output="pandas")
        arrow_result = ma.group_max_minus_min(f, "k", "v", "v")
        pd.testing.assert_frame_equal(original, pandas_result)
        data[0] = ord("x")
        self.assertEqual(labels.tolist(), ["x", "b"])
        self.assertEqual(pandas_result.k.tolist(), ["a", "b"])
        self.assertEqual(arrow_result["k"].to_pylist(), ["a", "b"])
        self.assertEqual(ma.group_max_minus_min(f, "k", "v", "v", output="pandas").k.tolist(), ["x", "b"])

    def test_generic_fallback_for_nullable_measures(self):
        f = pd.DataFrame({"k": pd.Categorical(["x", "y", "x"]),
                          "h": pd.array([None, None, 5], dtype="Int32"),
                          "l": pd.array([3, 2, None], dtype="Int32")})
        actual = ma.group_max_minus_min(f, "k", "h", "l", output="pandas")
        expected = ma.group_max_minus_min(pa.Table.from_pandas(f), "k", "h", "l").to_pandas()
        pd.testing.assert_frame_equal(actual, expected)

    def test_large_unaligned_native_snapshot_includes_tail(self):
        ctx = ma.get_context()
        source = np.arange((32 << 20) + 14, dtype=np.uint8)
        values = pa.array(source).slice(1)
        expected = source[1:].copy()
        handle, copied = ctx.import_array(values, pa.field("v", values.type))
        try:
            self.assertEqual(copied, len(expected))
            source.fill(37)
            np.testing.assert_array_equal(ctx.export_column(handle).to_numpy(), expected)
        finally:
            ctx.release("column", handle)
