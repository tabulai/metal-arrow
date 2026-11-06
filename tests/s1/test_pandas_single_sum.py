"""Single categorical group_sum and selected pandas inputs for grouped aggregates."""
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _ffi, _residency
from metal_arrow._pandas_segment import project_pandas


class SingleCategoricalSum(unittest.TestCase):
    @staticmethod
    def routes():
        return ["cpu", "gpu"] if ma.get_context().metal else ["cpu"]

    def test_first_seen_order_and_snapshot_width_across_dense_limit(self):
        for count in (100, 256, 257):
            labels = [f"category-{i}" for i in range(count)]
            groups = pd.Categorical.from_codes([2, 0, 2, 1], categories=labels, ordered=True)
            values = np.array([2**31 - 1, 4, 17, -9], dtype=np.int32)
            frame = pd.DataFrame({"k": groups, "v": values, "unused": [object() for _ in values]})
            for route in self.routes():
                before = dict(_residency.stats)
                actual = ma.group_sum(frame, "k", "v", execution=route, output="pandas")
                bytes_per_row = groups.codes.itemsize + 4 if count <= 256 else 16
                self.assertEqual(_residency.stats["imported_bytes"] - before["imported_bytes"], bytes_per_row * 4)
                self.assertEqual(_residency.stats["unregistered_imports"] - before["unregistered_imports"], 2)
                self.assertEqual(actual.k.tolist(), [labels[2], labels[0], labels[1]])
                self.assertEqual(actual.v.tolist(), [2**31 + 16, 4, -9])
                self.assertTrue(actual.k.cat.ordered)
                self.assertEqual(actual.k.cat.categories.tolist(), labels)
                self.assertEqual(actual.v.dtype, np.dtype("int64"))
                actual.loc[0, "v"] = 30

    def test_nulls_chunk_remapping_and_metadata(self):
        def key(codes, labels):
            return pa.DictionaryArray.from_arrays(pa.array(codes, type=pa.int8()), labels)
        keys = pa.chunked_array([key([1, None, 0], ["a", "b"]), key([0, 1, 2], ["b", "a", "c"])])
        vals = pa.chunked_array([[None, 9], [], [4, 5, None, None]], type=pa.int32())
        schema = pa.schema([pa.field("k", keys.type, metadata={"unit": "group"}), pa.field("v", pa.int32())],
                           metadata={"source": "fixture"})
        table = pa.Table.from_arrays([keys, vals], schema=schema)
        for route in self.routes():
            out = ma.group_sum(table, "k", "v", execution=route)
            self.assertEqual(out.to_pydict(), {"k": ["b", "a", "c"], "v": [5, 4, 0]})
            self.assertEqual(out["k"].chunk(0).dictionary.to_pylist(), ["a", "b", "c"])
            self.assertEqual(out.schema.metadata, schema.metadata)
            self.assertEqual(out.schema.field("k").metadata, schema.field("k").metadata)
            self.assertFalse(out.schema.field("v").nullable)

    def test_writable_input_labels_invalid_codes_and_empty(self):
        for count in (2, 257):
            labels = np.array([f"x{i}" for i in range(count)], dtype=object)
            raw = np.array([0, 1, -1, 0], dtype=np.int8 if count < 3 else np.int16)
            key = pd.Categorical.from_codes(raw, categories=pd.Index(labels, dtype=object, copy=False))
            values = np.array([-1, 2, 9, 4], np.int32)
            frame = pd.DataFrame({"g": key, "v": values}, copy=False)
            previous = ma.group_sum(frame, "g", "v")
            labels[0], values[0], raw[2] = "replaced", 12, 0
            self.assertEqual(previous.to_pydict(), {"g": ["x0", "x1"], "v": [3, 2]})
            out = ma.group_sum(frame, "g", "v", output="pandas")
            self.assertEqual(out.to_dict("list"), {"g": ["replaced", "x1"], "v": [25, 2]})
            for invalid in (-2, count):
                raw[2] = invalid
                with self.assertRaises(ma.NativeError) as err:
                    ma.group_sum(frame, "g", "v")
                self.assertEqual(err.exception.status, _ffi.EINVAL)
        empty = pd.DataFrame({"g": pd.Categorical.from_codes([-1], categories=[]), "v": np.array([1], np.int32)})
        self.assertEqual(ma.group_sum(empty, "g", "v").to_pydict(), {"g": [], "v": []})

    def test_projected_categories_checks_corruption_beside_null_and_preserves_signed_zero(self):
        raw = np.array([1, -1], np.int8)
        k = pd.Categorical.from_codes(raw, categories=["a", "b"])
        f = pd.DataFrame({"a": k, "b": pd.Categorical([None, "b"]), "v": [np.nan, -0.]}, copy=False)
        table = project_pandas(f, ["a", "b"], ["v"])
        self.assertEqual(table["a"].type.index_type, pa.int8())
        self.assertEqual(table["v"].null_count, 0)
        self.assertTrue(np.isnan(table["v"][0].as_py()))
        self.assertTrue(np.signbit(table["v"][1].as_py()))
        raw[0] = 2
        with self.assertRaises(ma.NativeError):
            ma.group_aggregate(f, ["a", "b"], {"total": ("v", "sum")})
