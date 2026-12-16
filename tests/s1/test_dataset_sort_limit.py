"""Lazy sort with a bounded head or slice must match stable full sorting."""

import ctypes as c
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _ffi as f


class DatasetSortLimitTests(unittest.TestCase):
    def test_head_uses_native_top_k_and_keeps_nulls_nans_and_stable_ties(self):
        # Large enough for the bounded CPU path. The cutoff splits a signed-zero tie.
        score = pa.chunked_array([
            [None, 3.0, 3.0, np.nan, -0.0], [0.0, None, 3.0], np.full(8192, -2.0),
        ])
        src = pa.table({"score": score, "row": np.arange(len(score))}, metadata={"source": "scores"})
        ctx = ma.get_context()
        routes = {"cpu": f.CPU, "auto": f.AUTO}
        if ctx.metal:
            routes["gpu"] = f.GPU
        for route, expected_route in routes.items():
            with self.subTest(route=route):
                query = ma.dataset(src).sort_by("score", ascending=False, nulls="first", execution=route)
                with patch.object(ctx.lib, "ma_table_top_k", wraps=ctx.lib.ma_table_top_k) as native:
                    got = query.head(7).to_arrow(execution="cpu")
                native.assert_called_once()
                args = native.call_args.args
                opts = c.cast(args[6], c.POINTER(f.TopKOptions)).contents
                self.assertEqual(args[7], expected_route)
                self.assertEqual(opts.k, 7)
                self.assertEqual(opts.null_placement, f.AT_START)
                self.assertFalse(opts.flags & f.TOP_K_DROP_NULL_ORDER)
                self.assertEqual(got["row"].to_pylist(), [0, 6, 3, 1, 2, 7, 4])
                self.assertTrue(got.schema.equals(src.schema, check_metadata=True))

    def test_slice_includes_offset_and_honors_mixed_order_with_hidden_keys(self):
        src = pa.table({
            "group": [1, 1, 2, 2, 1, 2, 2, 2],
            "score": [1, 4, 3, 2, 0, None, 2, 1],
            "row": range(8),
        })
        # The explicit direction on score overrides its ascending flag.
        keys = ["group", ("score", "asc")]
        order = [False, False]
        expected = ma.table(src).sort_by(keys, ascending=order).slice(1, 3).to_arrow().select(["row"])
        lib = ma.get_context().lib
        with patch.object(lib, "ma_table_top_k", wraps=lib.ma_table_top_k) as native:
            got = ma.dataset(src).sort_by(keys, ascending=order).slice(1, 3).select("row").to_arrow()
        native.assert_called_once()
        opts = c.cast(native.call_args.args[6], c.POINTER(f.TopKOptions)).contents
        self.assertEqual(opts.k, 4)
        self.assertTrue(got.equals(expected))
        self.assertEqual(got["row"].to_pylist(), [3, 6, 2])

    def test_bound_can_cross_a_rename_but_not_checked_arithmetic(self):
        src = pa.table({"k": [3, 2, 1, 2], "value": [(1 << 63) - 1, 4, 2, 3]})
        query = ma.dataset(src).sort_by("k")
        lib = ma.get_context().lib
        with patch.object(lib, "ma_table_top_k", wraps=lib.ma_table_top_k) as native:
            got = query.select(v=ma.col("value")).head(2).to_arrow()
        native.assert_called_once()
        self.assertEqual(got.to_pydict(), {"v": [2, 4]})
        # Only the last sorted row overflows, and the projection must still evaluate it.
        with self.assertRaises(ma.NativeError) as err:
            query.select(v=ma.col("value") + 1).head(2).collect()
        self.assertEqual(err.exception.status, f.EOVERFLOW)

    def test_sort_only_forms_and_limits_keep_eager_semantics(self):
        src = pa.table({"k": [3, 2, 1, 2], "row": range(4)})
        dup = pa.Table.from_arrays([src["k"], src["row"], src["k"]], names=["k", "row", "row"])
        # A full sort accepts duplicate sort keys and repeated payload field names.
        for source, keys in ((src, ["k", "k"]), (dup, "k")):
            with self.subTest(keys=keys):
                expected = ma.table(source).sort_by(keys).head(2).to_arrow()
                self.assertTrue(ma.dataset(source).sort_by(keys).head(2).to_arrow().equals(expected))

        query = ma.dataset(src).sort_by(("k", "descending"))
        self.assertEqual(query.head(0).to_arrow().num_rows, 0)
        self.assertEqual(query.head(2**64 + 1).to_arrow()["row"].to_pylist(), [0, 1, 3, 2])
        self.assertEqual(query.slice(1).to_arrow()["row"].to_pylist(), [1, 3, 2])
        self.assertEqual(query.slice(2**64, 1).to_arrow().num_rows, 0)
        self.assertEqual(query.filter(ma.col("k") == 1).head(1).to_arrow()["row"].to_pylist(), [2])

    def test_variable_width_payloads_are_gathered_but_string_keys_need_cpu(self):
        src = pa.table({"k": [3, 2, 1], "value": ["a", None, "c"], "items": [[9], [], [1, 2]]})
        query = ma.dataset(src).sort_by("k").head(2)
        expected = {"k": [1, 2], "value": ["c", None], "items": [[1, 2], []]}
        self.assertEqual(query.to_arrow().to_pydict(), expected)
        strings = ma.dataset(src).sort_by("value").head(1)
        self.assertEqual(strings.to_arrow()["k"].to_pylist(), [3])
        if ma.get_context().metal:
            with patch.object(ma.get_context().lib, "ma_table_sort_indices",
                              side_effect=AssertionError("unexpected full sort fallback")):
                self.assertEqual(query.to_arrow(execution="gpu").to_pydict(), expected)
            with self.assertRaises(ma.NativeError) as err:
                strings.collect(execution="gpu")
            self.assertEqual(err.exception.status, f.ENOTSUP)

    def test_top_k_fallback_does_not_swallow_backend_errors(self):
        query = ma.dataset(pa.table({"k": [3, 2, 1]})).sort_by("k").head(1)
        for status in (f.ENOTSUP, f.EOOM):
            with patch.object(ma.Table, "top_k", side_effect=ma.NativeError(status, "top_k unavailable")):
                self.assertEqual(query.to_arrow()["k"].to_pylist(), [1])
        with patch.object(ma.Table, "top_k", side_effect=ma.NativeError(f.EBACKEND, "backend failed")):
            with self.assertRaises(ma.NativeError) as err:
                query.collect()
            self.assertEqual(err.exception.status, f.EBACKEND)

    def test_limits_do_not_hide_sort_errors(self):
        ds = ma.dataset(pa.table({"k": [2, 1, 3]}))
        for n in (0, 1):
            with self.subTest(n=n):
                with self.assertRaises(KeyError):
                    ds.sort_by("missing").head(n).collect()
                with self.assertRaisesRegex(ValueError, "ascending sequence length"):
                    ds.sort_by("k", ascending=[True, False]).head(n).collect()
                with self.assertRaisesRegex(ValueError, "invalid sort direction"):
                    ds.sort_by([("k", "unknown")]).head(n).collect()
                with self.assertRaisesRegex(ValueError, "nulls"):
                    ds.sort_by("k", nulls="unknown").head(n).collect()
