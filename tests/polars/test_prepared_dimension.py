"""Snapshot isolation, native reuse and Polars parity for a prepared dimension."""
import copy
import ctypes as c
import gc
from importlib.util import find_spec
from random import Random
import pickle
import unittest
from unittest.mock import patch
import weakref

import numpy as np

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal
    import pyarrow as pa

    from metal_arrow import NativeError, _ffi, _residency, polars as mp
    from metal_arrow._context import Context, get_context
    from test_fused_star import frames, stock


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class PreparedDimensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error

    def require_metal(self):
        if not self.context.metal:
            self.skipTest("prepared dimension requires Metal")

    def test_two_columns_at_prepare_two_columns_per_query(self):
        self.require_metal()
        fact, dim = frames([0, 1, 2, None], [1, None, 3, 5], [2, 0, 1], [None, 0, 1])
        fact = fact.rename({"customer_id": "id", "amount": "sales"}).with_columns(pl.lit("extra").alias("area"))
        dim = dim.rename({"customer_id": "id", "region_id": "area"}).with_columns(pl.lit(True).alias("ignored"))
        ctx = self.context
        with patch.object(ctx, "import_chunked", wraps=ctx.import_chunked) as imports, \
             patch.object(ctx, "snapshot_i64_for_gpu", wraps=ctx.snapshot_i64_for_gpu) as snapshots, \
             patch.object(ctx.lib, "ma_prepare_dimension_i64", wraps=ctx.lib.ma_prepare_dimension_i64) as builds:
            with mp.prepare_dimension(dim, on="id", region="area") as prepared:
                self.assertEqual(prepared.copied_bytes, 3 * 16 + 1)
                dimension_imports = snapshots if hasattr(ctx.lib, "ma_chunked_snapshot_i64_for_gpu") else imports
                self.assertEqual([call.args[0].to_pylist() for call in dimension_imports.call_args_list],
                                 [[2, 0, 1], [None, 0, 1]])
                for threshold in (0, 1, 5):
                    imports.reset_mock()
                    snapshots.reset_mock()
                    actual = prepared.fused_star_agg(fact, amount="sales", threshold=threshold)
                    assert_frame_equal(actual, stock(fact, dim, on="id", amount="sales", region="area",
                                                     threshold=threshold), check_exact=True)
                    fact_imports = snapshots if hasattr(ctx.lib, "ma_chunked_snapshot_i64_for_gpu") else imports
                    self.assertEqual([call.args[0].to_pylist() for call in fact_imports.call_args_list],
                                     [fact["id"].to_list(), fact["sales"].to_list()])
        builds.assert_called_once()

    def test_sparse_dense_reuse_empty_inputs_and_wrapping_sums(self):
        self.require_metal()
        rng = Random(7331)
        lo, hi = -(1 << 63), (1 << 63) - 1
        for domain in ([], [None, None], list(range(850)), [lo, hi, *range(-3000, 3000, 7), None, None]):
            with self.subTest(size=len(domain)):
                # One sparse region per non-null dimension row forces the
                # group hash table to grow during a query. Keep matched null regions too.
                regions = [None if i % 9 == 0 else i - 10000 for i in range(len(domain))]
                _, dim = frames([], [], domain, regions)
                if dim.height:
                    dim = pl.concat([dim.head(17), dim.slice(17)], rechunk=False)
                with mp.prepare_dimension(dim) as prepared:
                    for threshold in (lo, hi, 0):
                        keys = [*domain, *rng.choices([*domain, None, 99999], k=1501)]
                        values = rng.choices([None, lo, hi, 1, 7, -2, -9], k=len(keys))
                        fact, _ = frames(keys, values, [], [])
                        fact = pl.DataFrame([pl.concat([fact["customer_id"].head(7), fact["customer_id"].slice(7)], rechunk=False),
                                             pl.concat([fact["amount"].head(5), fact["amount"].slice(5)], rechunk=False)])
                        assert_frame_equal(prepared.fused_star_agg(fact, threshold=threshold),
                                           stock(fact, dim, threshold=threshold), check_exact=True)
                    empty = fact.head(0)
                    assert_frame_equal(prepared.fused_star_agg(empty), stock(empty, dim), check_exact=True)

    def test_dimension_mutation_deletion_and_new_facts(self):
        self.require_metal()
        keys = np.array([0, 1, 2], dtype=np.int64)
        regions = np.array([9, 2, 7], dtype=np.int64)
        bitmap = bytearray([0b101])
        region = pa.Array.from_buffers(pa.int64(), 3, [pa.py_buffer(bitmap), pa.py_buffer(regions)])
        dim = pl.DataFrame([pl.Series("customer_id", keys), pl.from_arrow(region).rename("region_id")])
        dim_ref = weakref.ref(dim)
        amounts = np.array([5, 7, 9], dtype=np.int64)
        fact = pl.DataFrame({"customer_id": [0, 1, 2], "amount": amounts})
        with mp.prepare_dimension(dim) as prepared:
            first = prepared.fused_star_agg(fact)
            keys[0], regions[0], bitmap[0], amounts[0] = 42, 99, 0b110, 8
            self.assertEqual(dim.rows(), [(42, None), (1, 2), (2, 7)])
            del dim, region, keys, regions, bitmap
            gc.collect()
            self.assertIsNone(dim_ref())
            second = prepared.fused_star_agg(fact)
        self.assertEqual(first.rows(), [(9, 1, 1, 5), (None, 1, 1, 7), (7, 1, 1, 9)])
        self.assertEqual(second.rows(), [(9, 1, 1, 8), (None, 1, 1, 7), (7, 1, 1, 9)])

    def test_forces_private_copies_of_recognized_native_exports(self):
        self.require_metal()
        fact, source = frames([0, 1], [3, 5], [0, 1], [11, 22])
        dim = mp.take(source, [0, 1], execution="gpu")
        # The ordinary validated importer recognizes these exact native-owned
        # buffers. A retained dimension must isolate even a foreign writer.
        with mp.prepare_dimension(dim) as prepared:
            self.assertEqual(prepared.copied_bytes, 32)
            for name, new_value in (("customer_id", 99), ("region_id", 77)):
                chunk = pa.chunked_array(dim[name]).chunk(0)
                buffer = chunk.buffers()[1]
                c.c_int64.from_address(buffer.address + chunk.offset * 8).value = new_value
            self.assertEqual(dim.rows(), [(99, 77), (1, 22)])
            self.assertEqual(prepared.fused_star_agg(fact).rows(), [(11, 1, 1, 3), (22, 1, 1, 5)])

    def test_bulk_dimension_fallback_preserves_private_copies_and_fact_counter(self):
        self.require_metal()
        if not hasattr(self.context.lib, "ma_chunked_snapshot_i64_for_gpu"):
            self.skipTest("requires the bulk snapshot importer")
        rows = 524_290
        region = pl.concat([
            pl.Series("region_id", [None, 3], dtype=pl.Int64),
            pl.Series("region_id", np.ones(rows - 2, dtype=np.int64)),
        ], rechunk=False)
        dim = pl.DataFrame([pl.Series("customer_id", np.arange(rows, dtype=np.int64)), region])
        fact, _ = frames([0, 1, rows - 1, rows], [2, 3, 5, 7], [], [])
        expected = stock(fact, dim)
        context = self.context
        with context.lock, self.assertRaises(NativeError) as rejected:
            context.snapshot_i64_for_gpu(pa.chunked_array(region))
        self.assertEqual(rejected.exception.status, _ffi.ENOTSUP)
        before = dict(_residency.stats)
        with patch.object(context, "import_array", wraps=context.import_array) as fallback:
            with mp.prepare_dimension(dim) as prepared:
                self.assertEqual(prepared.copied_bytes, rows * 16 + 1)
                self.assertEqual(_residency.stats["imported_bytes"] - before["imported_bytes"], rows * 16 + 1)
                self.assertEqual(_residency.stats["direct_snapshot_imports"], before["direct_snapshot_imports"])
                self.assertEqual([len(call.args[0]) for call in fallback.call_args_list], [2, rows - 2])
                self.assertTrue(all(call.kwargs["copy_always"] for call in fallback.call_args_list))
                assert_frame_equal(prepared.fused_star_agg(fact), expected, check_exact=True)

    def test_old_library_dimension_snapshot_compatibility(self):
        self.require_metal()
        fact, dim = frames([0, 1, None], [3, 5, 7], [0, 1], [11, None])
        expected = stock(fact, dim)
        context, lib = self.context, self.context.lib

        class OldLibrary:
            def __getattr__(self, name):
                if name == "ma_chunked_snapshot_i64_for_gpu":
                    raise AttributeError(name)
                return getattr(lib, name)

        with patch.object(context, "lib", OldLibrary()), \
             patch.object(context, "import_array", wraps=context.import_array) as imports:
            with mp.prepare_dimension(dim) as prepared:
                self.assertEqual(prepared.copied_bytes, 33)
                self.assertEqual(len(imports.call_args_list), 2)
                self.assertTrue(all(call.kwargs["copy_always"] for call in imports.call_args_list))
                assert_frame_equal(prepared.fused_star_agg(fact), expected, check_exact=True)

    def test_closed_context_fork_guard_gc_and_idempotent_release(self):
        self.require_metal()
        fact, dim = frames([1], [7], [1], [3])
        ctx = Context(lib=self.context.lib, storage=_ffi.METAL_STORAGE)
        try:
            with patch.object(mp, "get_context", return_value=ctx):
                with patch.object(ctx.lib, "ma_prepared_dimension_release",
                                  wraps=ctx.lib.ma_prepared_dimension_release) as releases:
                    prepared = mp.prepare_dimension(dim)
                    for copier in (copy.copy, copy.deepcopy, pickle.dumps):
                        with self.assertRaises(TypeError):
                            copier(prepared)
                    with patch.object(ctx, "pid", -1), self.assertRaisesRegex(RuntimeError, "another process"):
                        prepared.fused_star_agg(fact)
                    with patch.object(mp, "get_context", return_value=self.context), \
                         self.assertRaisesRegex(RuntimeError, "another context"):
                        prepared.fused_star_agg(fact)
                    prepared.close()
                    prepared.close()
                    releases.assert_called_once()
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        prepared.fused_star_agg(fact)
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        with prepared:
                            pass
                    orphan = mp.prepare_dimension(dim)
                    reference = weakref.ref(orphan)
                    del orphan
                    gc.collect()
                    self.assertIsNone(reference())
                    self.assertEqual(releases.call_count, 2)
                    last = mp.prepare_dimension(dim)
                    ctx.close()
                    with self.assertRaisesRegex(RuntimeError, "closed"):
                        last.fused_star_agg(fact)
                    last.close()
                    self.assertEqual(releases.call_count, 3)
        finally:
            ctx.close()

    def test_invalid_inputs_and_duplicates_fail_at_prepare(self):
        _, dim = frames([], [], [None, 5, 3, 5], [1, 2, 3, 4])
        with self.assertRaises(TypeError):
            mp.prepare_dimension(dim.lazy())
        with self.assertRaises(TypeError):
            mp.prepare_dimension(dim.with_columns(pl.col("region_id").cast(pl.Int32)))
        with self.assertRaises(pl.exceptions.ColumnNotFoundError):
            mp.prepare_dimension(dim, on="missing")
        with self.assertRaises(pl.exceptions.DuplicateError):
            mp.prepare_dimension(dim.rename({"region_id": "rows"}), region="rows")
        with self.assertRaises(NativeError) as error:
            mp.prepare_dimension(dim)
        self.assertEqual(error.exception.status, _ffi.ENOTSUP)
        if self.context.metal:
            _, sparse = frames([], [], [-(1 << 63), 99, -(1 << 63)], [1, None, 2])
            with self.assertRaises(NativeError) as error:
                mp.prepare_dimension(sparse)
            self.assertEqual(error.exception.status, _ffi.ENOTSUP)


if __name__ == "__main__":
    unittest.main()
