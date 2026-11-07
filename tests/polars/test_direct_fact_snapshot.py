"""Direct mutable snapshots are independent, canonical Int64 values and bitmaps."""
import ctypes as c
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import NativeError, _ffi, _residency, polars as mp
    from metal_arrow._context import get_context
    from test_fused_star import stock


def mutable_slices(name, chunks):
    arrays, sources = [], []
    for pos, values in enumerate(chunks):
        prefix = pos + 1
        padded = [None] * prefix + values + [None] * 3
        words = np.array([0 if x is None else x for x in padded], dtype=np.int64)
        bits = np.packbits([x is not None for x in padded], bitorder="little")
        arrays.append(pa.Array.from_buffers(pa.int64(), len(values), [pa.py_buffer(bits), pa.py_buffer(words)],
                                            offset=prefix))
        sources.append((words, bits))
    return pl.from_arrow(pa.chunked_array(arrays), rechunk=False).rename(name), sources


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class DirectFactSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        if not cls.context.metal or not hasattr(cls.context.lib, "ma_chunked_snapshot_i64_for_gpu"):
            raise unittest.SkipTest("direct fact snapshots require the bulk Metal importer")

    def setUp(self):
        self.dim = pl.DataFrame({"customer_id": [0, 1, 2], "region_id": [None, 8, 9]})
        self.prepared = mp.prepare_dimension(self.dim)
        self.addCleanup(self.prepared.close)

    def test_mutation_of_values_and_validity_after_import(self):
        key, key_sources = mutable_slices("customer_id", [[0, 1, None], [2, None, 1, 3, None], [0, 2, None]])
        amount, amount_sources = mutable_slices("amount", [[3, None], [None, 5, -1, 6], [11, None, 9, -3, 2]])
        fact = pl.DataFrame([key, amount])
        self.assertEqual(key.chunk_lengths(), [3, 5, 3])
        self.assertEqual(amount.chunk_lengths(), [2, 4, 5])
        expected = stock(fact, self.dim)
        original_fact = fact.to_dict(as_series=False)
        before = dict(_residency.stats)
        query = self.prepared._query

        def mutate_producers_then_query(ctx, keys, amounts, *args):
            for words, bits in key_sources + amount_sources:
                words[:] = -67
                bits[:] = 0
            for name, handle in (("customer_id", keys), ("amount", amounts)):
                column = self.context.export_chunked(handle, pa.int64())
                self.assertEqual(column.to_pylist(), original_fact[name])
                self.assertEqual(column.num_chunks, 1)
                self.assertEqual(column.chunk(0).offset, 0)
            return query(ctx, keys, amounts, *args)

        with patch.object(self.prepared, "_query", mutate_producers_then_query):
            actual = self.prepared.fused_star_agg(fact)
        self.assertEqual(_residency.stats["direct_snapshot_imports"] - before["direct_snapshot_imports"], 2)
        # Each column has one coalesced validity buffer, including a partial last byte.
        self.assertEqual(_residency.stats["imported_bytes"] - before["imported_bytes"], 2 * (11 * 8 + 2))
        self.assertEqual(_residency.stats["zero_copy_bytes"], before["zero_copy_bytes"])
        assert_frame_equal(actual, expected, check_exact=True)

    def test_empty_all_valid_all_null_and_mixed_source_chunks(self):
        def array(seq):
            return pa.array(seq, type=pa.int64())

        for chunks in ([], [[], []], [[], [0, -1], [2**63 - 1, -(2**63)]], [[None] * 9, [], [None]],
                       [[None] * 5, [2**63 - 1, 2**63 - 1, -3], [], [None, 4]]):
            with self.subTest(chunks=chunks):
                source = pa.chunked_array([array(chunk) for chunk in chunks], type=pa.int64())
                with self.context.lock:
                    handle, copied = self.context.snapshot_i64_for_gpu(source)
                    try:
                        actual = self.context.export_chunked(handle, pa.int64())
                        self.assertEqual(actual.type, source.type)
                        self.assertEqual(actual.to_pylist(), source.to_pylist())
                        bitmap = (len(source) + 7) // 8 if source.null_count else 0
                        self.assertEqual(copied, len(source) * 8 + bitmap)
                    finally:
                        self.context.release("chunked", handle)
        fact = pl.DataFrame({"customer_id": [], "amount": []}, schema={"customer_id": pl.Int64, "amount": pl.Int64})
        assert_frame_equal(self.prepared.fused_star_agg(fact), stock(fact, self.dim), check_exact=True)

    def test_validation_errors_and_rollback_of_first_fact_import(self):
        fact = pl.DataFrame({"customer_id": [1, 0, 2], "amount": [7, 2, 3]})
        context = self.context
        real_snapshot = context.snapshot_i64_for_gpu
        imported = []

        def fail_on_amount(column):
            if column.to_pylist() == [7, 2, 3]:
                raise NativeError(_ffi.EINVAL, "invalid descriptor")
            handle, copied = real_snapshot(column)
            imported.append(handle)
            return handle, copied

        def owned_bytes():
            info = _ffi.MemoryInfo(c.sizeof(_ffi.MemoryInfo), 1)
            context.check(context.lib.ma_context_memory_info(context.handle, c.byref(info)))
            return info.owned_bytes

        initial = owned_bytes()
        with patch.object(context, "snapshot_i64_for_gpu", fail_on_amount), \
             patch.object(context, "release", wraps=context.release) as release, \
             patch.object(self.prepared, "_query", side_effect=AssertionError("unexpected kernel dispatch")):
            with self.assertRaises(NativeError) as error:
                self.prepared.fused_star_agg(fact)
            self.assertEqual(error.exception.status, _ffi.EINVAL)
        self.assertEqual(len(imported), 1)
        release.assert_any_call("chunked", imported[0])
        self.assertLessEqual(owned_bytes(), initial)
        assert_frame_equal(self.prepared.fused_star_agg(fact), stock(fact, self.dim), check_exact=True)

    def test_sparse_nulls_fall_back_per_column_to_avoid_bitmap_expansion(self):
        amount = pl.concat([
            pl.Series("amount", [None, 3], dtype=pl.Int64),
            pl.Series("amount", np.ones(524_288, dtype=np.int64)),
        ], rechunk=False)
        key = pl.Series("customer_id", np.arange(len(amount), dtype=np.int64) % 4)
        fact = pl.DataFrame([key, amount])
        self.assertEqual(fact["amount"].chunk_lengths(), [2, 524_288])

        # A single nullable chunk needs one bitmap byte as a separate snapshot.
        # The packed alternative would retain a bitmap for all 524,290 rows.
        with self.context.lock, self.assertRaisesRegex(NativeError, "retained buffer capacity") as rejected:
            self.context.snapshot_i64_for_gpu(pa.chunked_array(fact["amount"]))
        self.assertEqual(rejected.exception.status, _ffi.ENOTSUP)

        before = dict(_residency.stats)
        with patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as fallback:
            actual = self.prepared.fused_star_agg(fact)
        fallback.assert_called_once()
        source = fallback.call_args.args[0]
        self.assertEqual([len(chunk) for chunk in source.chunks], [2, 524_288])
        self.assertEqual(source.null_count, 1)
        self.assertEqual(_residency.stats["direct_snapshot_imports"] - before["direct_snapshot_imports"], 1)
        self.assertEqual(_residency.stats["imported_bytes"] - before["imported_bytes"], 16 * fact.height + 1)
        self.assertEqual(_residency.stats["zero_copy_bytes"], before["zero_copy_bytes"])
        assert_frame_equal(actual, stock(fact, self.dim), check_exact=True)

    def test_old_library_headroom_and_native_exports_use_existing_importer(self):
        fact = pl.DataFrame({"customer_id": [1, 2, 0], "amount": [8, 12, -3]})
        expected = stock(fact, self.dim)
        lib = self.context.lib

        class OldLibrary:
            def __getattr__(self, name):
                if name == "ma_chunked_snapshot_i64_for_gpu":
                    raise AttributeError(name)
                return getattr(lib, name)

        before = _residency.stats["direct_snapshot_imports"]
        with patch.object(self.context, "lib", OldLibrary()):
            assert_frame_equal(self.prepared.fused_star_agg(fact), expected, check_exact=True)
        with patch.object(self.context, "snapshot_i64_for_gpu", side_effect=NativeError(_ffi.EOOM, "slab too large")):
            assert_frame_equal(self.prepared.fused_star_agg(fact), expected, check_exact=True)
        self.assertEqual(_residency.stats["direct_snapshot_imports"], before)

        exported = mp.take(fact, [0, 1, 2], execution="gpu")
        copied = _residency.stats["imported_bytes"]
        assert_frame_equal(self.prepared.fused_star_agg(exported), expected, check_exact=True)
        self.assertEqual(_residency.stats["imported_bytes"], copied)
