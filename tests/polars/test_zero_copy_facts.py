"""Ownership, fallback and parity for fresh fact imports into a prepared star query."""
import ctypes as c
import gc
from importlib.util import find_spec
import mmap
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pyarrow as pa

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import NativeError, _ffi, _residency, polars as mp
    from metal_arrow._context import get_context
    from test_fused_star import stock


def immutable_buffer(payload):
    padding = bytes(mmap.PAGESIZE)
    owner = b"".join((padding, payload, padding))
    return owner, pa.py_buffer(owner).slice(len(padding), len(payload))


def immutable_column(name, chunks):
    owners, arrays = [], []
    for chunk in chunks:
        encoded = np.array([0 if x is None else x for x in chunk], dtype=np.int64)
        owner, values = immutable_buffer(encoded.tobytes())
        owners.append(owner)
        bitmap = None
        if None in chunk:
            bits = np.packbits([v is not None for v in chunk], bitorder="little")
            owner, bitmap = immutable_buffer(bits.tobytes())
            owners.append(owner)
        arrays.append(pa.Array.from_buffers(pa.int64(), len(chunk), [bitmap, values]))
    return pl.from_arrow(pa.chunked_array(arrays), rechunk=False).rename(name), tuple(owners)


def immutable_inputs():
    keys = [0, 1, None, 7, 5, 2] * 16
    amounts = [5, None, -9, 11, 3, 6, None, 7] * 12
    key, keys_owners = immutable_column("customer_id", [keys[:32], keys[32:]])
    amount, amounts_owners = immutable_column("amount", [amounts[:56], amounts[56:]])
    return pl.DataFrame([key, amount]), keys_owners + amounts_owners


def pointers(chunk):
    validity, values = chunk.buffers()
    return (None if validity is None else validity.address + chunk.offset // 8,
            values.address + chunk.offset * 8)


def import_totals():
    return (_residency.stats["imported_bytes"], _residency.stats["zero_copy_bytes"])


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class ZeroCopyFactsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        if not cls.context.metal:
            raise unittest.SkipTest("prepared star queries require Metal")

    def setUp(self):
        self.dim = pl.DataFrame({"customer_id": [1, 0, 2], "region_id": [4, 10, None]})
        self.prepared = mp.prepare_dimension(self.dim)
        self.addCleanup(self.prepared.close)

    def borrowed_capacity(self):
        info = _ffi.MemoryInfo(c.sizeof(_ffi.MemoryInfo), 1)
        self.context.check(self.context.lib.ma_context_memory_info(self.context.handle, c.byref(info)))
        return info.borrowed_bytes

    def test_exact_original_pointers_for_both_nullable_chunked_columns(self):
        fact, owners = immutable_inputs()
        self.assertEqual(fact["customer_id"].chunk_lengths(), [32, 64])
        self.assertEqual(fact["amount"].chunk_lengths(), [56, 40])
        expected = stock(fact, self.dim)
        self.assertIn(None, expected["region_id"].to_list())
        sources = [[pointers(chunk) for chunk in pa.chunked_array(fact[name]).chunks] for name in fact.columns]
        real_query = self.prepared._query

        def inspect_and_run(context, key, amount, *args):
            # Verify addresses on the actual handles used by the GPU kernel.
            for original, handle in zip(sources, (key, amount), strict=True):
                native = self.context.export_chunked(handle, pa.int64())
                self.assertEqual([pointers(chunk) for chunk in native.chunks], original)
            self.assertGreater(self.borrowed_capacity(), 0)
            return real_query(context, key, amount, *args)

        copied, borrowed = import_totals()
        with patch.object(self.prepared, "_query", inspect_and_run):
            result = self.prepared.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owners)
        expected_bytes = 2 * (96 * 8 + 96 // 8)
        self.assertEqual(import_totals(), (copied, borrowed + expected_bytes))
        self.assertEqual(self.borrowed_capacity(), 0)
        frame_ref = weakref.ref(fact)
        del owners, fact
        gc.collect()
        self.assertIsNone(frame_ref())
        assert_frame_equal(result, expected, check_exact=True)

    def test_missing_final_bitmap_releases_partial_imports_and_can_retry(self):
        fact, owners = immutable_inputs()
        with self.assertRaises(NativeError) as rejected:
            self.prepared.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owners[:-1])
        self.assertEqual(rejected.exception.status, _ffi.ENOTSUP)
        self.assertEqual(self.borrowed_capacity(), 0)
        # The final amount chunk has a proven values buffer but unproven
        # validity. Auto takes a complete snapshot of that chunk.
        copied, borrowed = import_totals()
        actual = self.prepared.fused_star_agg(fact, import_mode="auto", immutable_owner=owners[:-1])
        snapshot = 40 * 8 + 5
        self.assertEqual(import_totals(), (copied + snapshot, borrowed + 2 * (96 * 8 + 12) - snapshot))
        expected = stock(fact, self.dim)
        assert_frame_equal(actual, expected, check_exact=True)
        actual = self.prepared.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owners)
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(self.borrowed_capacity(), 0)

    def test_readonly_numpy_is_mutable_via_alias(self):
        fact, owners = immutable_inputs()
        amounts = np.arange(fact.height, dtype=np.int64)
        readonly = amounts.view()
        readonly.flags.writeable = False
        fact = pl.DataFrame([fact["customer_id"], pl.Series("amount", readonly)])
        with self.assertRaises(NativeError):
            self.prepared.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owners)
        copied, borrowed = import_totals()
        result = self.prepared.fused_star_agg(fact, import_mode="auto", immutable_owner=owners)
        self.assertEqual(import_totals(), (copied + amounts.nbytes, borrowed + 96 * 8 + 12))
        first = stock(fact, self.dim)
        amounts[:] = -42
        # The default keeps PR #12's per-call snapshot behavior.
        copied, borrowed = import_totals()
        updated = self.prepared.fused_star_agg(fact)
        self.assertEqual(import_totals(), (copied + 2 * 96 * 8 + 12, borrowed))
        assert_frame_equal(result, first, check_exact=True)
        assert_frame_equal(updated, stock(fact, self.dim), check_exact=True)
        self.assertEqual(updated.height, 0)

    def test_sliced_validity_empty_and_invalid_witnesses(self):
        fact, owners = immutable_inputs()
        for source in (fact.slice(8, 16), fact.head(0)):
            actual = self.prepared.fused_star_agg(source, import_mode="zero_copy", immutable_owner=owners)
            assert_frame_equal(actual, stock(source, self.dim), check_exact=True)
        for source, witness in ((fact.slice(3, 16), owners), (fact.head(13), owners),
                                (fact, tuple(bytes(bytearray(o)) for o in owners))):
            with self.assertRaises(NativeError) as rejected:
                self.prepared.fused_star_agg(source, import_mode="zero_copy", immutable_owner=witness)
            self.assertEqual(rejected.exception.status, _ffi.ENOTSUP)
            actual = self.prepared.fused_star_agg(source, import_mode="auto", immutable_owner=witness)
            assert_frame_equal(actual, stock(source, self.dim), check_exact=True)
        for invalid in (bytearray(owners[0]), memoryview(owners[0]), (owners[0], bytearray(1))):
            with self.assertRaises(TypeError):
                self.prepared.fused_star_agg(fact, import_mode="auto", immutable_owner=invalid)
        with self.assertRaises(ValueError):
            self.prepared.fused_star_agg(fact, import_mode="zero_copy")
        with self.assertRaises(ValueError):
            self.prepared.fused_star_agg(fact, import_mode="unknown")

    def test_old_library_can_fall_back_and_gpu_errors_propagate(self):
        fact, owners = immutable_inputs()
        lib = self.context.lib

        class LibraryWithoutBorrow:
            def __getattr__(self, name):
                if name.startswith("ma_column_import_integer_nocopy"):
                    raise AttributeError(name)
                return getattr(lib, name)

        with patch.object(self.context, "lib", LibraryWithoutBorrow()):
            with self.assertRaises(NativeError) as unsupported:
                self.prepared.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owners)
            self.assertEqual(unsupported.exception.status, _ffi.ENOTSUP)
            copied, borrowed = import_totals()
            actual = self.prepared.fused_star_agg(fact, import_mode="auto", immutable_owner=owners)
            self.assertEqual(import_totals(), (copied + 2 * (96 * 8 + 12), borrowed))
            assert_frame_equal(actual, stock(fact, self.dim), check_exact=True)
        # An operational error must propagate even in auto mode. Releasing the
        # transient fact handles leaves the indexed dimension reusable.
        with patch.object(self.prepared, "_query", return_value=_ffi.EINVAL):
            with self.assertRaises(NativeError) as failure:
                self.prepared.fused_star_agg(fact, import_mode="auto", immutable_owner=owners)
            self.assertEqual(failure.exception.status, _ffi.EINVAL)
        self.assertEqual(self.borrowed_capacity(), 0)
        assert_frame_equal(self.prepared.fused_star_agg(fact, import_mode="zero_copy", immutable_owner=owners),
                           stock(fact, self.dim), check_exact=True)
