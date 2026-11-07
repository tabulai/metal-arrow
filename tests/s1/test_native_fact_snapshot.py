"""C data ownership and failure atomicity for the bulk Int64 fact snapshot."""
from contextlib import contextmanager
import ctypes as c
import os
import random

import pyarrow as pa

from test_native_arrow import ArrowArray, ArrowSchema, NativeArrowCase, release
from test_native_selection import EINVAL, ENOTSUP, EOOM


@contextmanager
def exported_chunks(chunks, kind=pa.int64()):
    schema = ArrowSchema()
    arrays = (ArrowArray * len(chunks))()
    try:
        pa.field("fact", kind)._export_to_c(c.addressof(schema))
        for value, descriptor in zip(chunks, arrays, strict=True):
            value._export_to_c(c.addressof(descriptor))
        yield schema, arrays
    finally:
        for descriptor in arrays:
            release(descriptor)
        release(schema)


class NativeFactSnapshotTests(NativeArrowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.snapshot = cls.lib.ma_chunked_snapshot_i64_for_gpu
        cls.snapshot.argtypes = [c.c_void_p, c.POINTER(ArrowSchema), c.POINTER(ArrowArray), c.c_int64,
                                 c.POINTER(c.c_void_p), c.POINTER(c.c_uint64)]
        cls.snapshot.restype = c.c_int

    def rejected_snapshot(self, schema, arrays, status, context=None):
        context = context or self.context
        output, copied = c.c_void_p(7), c.c_uint64(17)
        before = self.memory(context)
        actual = self.snapshot(context, c.byref(schema), arrays, len(arrays), c.byref(output), c.byref(copied))
        self.assertEqual(actual, status, self.diagnostic(context))
        self.assertEqual((output.value, copied.value), (7, 17))
        after = self.memory(context)
        self.assertEqual((before.owned, before.reserved, before.borrowed),
                         (after.owned, after.reserved, after.borrowed))
        self.assertTrue(schema.release)
        self.assertTrue(all(a.release for a in arrays))

    def test_malformed_late_chunk_does_not_publish_or_consume(self):
        if self.storage_kind != 2:
            self.skipTest("Metal validation path")
        source = pa.array([2, None, 4], type=pa.int64())
        with exported_chunks([source, source]) as (schema, arrays):
            arrays[1].null_count = 0
            self.rejected_snapshot(schema, arrays, EINVAL)
            arrays[1].null_count = -1
            output, copied = c.c_void_p(), c.c_uint64()
            self.ok(self.snapshot(self.context, c.byref(schema), arrays, 2, c.byref(output), c.byref(copied)))
            self.collections.append(output.value)
            self.assertTrue(all(a.release for a in arrays))
        # The native snapshot survives destruction of the original exports.
        stream = self.export_stream(output.value)
        try:
            array = self.next_array(stream)
            actual = pa.Array._import_from_c(c.addressof(array), pa.int64())
            self.assertEqual(actual.to_pylist(), [2, None, 4] * 2)
        finally:
            release(stream)

    def test_rejected_alias_and_all_null_chunk_without_values(self):
        if self.storage_kind != 2:
            self.skipTest("Metal snapshot path")
        chunks = [pa.nulls(3, type=pa.int64()), pa.array([9, None], type=pa.int64())]
        with exported_chunks(chunks) as (schema, arrays):
            value = c.c_uint64(23)
            output_alias = c.cast(c.byref(value), c.POINTER(c.c_void_p))
            rc = self.snapshot(self.context, c.byref(schema), arrays, 2, output_alias, c.byref(value))
            self.assertEqual(rc, EINVAL)
            self.assertEqual(value.value, 23)
            # The Arrow C Data Interface permits omitting values on an all-null chunk.
            no_values = (c.c_void_p * 2)(arrays[0].buffers[0], None)
            descriptors = (ArrowArray * 2)(*arrays)
            descriptors[0].buffers = no_values
            output, copied = c.c_void_p(), c.c_uint64()
            self.ok(self.snapshot(self.context, c.byref(schema), descriptors, 2, c.byref(output), c.byref(copied)))
            self.collections.append(output.value)
            self.assertEqual(copied.value, 5 * 8 + 1)
        handle = self.get_chunk(output.value, 0)
        actual, _ = self.export_array(handle)
        self.assertEqual(actual.to_pylist(), [None, None, None, 9, None])
        self.assertEqual(actual.buffers()[0].to_pybytes(), b"\x08")
        self.assertEqual(actual.buffers()[1].slice(0, 24).to_pybytes(), bytes(24))

    def test_concatenates_sliced_bitmaps_with_all_valid_and_empty_chunks(self):
        if self.storage_kind != 2:
            self.skipTest("Metal snapshot path")
        rng = random.Random(1324)
        for lengths in ([1, 2, 2, 1, 1, 1, 0, 4000], [rng.randrange(0, 2000) for _ in range(64)]):
            chunks = []
            for i, length in enumerate(lengths):
                offset = rng.randrange(8)
                values = [n if i % 7 == 0 or rng.randrange(4) else None for n in range(length + offset + 7)]
                chunks.append(pa.array(values, type=pa.int64()).slice(offset, length))
            with exported_chunks(chunks) as (schema, arrays):
                output, copied = c.c_void_p(), c.c_uint64()
                self.ok(self.snapshot(self.context, c.byref(schema), arrays, len(arrays),
                                      c.byref(output), c.byref(copied)))
                self.collections.append(output.value)
            expected = pa.concat_arrays(chunks)
            actual, _ = self.export_array(self.get_chunk(output.value, 0))
            self.assertTrue(actual.equals(expected))
            self.assertEqual(copied.value, len(expected) * 8 + (len(expected) + 7) // 8)
            if len(expected) % 8:
                bitmap = actual.buffers()[0].to_pybytes()
                self.assertEqual(bitmap[-1] >> (len(expected) % 8), 0)

    def test_empty_snapshot_needs_no_buffer_capacity(self):
        if self.storage_kind != 2:
            self.skipTest("Metal allocation path")
        tight = self.new_context(1)
        for chunks in ([], [pa.array([], type=pa.int64())]):
            with exported_chunks(chunks) as (schema, arrays):
                out, copied = c.c_void_p(), c.c_uint64(7)
                self.ok(self.snapshot(tight, c.byref(schema), arrays, len(arrays), c.byref(out), c.byref(copied)))
                self.collections.append(out.value)
                info = self.chunk_info(out.value)
                self.assertEqual((info.length, info.num_chunks, copied.value), (0, len(chunks), 0))

    def test_rejects_unsupported_type_and_cpu_context(self):
        kind = pa.float64() if self.storage_kind == 2 else pa.int64()
        with exported_chunks([pa.array([3], type=kind)], kind) as (schema, arrays):
            self.rejected_snapshot(schema, arrays, ENOTSUP)

    def test_budget_failure_preserves_exports_and_allows_retry(self):
        if self.storage_kind != 2:
            self.skipTest("Metal allocation path")
        page = os.sysconf("SC_PAGE_SIZE")
        tight = self.new_context(page)
        source = pa.array(list(range(page // 8 + 1)), type=pa.int64())
        with exported_chunks([source]) as (schema, arrays):
            self.rejected_snapshot(schema, arrays, EOOM, tight)
            output, copied = c.c_void_p(), c.c_uint64()
            self.ok(self.snapshot(self.context, c.byref(schema), arrays, 1, c.byref(output), c.byref(copied)))
            self.collections.append(output.value)
            self.assertEqual(copied.value, len(source) * 8)
            self.assertTrue(arrays[0].release)
            self.assertTrue(schema.release)
