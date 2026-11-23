"""Failure atomicity and same-context retry for the GPU-only fused star workload."""
import ctypes as c
import os

import pyarrow as pa

from test_native_selection import ENOTSUP, EOOM
from test_native_table import NativeTableCase


class NativeFusedStarTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ptr = c.c_void_p
        cls.lib.ma_chunked_fused_star_i64.argtypes = [ptr] * 5 + [c.c_int64] + [c.POINTER(ptr)] * 4
        cls.lib.ma_chunked_fused_star_i64.restype = c.c_int
        cls.lib.ma_buffer_zeros.argtypes = [ptr, c.c_uint64, c.POINTER(ptr)]
        cls.lib.ma_buffer_zeros.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [ptr]
        cls.lib.ma_buffer_release.restype = None
        cls.lib.ma_context_set_cache_limit.argtypes = [ptr, c.c_uint64]
        cls.lib.ma_context_set_cache_limit.restype = c.c_int

    def setUp(self):
        super().setUp()
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        self.context = self.new_context(8 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))

    def i64(self, chunks):
        return self.native_chunks(pa.chunked_array(chunks, type=pa.int64()))

    def assert_rejected(self, status, inputs, threshold):
        outputs = [c.c_void_p(n) for n in (7, 8, 9, 10)]
        before = self.memory()
        got = self.lib.ma_chunked_fused_star_i64(self.context, *inputs, threshold, *(c.byref(o) for o in outputs))
        self.assertEqual(got, status, self.diagnostic())
        self.assertEqual([o.value for o in outputs], [7, 8, 9, 10])
        after = self.memory()
        self.assertEqual((after.total, after.reserved, after.allocation_count),
                         (before.total, before.reserved, before.allocation_count))
        self.assertLessEqual(after.peak, after.limit)

    def test_duplicate_unreferenced_dimension_key_with_no_selected_facts(self):
        # Two null dimension keys are legal. The duplicated non-null key spans
        # chunks, and is never observed by either an empty or a filtered fact.
        for duplicate in (0, -(1 << 62)):
            dims = self.i64([[None, duplicate], [], [None, 1, duplicate]])
            regions = self.i64([[3, None, 5], [5, 6]])
            for fact_rows in ([], [1]):
                with self.subTest(duplicate=duplicate, fact_rows=fact_rows):
                    facts = self.i64([fact_rows])
                    self.assert_rejected(ENOTSUP, [facts, facts, dims, regions], 1)

    def test_unmatched_fact_preserves_region_metadata_when_making_key_nullable(self):
        field = pa.field("region", pa.int64(), nullable=False, metadata={b"units": b"region code"})
        region = self.import_value(pa.array([12], type=pa.int64()), field)
        regions = self.create_chunks([region], field)
        facts, amounts, dims = self.i64([[1, 2]]), self.i64([[3, 5]]), self.i64([[1]])
        outputs = [c.c_void_p() for _ in range(4)]
        self.ok(self.lib.ma_chunked_fused_star_i64(
            self.context, facts, amounts, dims, regions, 0, *(c.byref(out) for out in outputs)))
        self.columns.extend(out.value for out in outputs)
        keys, key_field = self.export_array(outputs[0].value)
        self.assertEqual(keys.to_pylist(), [12, None])
        self.assertTrue(key_field.equals(field.with_nullable(True), check_metadata=True))

    def test_budget_failure_releases_scratch_and_allows_retry_with_same_inputs(self):
        keys = list(range(1024))
        facts = self.i64([keys[:355], keys[355:]])
        # Amounts equal keys. One rejected row, and one surviving null region.
        regions = self.i64([[None if k == 1 else k % 7 for k in keys]])
        inputs = [facts, facts, facts, regions]
        ready = self.memory()
        blocker = c.c_void_p()
        page = os.sysconf("SC_PAGE_SIZE")
        # Leave the backend one page of scratch. Owned buffers have 64 tail bytes.
        self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - page - 64, c.byref(blocker)))
        try:
            self.assert_rejected(EOOM, inputs, 0)
        finally:
            self.lib.ma_buffer_release(blocker)

        outputs = [c.c_void_p() for _ in range(4)]
        self.ok(self.lib.ma_chunked_fused_star_i64(self.context, *inputs, 0, *(c.byref(o) for o in outputs)))
        self.columns.extend(o.value for o in outputs)
        groups = {}
        for k in keys[1:]:
            groups.setdefault(None if k == 1 else k % 7, []).append(k)
        counts = [len(vals) for vals in groups.values()]
        expected = [list(groups), counts, counts, [sum(vals) for vals in groups.values()]]
        for out, values in zip(outputs, expected, strict=True):
            self.assertEqual(self.export_array(out.value)[0].to_pylist(), values)
            self.drop_column(out.value)
        self.assertEqual(self.memory().total, ready.total)
