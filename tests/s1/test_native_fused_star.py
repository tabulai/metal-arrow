"""Failure atomicity and same-context retry for the GPU-only fused star workload."""
import ctypes as c
import os

import pyarrow as pa

from test_native_selection import EINVAL, ENOTSUP, EOOM
from test_native_table import NativeTableCase


class NativeFusedStarTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ptr = c.c_void_p
        cls.lib.ma_chunked_fused_star_i64.argtypes = [ptr] * 5 + [c.c_int64] + [c.POINTER(ptr)] * 4
        cls.lib.ma_chunked_fused_star_i64.restype = c.c_int
        cls.lib.ma_prepare_dimension_i64.argtypes = [ptr, ptr, ptr, c.POINTER(ptr)]
        cls.lib.ma_prepare_dimension_i64.restype = c.c_int
        cls.lib.ma_prepared_dimension_release.argtypes = [ptr]
        cls.lib.ma_prepared_dimension_release.restype = None
        cls.lib.ma_chunked_fused_star_prepared_i64.argtypes = [ptr] * 4 + [c.c_int64] + [c.POINTER(ptr)] * 4
        cls.lib.ma_chunked_fused_star_prepared_i64.restype = c.c_int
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

    def assert_rejected(self, status, inputs, threshold, *, prepared=False, context=None):
        outputs = [c.c_void_p(n) for n in (7, 8, 9, 10)]
        context = context or self.context
        call = self.lib.ma_chunked_fused_star_prepared_i64 if prepared else self.lib.ma_chunked_fused_star_i64
        before = self.memory(context)
        got = call(context, *inputs, threshold, *(c.byref(o) for o in outputs))
        message = self.diagnostic(context)
        self.assertEqual(got, status, message)
        self.assertEqual([o.value for o in outputs], [7, 8, 9, 10])
        after = self.memory(context)
        self.assertEqual((after.total, after.reserved, after.allocation_count),
                         (before.total, before.reserved, before.allocation_count))
        self.assertLessEqual(after.peak, after.limit)
        return message

    def test_duplicate_unreferenced_dimension_key_with_no_selected_facts(self):
        # Two null dimension keys are legal. The duplicated non-null key spans
        # chunks, and is never observed by either an empty or a filtered fact.
        for duplicate in (0, -(1 << 62)):
            dims = self.i64([[None, duplicate], [], [None, 1, duplicate]])
            regions = self.i64([[3, None, 5], [5, 6]])
            self.rejected(lambda out: self.lib.ma_prepare_dimension_i64(self.context, dims, regions, out),
                          ENOTSUP, reserves=True)
            for fact_rows in ([], [1]):
                with self.subTest(duplicate=duplicate, fact_rows=fact_rows):
                    facts = self.i64([fact_rows])
                    self.assert_rejected(ENOTSUP, [facts, facts, dims, regions], 1)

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

    def test_prepared_dimension_pins_right_columns_and_recovers_after_failed_queries(self):
        facts = self.i64([[None, 10, 90], [], [20, 90, 10]])
        amounts = self.i64([[20, None], [3, 6, 7, 8]])
        initial = self.memory()
        start = len(self.columns)
        dims = self.i64([[None], [], [10, 20]])
        regions = self.i64([[1, -(1 << 55)], [None]])
        dimension = c.c_void_p()
        self.ok(self.lib.ma_prepare_dimension_i64(self.context, dims, regions, c.byref(dimension)))
        try:
            # Drop the caller's original chunk collections and every input
            # column. Sparse probing and group-key export now depend on the handle.
            self.drop_collection(regions)
            self.drop_collection(dims)
            for column in self.columns[start:]:
                self.drop_column(column)
            inputs = [facts, amounts, dimension]
            ready = self.memory()
            other = self.new_context()
            self.assertEqual(self.assert_rejected(EINVAL, inputs, 0, prepared=True, context=other),
                             "prepared dimension belongs to another context")

            blocker = c.c_void_p()
            page = os.sysconf("SC_PAGE_SIZE")
            self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - page - 64, c.byref(blocker)))
            try:
                self.assert_rejected(EOOM, inputs, 0, prepared=True)
            finally:
                self.lib.ma_buffer_release(blocker)

            for threshold, expected in (
                (5, [[None, -(1 << 55)], [3, 1], [3, 1], [33, 8]]),
                (7, [[None, -(1 << 55)], [1, 1], [1, 1], [20, 8]]),
                (20, [[], [], [], []]),
            ):
                outputs = [c.c_void_p() for _ in range(4)]
                self.ok(self.lib.ma_chunked_fused_star_prepared_i64(
                    self.context, *inputs, threshold, *(c.byref(o) for o in outputs)))
                self.columns.extend(o.value for o in outputs)
                for out, values in zip(outputs, expected, strict=True):
                    self.assertEqual(self.export_array(out.value)[0].to_pylist(), values)
                    self.drop_column(out.value)
                self.assertEqual(self.memory().total, ready.total)
        finally:
            self.lib.ma_prepared_dimension_release(dimension)
        after = self.memory()
        self.assertEqual((after.total, after.allocation_count), (initial.total, initial.allocation_count))

    def test_preparation_budget_failure_leaves_no_index_and_allows_retry(self):
        keys = self.i64([list(range(4096))])
        initial = self.memory()
        blocker = c.c_void_p()
        page = os.sysconf("SC_PAGE_SIZE")
        self.ok(self.lib.ma_buffer_zeros(self.context, initial.limit - initial.total - page - 64, c.byref(blocker)))
        try:
            self.rejected(lambda out: self.lib.ma_prepare_dimension_i64(self.context, keys, keys, out),
                          EOOM, reserves=True)
        finally:
            self.lib.ma_buffer_release(blocker)
        dimension = c.c_void_p()
        self.ok(self.lib.ma_prepare_dimension_i64(self.context, keys, keys, c.byref(dimension)))
        self.lib.ma_prepared_dimension_release(dimension)
        self.assertEqual(self.memory().total, initial.total)
