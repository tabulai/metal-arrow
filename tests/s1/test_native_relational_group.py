"""Exact grouped sums with independently sliced inputs, extreme values and stable first group order."""
import ctypes as c
import random

import pyarrow as pa

from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, EOVERFLOW, GPU
from test_native_table import NativeTableCase


class GroupSumOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("overflow_mode", c.c_uint32), ("flags", c.c_uint32), ("reserved", c.c_uint64 * 2)]


def split_slices(values, cut):
    # Each imported slice has a nonzero input offset. An empty interior chunk
    # also tests equal offsets while keys and values progress independently.
    pieces = (values[:cut], [], values[cut:])
    return pa.chunked_array([pa.array([None, *part], type=pa.int64()).slice(1) for part in pieces])


class GroupSumTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ptr = c.c_void_p
        cls.lib.ma_chunked_group_sum_i64.argtypes = [
            ptr, ptr, ptr, c.POINTER(GroupSumOptions), c.c_int, c.POINTER(ptr), c.POINTER(ptr)]
        cls.lib.ma_chunked_group_sum_i64.restype = c.c_int
        cls.lib.ma_chunked_group_stats_i64.argtypes = [
            ptr, ptr, ptr, c.POINTER(GroupSumOptions), c.c_int, *([c.POINTER(ptr)] * 4)]
        cls.lib.ma_chunked_group_stats_i64.restype = c.c_int
        cls.lib.ma_context_execution_info.argtypes = [ptr, c.POINTER(ExecutionInfo)]
        cls.lib.ma_context_execution_info.restype = c.c_int
        cls.lib.ma_context_set_cache_limit.argtypes = [ptr, c.c_uint64]
        cls.lib.ma_context_set_cache_limit.restype = c.c_int
        cls.lib.ma_buffer_zeros.argtypes = [ptr, c.c_uint64, c.POINTER(ptr)]
        cls.lib.ma_buffer_zeros.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [ptr]
        cls.lib.ma_buffer_release.restype = None

    def dispatches(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        return info.gpu_dispatches

    def compare(self, keys, values):
        key_handle = self.native_chunks(split_slices(keys, len(keys) // 3), "key")
        value_handle = self.native_chunks(split_slices(values, len(values) // 2), "amount")
        expected = {}
        for key, value in zip(keys, values, strict=True):
            if key is not None:
                expected[key] = expected.get(key, 0) + (0 if value is None else value)
        for mode in (0, 1):
            wrapped = [((v + (1 << 63)) % (1 << 64)) - (1 << 63) for v in expected.values()]
            overflow = mode == 0 and wrapped != list(expected.values())
            for execution in ([CPU, AUTO, GPU] if self.storage_kind == 2 else [CPU, AUTO]):
                with self.subTest(mode=mode, execution=execution, n=len(keys)):
                    opts = GroupSumOptions(c.sizeof(GroupSumOptions), 1, mode, 0)
                    k, v = c.c_void_p(7), c.c_void_p(9)
                    before = self.dispatches()
                    status = self.lib.ma_chunked_group_sum_i64(self.context, key_handle, value_handle,
                                                              c.byref(opts), execution, c.byref(k), c.byref(v))
                    self.assertEqual(self.dispatches() > before, execution == GPU and bool(keys))
                    if overflow:
                        self.assertEqual(status, EOVERFLOW, self.diagnostic())
                        self.assertEqual((k.value, v.value), (7, 9))
                        continue
                    self.ok(status)
                    self.columns.extend((k.value, v.value))
                    actual_keys = self.export_array(k.value)[0]
                    actual_sums = self.export_array(v.value)[0]
                    self.assertEqual(actual_keys.to_pylist(), list(expected))
                    self.assertEqual(actual_sums.to_pylist(), wrapped)
                    self.assertIsNone(actual_keys.buffers()[0])
                    self.assertIsNone(actual_sums.buffers()[0])

    def test_empty_all_null_and_observed_group_without_values(self):
        self.compare([], [])
        self.compare([None, None, None], [1, 2, 3])
        self.compare([9, 1, None, 3, 9, 1, 3], [None, None, 8, -1, None, 2, None])

    def test_extremes_cancellation_checked_and_wrapping_in_both_key_strategies(self):
        low, high = -(1 << 63), (1 << 63) - 1
        for a, b in [(17, 9), (high, low)]:
            keys = [a, b, a, b, a, b]
            self.compare(keys, [high, low, 1, -1, -1, 1])
            self.compare(keys, [high, low, 1, -1, 1, -1])
            # All the incoming low words fit, while the exact total has overflowed twice.
            self.compare([a] * 32 + [b] * 32, [high] * 32 + [low] * 32)

    def test_many_threadgroups_contend_on_skewed_keys_with_signed_carries(self):
        rng = random.Random(916)
        keys = [None if i % 41 == 0 else (17 if i % 13 else rng.randrange(256)) for i in range(48_000)]
        values = [rng.choice([None, (1 << 62) + 7, -(1 << 62), (1 << 32) - 1, -1, 29]) for _ in keys]
        self.compare(keys, values)
        self.compare([None if k is None else -(k + 2) for k in keys], values)

    def test_sparse_high_cardinality_resizes_preserve_nonadjacent_firsts(self):
        rng = random.Random(74)
        base = [i * (1 << 39) - (1 << 60) for i in range(8191)]
        rng.shuffle(base)
        keys = base + list(reversed(base)) + base[13::19]
        values = [None if i % 7 == 0 else i % 103 - 51 for i in range(len(keys))]
        self.compare(keys, values)

    def test_null_group_checked_overflow_and_wrap_publish_all_four_outputs_together(self):
        keys = self.native_chunks(split_slices([None, 0, None, -1, 0], 1))
        high = (1 << 63) - 1
        values = self.native_chunks(split_slices([high, None, 1, -3, None], 3))
        call = self.lib.ma_chunked_group_stats_i64
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            with self.subTest(route=route):
                outputs = [c.c_void_p(n) for n in (7, 8, 9, 10)]
                pointers = [c.byref(out) for out in outputs]
                options = GroupSumOptions(c.sizeof(GroupSumOptions), 1, 0, 0)
                status = call(self.context, keys, values, c.byref(options), route, *pointers)
                self.assertEqual(status, EOVERFLOW, self.diagnostic())
                self.assertEqual([out.value for out in outputs], [7, 8, 9, 10])
                options.overflow_mode = 1
                self.ok(call(self.context, keys, values, c.byref(options), route, *pointers))
                self.columns.extend(out.value for out in outputs)
                arrays = [self.export_array(out.value)[0] for out in outputs]
                self.assertEqual([a.type for a in arrays], [pa.int64(), pa.uint32(), pa.uint32(), pa.int64()])
                self.assertEqual([a.to_pylist() for a in arrays],
                                 [[None, 0, -1], [2, 2, 1], [2, 0, 1], [-(1 << 63), 0, -3]])

    def test_argument_errors_leave_both_outputs_untouched(self):
        one = self.native_chunks(pa.chunked_array([[4]], type=pa.int64()))
        two = self.native_chunks(pa.chunked_array([[7, 2]], type=pa.int64()))
        narrow = self.native_chunks(pa.chunked_array([[4]], type=pa.int32()))
        other = self.new_context()
        field = pa.field("i", pa.int64())
        other_column = self.import_value(pa.array([4], type=pa.int64()), field, context=other)
        foreign = self.create_chunks([other_column], field, context=other)
        opts = GroupSumOptions(c.sizeof(GroupSumOptions), 1, 0, 0)
        for execution in (CPU, GPU):
            cases = [(one, two, execution, EINVAL), (foreign, one, execution, EINVAL),
                     (one, foreign, execution, EINVAL), (narrow, one, execution, ENOTSUP),
                     (one, narrow, execution, ENOTSUP), (one, one, 37, EINVAL)]
            for keys, values, route, expected in cases:
                with self.subTest(execution=route, status=expected):
                    k, v = c.c_void_p(7), c.c_void_p(9)
                    before = self.dispatches()
                    status = self.lib.ma_chunked_group_sum_i64(self.context, keys, values, c.byref(opts),
                                                              route, c.byref(k), c.byref(v))
                    self.assertEqual(status, expected, self.diagnostic())
                    self.assertEqual((k.value, v.value), (7, 9))
                    self.assertEqual(self.dispatches(), before)

    def test_mixed_defects_obey_abi_validation_order(self):
        keys = self.native_chunks(pa.chunked_array([[4]], type=pa.int32()))
        opts = GroupSumOptions(c.sizeof(GroupSumOptions), 1, 77, 0)
        k, v = c.c_void_p(7), c.c_void_p(9)
        call = self.lib.ma_chunked_group_sum_i64
        cases = (
            (None, 99, None, EINVAL, "group sum requires two distinct output locations"),
            (None, 99, c.byref(k), EINVAL, "invalid execution mode"),
            (None, CPU, c.byref(k), EINVAL, "null chunked column"),
            (keys, CPU, c.byref(k), ENOTSUP, "unsupported group sum overflow mode"),
        )
        for handle, route, out, status, message in cases:
            with self.subTest(message=message):
                self.assertEqual(call(self.context, handle, keys, c.byref(opts), route, out, c.byref(v)), status)
                self.assertEqual(self.diagnostic(), message)
                self.assertEqual((k.value, v.value), (7, 9))

    def test_budget_rollback_after_scratch_growth_and_same_context_retry(self):
        # Hold most of an 8 MiB budget while increasing sparse cardinality.
        # The initial table fits, but a later growth cannot be admitted.
        self.context = self.new_context(8 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        source = [i * 4099 - 2000 for i in range(5000)]
        column = self.native_chunks(split_slices(source, 47), "key")
        opts = GroupSumOptions(c.sizeof(GroupSumOptions), 1, 0, 0)
        ready = self.memory()
        calls = [(self.lib.ma_chunked_group_sum_i64, [source, source]),
                 (self.lib.ma_chunked_group_stats_i64, [source, [1] * len(source), [1] * len(source), source])]
        for call, expected in calls:
            for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                blocker = c.c_void_p()
                # Capacities include 64 tail bytes plus alignment to 64 bytes
                # (CPU) or the VM page (Metal). Leave exactly 64 KiB available.
                self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64,
                                                 c.byref(blocker)))
                try:
                    pinned = self.memory()
                    outputs = [c.c_void_p(i + 7) for i in range(len(expected))]
                    pointers = [c.byref(out) for out in outputs]
                    before = self.dispatches()
                    status = call(self.context, column, column, c.byref(opts), route, *pointers)
                    self.assertEqual(status, EOOM, self.diagnostic())
                    self.assertEqual([out.value for out in outputs], list(range(7, 7 + len(outputs))))
                    self.assertEqual(self.dispatches() > before, route == GPU)
                    after = self.memory()
                    self.assertEqual((after.owned, after.reserved, after.total, after.allocation_count),
                                     (pinned.owned, pinned.reserved, pinned.total, pinned.allocation_count))
                    self.assertLessEqual(after.peak, after.limit)
                finally:
                    self.lib.ma_buffer_release(blocker)
                self.ok(call(self.context, column, column, c.byref(opts), route, *pointers))
                self.columns.extend(out.value for out in outputs)
                for out, elements in zip(outputs, expected, strict=True):
                    self.assertEqual(self.export_array(out.value)[0].to_pylist(), elements)
                    self.drop_column(out.value)
                self.assertEqual(self.memory().total, ready.total)
