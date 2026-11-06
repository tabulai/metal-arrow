"""Native grouped reductions over independently chunked columns."""
import ctypes as c
import math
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
        cls.lib.ma_chunked_group_sum_codes2_i32.argtypes = [
            ptr, ptr, ptr, ptr, c.c_uint32, c.c_uint32, c.c_int, c.POINTER(ptr), c.POINTER(ptr), c.POINTER(ptr)]
        cls.lib.ma_chunked_group_sum_codes2_i32.restype = c.c_int
        cls.lib.ma_chunked_group_sum_codes_i32.argtypes = [
            ptr, ptr, ptr, c.c_uint32, c.c_int, c.POINTER(ptr), c.POINTER(ptr)]
        cls.lib.ma_chunked_group_sum_codes_i32.restype = c.c_int
        cls.lib.ma_chunked_group_top2_positions_f64.argtypes = [ptr, ptr, ptr, c.c_uint32, c.c_int, c.POINTER(ptr)]
        cls.lib.ma_chunked_group_top2_positions_f64.restype = c.c_int
        cls.lib.ma_chunked_group_max_minus_min_i32.argtypes = [
            ptr, ptr, ptr, ptr, c.c_uint32, c.c_int, c.POINTER(ptr), c.POINTER(ptr)]
        cls.lib.ma_chunked_group_max_minus_min_i32.restype = c.c_int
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

    def group_input(self, data, dtype, cut=None):
        if cut is None:
            arrays = [pa.array(data, type=dtype)]
        else:
            arrays = [pa.array([0, *piece], type=dtype).slice(1) for piece in (data[:cut], [], data[cut:])]
        return self.native_chunks(pa.chunked_array(arrays))

    def test_single_code_tiles_signed_carries_first_seen_and_nulls(self):
        # Cross both a 4096-row tile boundary and an incomplete final tile.
        # The repeated positive/negative groups require multiple limb carries.
        n = 12197
        for dtype, last in [(pa.int8(), 119), (pa.int16(), 255), (pa.int32(), 255)]:
            for fragmented in (False, True):
                keys = ([last, 0, 3, 1] * (n // 4 + 1))[:n]
                values = [2**31-1 if k in (last, 1) else -2**31 for k in keys]
                if fragmented:
                    keys[::9] = [None] * len(keys[::9])
                    values = [None if k == 1 or i % 7 == 0 else v for i, (k, v) in enumerate(zip(keys, values))]
                expected = {}
                for k, v in zip(keys, values):
                    if k is not None:
                        expected[k] = expected.get(k, 0) + (v or 0)
                key = self.group_input(keys, dtype, 137 if fragmented else None)
                val = self.group_input(values, pa.int32(), 4095 if fragmented else None)
                for mode in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                    out, sums = c.c_void_p(), c.c_void_p()
                    before = self.dispatches()
                    self.ok(self.lib.ma_chunked_group_sum_codes_i32(
                        self.context, key, val, last+1, mode, c.byref(out), c.byref(sums)))
                    self.columns.extend([out.value, sums.value])
                    self.assertEqual(self.dispatches() - before, int(mode == GPU))
                    a, b = self.export_array(out.value)[0], self.export_array(sums.value)[0]
                    self.assertEqual((a.type, b.type), (dtype, pa.int64()))
                    self.assertEqual(list(zip(a.to_pylist(), b.to_pylist())), list(expected.items()))

    def test_single_code_rejections_publish_neither_result(self):
        for mode in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            for raw, values, cardinality, status in [
                    ([-1, 0], [5, 8], 256, EINVAL), ([0, 255], [3, None], 255, EINVAL),
                    ([0], [8, 3], 1, EINVAL), ([1], [7], 0, ENOTSUP), ([1], [7], 257, ENOTSUP)]:
                key = self.group_input(raw, pa.int16())
                val = self.group_input(values, pa.int32())
                out, sums = c.c_void_p(7), c.c_void_p(11)
                self.assertEqual(self.lib.ma_chunked_group_sum_codes_i32(
                    self.context, key, val, cardinality, mode, c.byref(out), c.byref(sums)), status)
                self.assertEqual((out.value, sums.value), (7, 11))
            self.assertEqual(self.lib.ma_chunked_group_sum_codes_i32(
                self.context, key, val, 2, mode, c.byref(out), c.byref(out)), EINVAL)
            self.assertEqual(out.value, 7)

    def compare_range(self, keys, a, b, cardinality, fragmented=False):
        groups = {}
        for key, x, y in zip(keys, a, b, strict=True):
            if key is not None:
                maxima, minima = groups.setdefault(key, ([], []))
                if x is not None:
                    maxima.append(x)
                if y is not None:
                    minima.append(y)
        codes = sorted(groups)
        expected = [max(xs) - min(ys) if xs and ys else None for xs, ys in (groups[k] for k in codes)]
        inputs = [self.group_input(data, pa.int32(), len(keys) // divisor if fragmented else None)
                  for data, divisor in ((keys, 7), (a, 3), (b, 2))]
        for route in ([CPU, AUTO, GPU] if self.storage_kind == 2 else [CPU, AUTO]):
            with self.subTest(route=route, rows=len(keys), fragmented=fragmented):
                k, v = c.c_void_p(7), c.c_void_p(11)
                before = self.dispatches()
                self.ok(self.lib.ma_chunked_group_max_minus_min_i32(
                    self.context, *inputs, cardinality, route, c.byref(k), c.byref(v)))
                self.columns.extend((k.value, v.value))
                self.assertEqual(self.dispatches() > before, route == GPU and bool(keys))
                out_keys, key_field = self.export_array(k.value)
                diffs, diff_field = self.export_array(v.value)
                self.assertEqual((out_keys.type, diffs.type), (pa.int32(), pa.int64()))
                self.assertFalse(key_field.nullable)
                self.assertTrue(diff_field.nullable)
                self.assertIsNone(out_keys.buffers()[0])
                self.assertEqual(out_keys.to_pylist(), codes)
                self.assertEqual(diffs.to_pylist(), expected)
                bitmap, payload = diffs.buffers()
                if None in expected:
                    bits = bytearray((len(expected) + 7) // 8)
                    raw = payload.to_pybytes()
                    for i, value in enumerate(expected):
                        if value is None:
                            self.assertEqual(raw[i * 8:(i + 1) * 8], bytes(8))
                        else:
                            bits[i // 8] |= 1 << (i % 8)
                    self.assertEqual(bitmap.to_pybytes(), bytes(bits))
                else:
                    self.assertIsNone(bitmap)

    def test_range_exact_differences_and_independent_nulls(self):
        low, high = -(1 << 31), (1 << 31) - 1
        self.compare_range([3, 3, 1, 2, 0, 4, 1, None, 5, 5],
                           [low, None, high, None, 4, None, None, high, -1, None],
                           [None, high, None, None, None, 9, low, low, None, 8], 9, fragmented=True)
        self.compare_range([], [], [], 1)
        self.compare_range([None, None], [high, None], [None, low], 4)
        self.compare_range([(1 << 20) - 1, 0], [high, low], [low, high], 1 << 20)

    def test_range_hot_codes_and_mixed_bitmap_across_tiles(self):
        rng = random.Random(793)
        n, cardinality = 8189, 519
        keys = [i % cardinality if i < cardinality or i % 5 else 3 for i in range(n)]
        a = [rng.randrange(-(1 << 31), 1 << 31) for _ in keys]
        b = [rng.randrange(-(1 << 31), 1 << 31) for _ in keys]
        self.compare_range(keys, a, b, cardinality)
        # Compact a nonuniform validity bitmap over present keys. Keep some groups
        # with only one populated side, some with neither, and leave holes in the domain.
        self.compare_range([None if k % 5 == 0 else k for k in keys],
                           [None if k % 7 < 2 else x for k, x in zip(keys, a)],
                           [None if k % 3 == 0 else x for k, x in zip(keys, b)], cardinality, fragmented=True)

    def test_range_rejections_leave_outputs_untouched(self):
        valid = self.group_input([0, 1], pa.int32())
        missing = self.group_input([None, None], pa.int32())
        wide = self.group_input([0, 1], pa.int64())
        short = self.group_input([0], pa.int32())
        bad = [self.group_input([0, k], pa.int32()) for k in (-1, 2)]
        call = self.lib.ma_chunked_group_max_minus_min_i32
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            keys, diffs = c.c_void_p(7), c.c_void_p(11)
            outputs = c.byref(keys), c.byref(diffs)
            cases = [
                (bad[0], missing, missing, 2, EINVAL), (bad[1], missing, missing, 2, EINVAL),
                (wide, valid, valid, 2, ENOTSUP), (valid, wide, valid, 2, ENOTSUP),
                (valid, valid, wide, 2, ENOTSUP), (valid, short, valid, 2, EINVAL),
                (valid, valid, short, 2, EINVAL), (valid, valid, valid, 0, ENOTSUP),
                (valid, valid, valid, (1 << 20) + 1, ENOTSUP), (valid, None, valid, 2, EINVAL),
                (bad[1], valid, valid, 2, EINVAL),
            ]
            for k, a, b, domain, status in cases:
                self.assertEqual(call(self.context, k, a, b, domain, execution, *outputs), status, self.diagnostic())
                self.assertEqual((keys.value, diffs.value), (7, 11))
            for out in ((None, outputs[1]), (outputs[0], None), (outputs[0], outputs[0])):
                self.assertEqual(call(self.context, valid, valid, valid, 2, execution, *out), EINVAL)
                self.assertEqual((keys.value, diffs.value), (7, 11))

    def test_range_budget_rollback_and_retry(self):
        self.context = self.new_context(16 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        source = self.group_input([2, 0, 2], pa.int32())
        other = self.group_input([None, None, -3], pa.int32())
        ready = self.memory()
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            keys, diffs = c.c_void_p(7), c.c_void_p(11)
            args = (self.context, source, source, other, 65536, route, c.byref(keys), c.byref(diffs))
            blocker = c.c_void_p()
            self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64, c.byref(blocker)))
            try:
                pinned = self.memory()
                self.assertEqual(self.lib.ma_chunked_group_max_minus_min_i32(*args), EOOM, self.diagnostic())
                self.assertEqual((keys.value, diffs.value), (7, 11))
                self.assertEqual(self.memory().total, pinned.total)
            finally:
                self.lib.ma_buffer_release(blocker)
            self.ok(self.lib.ma_chunked_group_max_minus_min_i32(*args))
            self.columns.extend((keys.value, diffs.value))
            for handle, expected in ((keys, [0, 2]), (diffs, [None, 5])):
                self.assertEqual(self.export_array(handle.value)[0].to_pylist(), expected)
                self.drop_column(handle.value)
            self.assertEqual(self.memory().total, ready.total)

    def compare_top2(self, keys, values, cardinality, fragmented=False):
        eligible = {}
        for i, (key, value) in enumerate(zip(keys, values, strict=True)):
            if key is not None and value is not None and not math.isnan(value):
                eligible.setdefault(key, []).append(i)
        # Python's sort is stable. Preserve input order for equal values.
        expected = [i for key in sorted(eligible)
                    for i in sorted(eligible[key], key=values.__getitem__, reverse=True)[:2]]

        k = self.group_input(keys, pa.int32(), len(keys) // 3 if fragmented else None)
        v = self.group_input(values, pa.float64(), len(values) // 2 if fragmented else None)
        for execution in ([CPU, AUTO, GPU] if self.storage_kind == 2 else [CPU, AUTO]):
            with self.subTest(n=len(keys), fragmented=fragmented, execution=execution):
                positions = c.c_void_p(7)
                before = self.dispatches()
                self.ok(self.lib.ma_chunked_group_top2_positions_f64(
                    self.context, k, v, cardinality, execution, c.byref(positions)))
                self.columns.append(positions.value)
                self.assertEqual(self.dispatches() > before, execution == GPU and bool(keys))
                result = self.export_array(positions.value)[0]
                self.assertEqual(result.type, pa.uint64())
                self.assertIsNone(result.buffers()[0])
                self.assertEqual(result.to_pylist(), expected)

    def test_top2_duplicates_special_values_and_independent_slices(self):
        # Include an all-missing group, a singleton, signed-zero ties and
        # adjacent binary64 values which round to the same float32 value.
        tiny = math.nextafter(0.0, 1.0)
        keys = [3, 1, 3, 1, 0, 0, 0, None, 2, 2, 2, 4, 0, 3, 3, 5, 6, 6, 6, 7, 7, 7]
        values = [1.0, None, math.nextafter(1.0, 2.0), math.nan, -0.0, +0.0, -0.0, math.inf,
                  -math.inf, -3.0, -math.inf, 0.0, -2.0, math.inf, math.inf, -math.nan,
                  -tiny, 0.0, tiny, -1.0, math.nextafter(-1.0, 0.0), math.nextafter(-1.0, -2.0)]
        self.compare_top2(keys, values, 11, fragmented=True)
        self.compare_top2([], [], 1)
        self.compare_top2([None, 0, 1], [math.inf, math.nan, None], 2)

    def test_top2_contended_ties_and_distinct_float64_low_words(self):
        rng = random.Random(245)
        keys = [9 if i % 3 else rng.randrange(11) for i in range(8237)]
        # The maximum in each group recurs across threadgroups.
        values = [1.0 + rng.randrange(7) * math.ulp(1.0) for _ in keys]
        self.compare_top2(keys, values, 12)
        self.compare_top2(keys, values, 12, fragmented=True)
        # Exercise both stages of the GPU reduction: competing exponents
        # eliminate most rows, then low-word distinctions decide the winners.
        varied = [math.ldexp(v, rng.randrange(-1022, 1024)) * rng.choice((-1, 1)) for v in values]
        self.compare_top2(keys, varied, 12)

    def test_top2_maximum_domain_last_code(self):
        cardinality = 1 << 20
        self.compare_top2([cardinality - 1, 1, cardinality - 1], [-math.inf, 0.0, math.inf], cardinality)

    def test_top2_compacts_mixed_group_sizes_across_simd_and_tile_boundaries(self):
        # Two full 256-code tiles and a seven-code tail. Cycling 0, 1, 2
        # winners makes the offsets change across codes 31/32, 255/256 and 511/512.
        cardinality = 519
        keys = list(reversed(range(cardinality)))
        values = [None if code % 3 == 0 else -float(code) for code in keys]
        for code in range(2, cardinality, 3):
            keys.append(code)
            values.append(float(code))
        self.compare_top2(keys, values, cardinality, fragmented=True)

    def test_top2_rejections_leave_output_untouched(self):
        def column(data, dtype):
            return self.native_chunks(pa.chunked_array([data], type=dtype))

        k = column([0, 1], pa.int32())
        v = column([1.5, None], pa.float64())
        nan = column([1.5, math.nan], pa.float64())
        invalid = column([0, -1], pa.int32())
        outside = column([0, 2], pa.int32())
        short = column([0.0], pa.float64())
        call = self.lib.ma_chunked_group_top2_positions_f64
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            out = c.c_void_p(17)
            for kh, vh, cardinality, execution, expected in [
                (invalid, v, 2, route, EINVAL), (outside, nan, 2, route, EINVAL),
                (outside, v, 2, route, EINVAL), (invalid, nan, 2, route, EINVAL),
                (k, v, 0, route, ENOTSUP), (k, v, (1 << 20) + 1, route, ENOTSUP),
                (k, k, 2, route, ENOTSUP), (v, v, 2, route, ENOTSUP),
                (k, short, 2, route, EINVAL), (k, v, 2, 99, EINVAL), (None, v, 2, route, EINVAL),
            ]:
                with self.subTest(keys=kh, values=vh, cardinality=cardinality, execution=execution):
                    self.assertEqual(call(self.context, kh, vh, cardinality, execution, c.byref(out)),
                                     expected, self.diagnostic())
                    self.assertEqual(out.value, 17)
            self.assertEqual(call(self.context, k, v, 2, route, None), EINVAL)

    def test_top2_budget_rollback_and_retry(self):
        self.context = self.new_context(16 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        keys = self.native_chunks(pa.chunked_array([[2, 0, 2]], type=pa.int32()))
        values = self.native_chunks(pa.chunked_array([[3.0, -4.0, 7.0]], type=pa.float64()))
        ready = self.memory()
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            out = c.c_void_p(17)
            args = (self.context, keys, values, 65536, execution, c.byref(out))
            blocker = c.c_void_p()
            self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64, c.byref(blocker)))
            try:
                pinned = self.memory()
                self.assertEqual(self.lib.ma_chunked_group_top2_positions_f64(*args), EOOM, self.diagnostic())
                self.assertEqual(out.value, 17)
                self.assertEqual(self.memory().total, pinned.total)
            finally:
                self.lib.ma_buffer_release(blocker)
            self.ok(self.lib.ma_chunked_group_top2_positions_f64(*args))
            self.columns.append(out.value)
            self.assertEqual(self.export_array(out.value)[0].to_pylist(), [1, 2, 0])
            self.drop_column(out.value)
            self.assertEqual(self.memory().total, ready.total)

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
        for route in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            with self.subTest(route=route):
                blocker = c.c_void_p()
                # Capacities include 64 tail bytes plus alignment to 64 bytes
                # (CPU) or the VM page (Metal). Leave exactly 64 KiB available.
                self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64,
                                                 c.byref(blocker)))
                try:
                    pinned = self.memory()
                    k, v = c.c_void_p(7), c.c_void_p(9)
                    before = self.dispatches()
                    status = self.lib.ma_chunked_group_sum_i64(self.context, column, column, c.byref(opts),
                                                              route, c.byref(k), c.byref(v))
                    self.assertEqual(status, EOOM, self.diagnostic())
                    self.assertEqual((k.value, v.value), (7, 9))
                    self.assertEqual(self.dispatches() > before, route == GPU)
                    after = self.memory()
                    self.assertEqual((after.owned, after.reserved, after.total, after.allocation_count),
                                     (pinned.owned, pinned.reserved, pinned.total, pinned.allocation_count))
                    self.assertLessEqual(after.peak, after.limit)
                finally:
                    self.lib.ma_buffer_release(blocker)
                self.ok(self.lib.ma_chunked_group_sum_i64(self.context, column, column, c.byref(opts),
                                                         route, c.byref(k), c.byref(v)))
                self.columns.extend((k.value, v.value))
                for handle in (k.value, v.value):
                    self.assertEqual(self.export_array(handle)[0].to_pylist(), source)
                    self.drop_column(handle)
                self.assertEqual(self.memory().total, ready.total)

    def test_code_pair_rejections_leave_all_outputs_untouched(self):
        call = self.lib.ma_chunked_group_sum_codes2_i32
        valid = self.native_chunks(pa.chunked_array([[1]], type=pa.int32()))
        null = self.native_chunks(pa.chunked_array([[None]], type=pa.int8()))
        negative = self.native_chunks(pa.chunked_array([[-1]], type=pa.int16()))
        outside = self.native_chunks(pa.chunked_array([[2]], type=pa.int32()))
        wide = self.native_chunks(pa.chunked_array([[1]], type=pa.int64()))
        empty = self.native_chunks(pa.chunked_array([[]], type=pa.int32()))
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            one, two, total = (c.c_void_p(x) for x in (7, 11, 13))
            outputs = c.byref(one), c.byref(two), c.byref(total)
            for a, b, v, card0, card1, expected in [
                (null, negative, valid, 2, 2, EINVAL), (outside, null, valid, 2, 2, EINVAL),
                (valid, valid, valid, 0, 1, ENOTSUP), (valid, valid, valid, 1 << 31, 2, ENOTSUP),
                (wide, valid, valid, 2, 2, ENOTSUP), (valid, valid, wide, 2, 2, ENOTSUP),
                (empty, valid, valid, 2, 2, EINVAL),
            ]:
                self.assertEqual(call(self.context, a, b, v, card0, card1, execution, *outputs),
                                 expected, self.diagnostic())
                self.assertEqual((one.value, two.value, total.value), (7, 11, 13))
            for bad in [(outputs[0], outputs[0], outputs[2]), (outputs[0], outputs[1], outputs[0]),
                        (outputs[0], outputs[2], outputs[2]), (None, outputs[1], outputs[2])]:
                self.assertEqual(call(self.context, valid, valid, valid, 2, 2, execution, *bad), EINVAL)
                self.assertEqual((one.value, two.value, total.value), (7, 11, 13))

    def test_code_pair_contiguous_rejects_invalid_codes_in_either_key(self):
        # Null-free, single-chunk, equal-width inputs select each specialized
        # Metal kernel. Reject after observing a valid row, publishing no result.
        amounts = self.native_chunks(pa.chunked_array([[10, 20]], type=pa.int32()))
        for width in (pa.int8(), pa.int16(), pa.int32()):
            valid = self.native_chunks(pa.chunked_array([[0, 1]], type=width))
            for value in (-1, 2):
                invalid = self.native_chunks(pa.chunked_array([[0, value]], type=width))
                for inputs in ((invalid, valid), (valid, invalid)):
                    for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                        with self.subTest(width=width, value=value, invalid_left=inputs[0] == invalid,
                                          execution=execution):
                            outputs = [c.c_void_p(x) for x in (7, 11, 13)]
                            before = self.dispatches()
                            status = self.lib.ma_chunked_group_sum_codes2_i32(
                                self.context, *inputs, amounts, 2, 2, execution, *(c.byref(x) for x in outputs))
                            self.assertEqual(status, EINVAL, self.diagnostic())
                            self.assertEqual(self.dispatches() > before, execution == GPU)
                            self.assertEqual([x.value for x in outputs], [7, 11, 13])

    def test_code_pair_last_slot_of_maximum_domain(self):
        a = self.native_chunks(pa.chunked_array([[255, 0, 255, 255]], type=pa.int16()))
        b = self.native_chunks(pa.chunked_array([[255, 0, 254, 255]], type=pa.int16()))
        values = self.native_chunks(pa.chunked_array([[2, 3, 5, 7]], type=pa.int32()))
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            with self.subTest(execution=execution):
                outputs = [c.c_void_p() for _ in range(3)]
                self.ok(self.lib.ma_chunked_group_sum_codes2_i32(
                    self.context, a, b, values, 256, 256, execution, *(c.byref(x) for x in outputs)))
                self.columns.extend(x.value for x in outputs)
                for handle, expected in zip(outputs, ([255, 0, 255], [255, 0, 254], [9, 3, 5]), strict=True):
                    self.assertEqual(self.export_array(handle.value)[0].to_pylist(), expected)

    def test_code_pair_budget_rollback_and_retry(self):
        self.context = self.new_context(8 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        source = self.native_chunks(pa.chunked_array([[3, 1, 3]], type=pa.int32()))
        ready = self.memory()
        for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
            one, two, total = (c.c_void_p(x) for x in (7, 11, 13))
            args = (self.context, source, source, source, 256, 256, execution,
                    c.byref(one), c.byref(two), c.byref(total))
            blocker = c.c_void_p()
            self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 65536 - 64, c.byref(blocker)))
            try:
                pinned = self.memory()
                self.assertEqual(self.lib.ma_chunked_group_sum_codes2_i32(*args), EOOM, self.diagnostic())
                self.assertEqual((one.value, two.value, total.value), (7, 11, 13))
                self.assertEqual(self.memory().total, pinned.total)
            finally:
                self.lib.ma_buffer_release(blocker)
            self.ok(self.lib.ma_chunked_group_sum_codes2_i32(*args))
            self.columns.extend((one.value, two.value, total.value))
            for handle, values in ((one, [3, 1]), (two, [3, 1]), (total, [6, 1])):
                self.assertEqual(self.export_array(handle.value)[0].to_pylist(), values)
                self.drop_column(handle.value)
            self.assertEqual(self.memory().total, ready.total)

    def test_code_pair_contended_signed_carries_and_first_order(self):
        # Four hot slots share updates from many threadgroups. The first two
        # totals cross many 32-bit boundaries in opposite directions; the
        # third mixes both signs. First appearance differs from slot order.
        pairs = [(3, 2), (0, 5), (3, 1), (1, 3)]
        n = 16_411
        high, low = (1 << 31) - 1, -(1 << 31)
        for width0, width1, fragmented in [
            (pa.int8(), pa.int8(), False), (pa.int16(), pa.int16(), False),
            (pa.int32(), pa.int32(), False), (pa.int16(), pa.int8(), True),
        ]:
            left, right, amounts = [], [], []
            expected = {}
            for i in range(n):
                a, b = pairs[i % len(pairs)]
                value = (high, low, high if i % 8 == 2 else low, 0)[i % 4]
                if fragmented:
                    if i > 4 and i % 19 == 0:
                        a = None
                    if i > 4 and i % 31 == 0:
                        b = None
                    if i % 4 == 3 or i % 29 == 0:
                        value = None
                left.append(a)
                right.append(b)
                amounts.append(value)
                if a is not None and b is not None:
                    expected[a, b] = expected.get((a, b), 0) + (value or 0)
            self.assertGreater(expected[3, 2], 1 << 32)
            self.assertLess(expected[0, 5], -(1 << 32))

            def column(data, dtype, cut):
                if not fragmented:
                    return self.native_chunks(pa.chunked_array([data], type=dtype))
                # Independently sliced Arrow chunks, including an empty chunk.
                pieces = [data[:cut], [], data[cut:]]
                arrays = [pa.array([0, *piece], type=dtype).slice(1) for piece in pieces]
                return self.native_chunks(pa.chunked_array(arrays))

            inputs = (column(left, width0, 103), column(right, width1, n // 2), column(amounts, pa.int32(), n - 1))
            for execution in ([CPU, GPU] if self.storage_kind == 2 else [CPU]):
                with self.subTest(widths=(width0, width1), fragmented=fragmented, execution=execution):
                    outputs = [c.c_void_p() for _ in range(3)]
                    before = self.dispatches()
                    self.ok(self.lib.ma_chunked_group_sum_codes2_i32(
                        self.context, *inputs, 4, 6, execution, *(c.byref(x) for x in outputs)))
                    self.columns.extend(x.value for x in outputs)
                    self.assertEqual(self.dispatches() > before, execution == GPU)
                    arrays = [self.export_array(x.value)[0] for x in outputs]
                    self.assertEqual([a.type for a in arrays], [width0, width1, pa.int64()])
                    self.assertEqual(list(zip(*(a.to_pylist() for a in arrays), strict=True)),
                                     [(a, b, total) for (a, b), total in expected.items()])
