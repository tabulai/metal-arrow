"""Check exact grouped integer moments and squared Pearson correlation through the C ABI."""
import ctypes as c
from fractions import Fraction

import numpy as np

from test_native_arrow import NativeArrowCase
from test_native_cpu import Result, View
from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU


def exact_score(pairs):
    n = len(pairs)
    sx = sum(x for x, _ in pairs)
    sy = sum(y for _, y in pairs)
    vx = n * sum(x*x for x, _ in pairs) - sx*sx
    vy = n * sum(y*y for _, y in pairs) - sy*sy
    if n < 2 or not vx or not vy:
        return None
    cov = n * sum(x*y for x, y in pairs) - sx*sy
    return float(Fraction(cov*cov, vx*vy))


class GroupCorrelationTests(NativeArrowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        cls.lib.ma_group_corr_squared_i32.argtypes = [v, p(View), p(View), p(View), p(View), c.c_uint32,
                                                      c.c_uint32, c.c_int, p(v), p(Result)]
        cls.lib.ma_cpu_segment_corr_squared_i32.argtypes = [v, p(View), p(View), p(View), p(View), c.c_int, p(Result)]
        cls.lib.ma_buffer_copy_from_host.argtypes = [v, v, c.c_uint64, p(v)]
        cls.lib.ma_buffer_data.argtypes = [v, p(v), p(c.c_uint64)]
        cls.lib.ma_buffer_release.argtypes = [v]
        cls.lib.ma_buffer_release.restype = None
        cls.lib.ma_buffer_zeros.argtypes = [v, c.c_uint64, p(v)]
        cls.lib.ma_context_set_cache_limit.argtypes = [v, c.c_uint64]
        cls.lib.ma_context_execution_info.argtypes = [v, p(ExecutionInfo)]

    def view(self, values, dtype, context=None):
        data = np.asarray(values, dtype=dtype)
        # Exercise a nonzero offset in each independently owned buffer.
        prefix = data.itemsize
        payload = bytes(prefix) + data.tobytes()
        handle = c.c_void_p()
        self.ok(self.lib.ma_buffer_copy_from_host(context or self.context, payload, len(payload), c.byref(handle)))
        self.addCleanup(self.lib.ma_buffer_release, handle)
        return View(c.sizeof(View), 1, handle, None, prefix, 0, len(data), prefix, 0)

    def inputs(self, a, b, x, y, width=np.int8):
        return [self.view(a, width), self.view(b, np.int32), self.view(x, np.int32), self.view(y, np.int32)]

    def raw(self, handle, dtype):
        self.addCleanup(self.lib.ma_buffer_release, handle)
        ptr, size = c.c_void_p(), c.c_uint64()
        self.ok(self.lib.ma_buffer_data(handle, c.byref(ptr), c.byref(size)))
        return np.frombuffer(c.string_at(ptr.value, size.value), dtype=dtype)

    def check_segments(self, bounds, pos, x, y, expected, mode=CPU):
        result = Result()
        self.ok(self.lib.ma_cpu_segment_corr_squared_i32(self.context, c.byref(bounds),
                c.byref(pos) if pos is not None else None, c.byref(x), c.byref(y), mode, c.byref(result)))
        self.assertEqual(result.length, len(expected))
        self.assertEqual(result.null_count, expected.count(None))
        actual = self.raw(result.values, np.float64)
        if result.null_count:
            packed = self.raw(result.validity, np.uint8)
            valid = np.unpackbits(packed, bitorder="little")
            np.testing.assert_array_equal(valid[:len(actual)], [s is not None for s in expected])
            self.assertFalse(valid[len(actual):].any())
            self.assertFalse(actual.view(np.uint64)[valid[:len(actual)] == 0].any())
        else:
            self.assertIsNone(result.validity)
        np.testing.assert_allclose(actual, [s if s is not None else 0. for s in expected], rtol=5e-16, atol=0)

    def test_segment_near_zero_pairwise_nulls_and_interval(self):
        # The centered covariance numerator is -8 while raw cross-products
        # approach 2^62. Centering in double instead would round R² to zero.
        v = 2**31 - 1
        a = [v, -v, v-1, -v+1, 3, 9, 10, 3]
        b = [v-2, -v+2, -v+1, v-1, 5, 7, 19, 5]
        x, y = self.view(a, np.int32), self.view(b, np.int32)
        valid_x = [True]*6 + [False, True]
        valid_y = [True]*5 + [False, True, True]
        for source, validity, shift in [(x, valid_x, 3), (y, valid_y, 5)]:
            bitmap = self.view(np.packbits([0]*shift + validity, bitorder="little"), np.uint8)
            source.validity = bitmap.values
            source.validity_bit_offset = 8 + shift
        score = exact_score(list(zip(a[:4], b[:4])))
        self.assertGreater(score, 0)
        # Identity positions, independent masks, empty/constant groups.
        self.check_segments(self.view([0, 4, 7, 7, 8], np.uint32), None, x, y, [score, None, None, None], AUTO)
        for dtype in (np.uint32, np.uint64):
            order = self.view([555, 3, 1, 2, 0, 6, 5, 4, 4, 7, 999], dtype)
            self.check_segments(self.view([1, 5, 7, 10], np.uint64), order, x, y, [score, None, None])
        self.check_segments(self.view([0], np.uint32), None, self.view([], np.int32), self.view([], np.int32), [])

    def test_segment_many_groups_and_repeated_positions(self):
        rng = np.random.default_rng(332017)
        a = rng.integers(-2**31, 2**31, 30_123, dtype=np.int32)
        b = rng.integers(-2**31, 2**31, len(a), dtype=np.int32)
        order = rng.integers(0, len(a), 27_000, dtype=np.uint32)
        offsets = np.arange(0, len(order)+1, 250, dtype=np.uint64)
        expected = [exact_score([(int(a[i]), int(b[i])) for i in order[start:stop]])
                    for start, stop in zip(offsets[:-1], offsets[1:])]
        self.check_segments(self.view(offsets, np.uint64), self.view(order, np.uint32),
                            self.view(a, np.int32), self.view(b, np.int32), expected)

    def test_segment_rejections_leave_output_untouched(self):
        x, y = self.view([1, 2], np.int32), self.view([3, 4], np.int32)
        bounds, order = self.view([0, 2], np.uint32), self.view([0, 1], np.uint64)
        nullable = View.from_buffer_copy(order)
        nullable.validity = nullable.values
        for edges, positions, second, mode, status in (
                (self.view([], np.uint32), order, y, CPU, EINVAL),
                (self.view([0, 2, 1], np.uint32), order, y, CPU, EINVAL),
                (self.view([0, 3], np.uint32), None, y, CPU, EINVAL),
                (bounds, self.view([1, 2**64-1], np.uint64), y, CPU, EINVAL),
                (bounds, nullable, y, CPU, EINVAL), (bounds, order, self.view([3], np.int32), CPU, EINVAL),
                (bounds, order, self.view([3, 4], np.int64), CPU, EINVAL),
                (bounds, order, self.view([3, 4], np.int32, self.new_context()), CPU, EINVAL),
                (bounds, order, y, GPU, ENOTSUP), (bounds, order, y, 999, EINVAL)):
            out = Result(5, 6, 7, 8)
            result = self.lib.ma_cpu_segment_corr_squared_i32(self.context, c.byref(edges),
                     c.byref(positions) if positions is not None else None, c.byref(x), c.byref(second),
                     mode, c.byref(out))
            self.assertEqual(result, status, self.diagnostic())
            self.assertEqual((out.values, out.validity, out.length, out.null_count), (5, 6, 7, 8))

    def check_groups(self, data, width, domains):
        a, b, x, y = data
        groups = {}
        reps = {}
        for i, (k0, k1, xi, yi) in enumerate(zip(a, b, x, y)):
            key = (k0, k1)
            groups.setdefault(key, []).append((int(xi), int(yi)))
            reps.setdefault(key, i)
        keys = sorted(groups)
        expect = [exact_score(groups[key]) for key in keys]
        views = self.inputs(a, b, x, y, width)
        out, first = Result(), c.c_void_p()
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        before = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
        self.ok(self.lib.ma_group_corr_squared_i32(self.context, *(c.byref(v) for v in views), *domains, GPU,
                                                   c.byref(first), c.byref(out)))
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        after = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
        self.assertEqual(tuple(y-x for x, y in zip(before, after)), (1, int(bool(len(a))), int(bool(len(a)))))
        self.assertEqual(out.length, len(keys))
        self.assertEqual(out.null_count, expect.count(None))
        np.testing.assert_array_equal(self.raw(first, np.uint32), [reps[key] for key in keys])
        values = self.raw(out.values, np.float64)
        if out.null_count:
            bits = np.unpackbits(self.raw(out.validity, np.uint8), bitorder="little")
            np.testing.assert_array_equal(bits[:len(keys)], [v is not None for v in expect])
            self.assertFalse(bits[len(keys):].any())
            self.assertFalse(values.view(np.uint64)[bits[:len(keys)] == 0].any())
        else:
            self.assertIsNone(out.validity)
        np.testing.assert_allclose(values, [0. if v is None else v for v in expect], rtol=5e-16, atol=0)

    def test_contended_signed_96_bit_moments_and_cancellation(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        n = 25013
        hi, lo = 2**31-1, -(2**31)
        rng = np.random.default_rng(937)
        a = rng.integers(0, 4, n)
        b = rng.integers(1, 5, n)
        x = rng.integers(lo, hi+1, n, dtype=np.int64)
        y = rng.integers(lo, hi+1, n, dtype=np.int64)
        # Tiny variance and negative covariances at nonzero means; converting
        # any raw moment to float before subtraction destroys these results.
        mask = a == 0
        x[mask] = hi - (x[mask] % 7)
        y[mask] = lo + (y[mask] % 11)
        # Both signs of perfect correlation, exact zero-variance and singleton.
        y[a == 1] = -x[a == 1] - 1
        y[a == 2] = x[a == 2]
        x[(a == 3) & (b == 1)] = lo
        y[(a == 3) & (b == 2)] = hi
        a[0], b[0], x[1:3], y[1:3] = 4, 4, [lo, hi], [hi, lo]
        for width in (np.int8, np.int16, np.int32):
            with self.subTest(width=width):
                self.check_groups((a, b, x, y), width, (5, 5))

    def test_empty_and_last_domain_slot(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        self.check_groups(([], [], [], []), np.int8, (1024, 1024))
        self.check_groups(([1023, 0, 1023, 0], [1023, 1, 1023, 1], [-2, 9, 4, 10], [7, 33, 88, 32]),
                          np.int16, (1024, 1024))

    def rejected(self, views, domains, status, mode=GPU, alias=False):
        first, result = c.c_void_p(17), Result(19, 21, 23, 25)
        # A pointer into the fixed-width result would corrupt an owned handle.
        first_ptr = c.cast(c.byref(result, c.sizeof(c.c_void_p)), c.POINTER(c.c_void_p)) if alias else c.byref(first)
        got = self.lib.ma_group_corr_squared_i32(self.context, *(c.byref(v) if v is not None else None for v in views),
                                                 *domains, mode, first_ptr, c.byref(result))
        self.assertEqual(got, status, self.diagnostic())
        self.assertEqual((first.value, result.values, result.validity, result.length, result.null_count),
                         (17, 19, 21, 23, 25))

    def test_geometry_keys_and_forced_execution(self):
        v = self.inputs([0, 1], [0, 1], [1, 7], [-3, 9])
        domain = (2, 2)
        self.rejected(v, domain, ENOTSUP, CPU)
        self.rejected(v, domain, ENOTSUP, AUTO)
        self.rejected(v, domain, EINVAL, 999)
        self.rejected(v, domain, EINVAL, alias=True)
        for bad in [(0, 1), (1024, 1025), (2**32-1, 2**32-1)]:
            self.rejected(v, bad, ENOTSUP)
        invalid = View.from_buffer_copy(v[0])
        invalid.validity = invalid.values
        self.rejected([invalid, *v[1:]], domain, ENOTSUP)
        self.rejected([self.view([0, 1], np.int64), *v[1:]], domain, EINVAL)
        self.rejected([*v[:3], self.view([1], np.int32)], domain, EINVAL)
        self.rejected([*v[:3], None], domain, EINVAL)
        foreign = self.view([0, 1], np.int32, context=self.new_context())
        self.rejected([*v[:3], foreign], domain, EINVAL)
        if self.storage_kind != 2:
            self.rejected(v, domain, ENOTSUP)
            return
        for width in (np.int8, np.int16, np.int32):
            for bad in (-1, 2):
                self.rejected([self.view([0, bad], width), *v[1:]], domain, EINVAL)
                self.rejected([v[0], self.view([0, bad], np.int32), *v[2:]], domain, EINVAL)
        unaligned = View.from_buffer_copy(v[1])
        unaligned.values_offset = 1
        self.rejected([v[0], unaligned, *v[2:]], domain, ENOTSUP)

    def test_budget_failure_recovers_without_publication(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        self.context = self.new_context(budget=4 << 20)
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        v = self.inputs([0, 1], [0, 0], [1, 2], [0, 0])
        info = self.memory()
        blocker = c.c_void_p()
        self.ok(self.lib.ma_buffer_zeros(self.context, info.limit - info.total - 32768, c.byref(blocker)))
        try:
            pinned = self.memory().total
            self.rejected(v, (256, 256), EOOM)
            self.assertEqual(self.memory().total, pinned)
        finally:
            self.lib.ma_buffer_release(blocker)
        self.check_groups(([0, 1], [0, 0], [1, 2], [0, 0]), np.int8, (256, 256))
