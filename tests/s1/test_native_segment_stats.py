"""Exercise the grouped median and sample standard deviation C ABI on immutable buffers."""
import ctypes as c
import math
import statistics

import numpy as np

from test_native_arrow import NativeArrowCase
from test_native_cpu import Result, View
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU


class SegmentStatsTests(NativeArrowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        cls.lib.ma_cpu_segment_median_stddev.argtypes = [v, p(View), p(View), p(View), c.c_int, p(Result), p(Result)]
        cls.lib.ma_buffer_copy_from_host.argtypes = [v, v, c.c_uint64, p(v)]
        cls.lib.ma_buffer_zeros.argtypes = [v, c.c_uint64, p(v)]
        cls.lib.ma_context_set_cache_limit.argtypes = [v, c.c_uint64]
        cls.lib.ma_buffer_data.argtypes = [v, p(v), p(c.c_uint64)]
        cls.lib.ma_buffer_release.argtypes = [v]
        cls.lib.ma_buffer_release.restype = None

    def buffer(self, payload):
        handle = c.c_void_p()
        self.ok(self.lib.ma_buffer_copy_from_host(self.context, payload, len(payload), c.byref(handle)))
        self.addCleanup(self.lib.ma_buffer_release, handle)
        return handle

    def view(self, values, dtype, valid=None):
        # Every view is deliberately byte-unaligned, and every bitmap starts
        # midway through a byte.
        values = np.asarray(values, dtype=dtype)
        buf = self.buffer(b"x" + values.tobytes())
        mask = None if valid is None else self.buffer(np.packbits([1] * 3 + list(valid), bitorder="little").tobytes())
        return View(c.sizeof(View), 1, buf, mask, 1, 3, len(values), values.itemsize, 0)

    def raw(self, handle):
        ptr, size = c.c_void_p(), c.c_uint64()
        self.ok(self.lib.ma_buffer_data(handle, c.byref(ptr), c.byref(size)))
        return c.string_at(ptr.value, size.value)

    def read(self, result):
        self.addCleanup(self.lib.ma_buffer_release, result.values)
        data = np.frombuffer(self.raw(result.values), np.float64)
        self.assertEqual(len(data), result.length)
        if result.validity:
            self.addCleanup(self.lib.ma_buffer_release, result.validity)
            bits = np.unpackbits(np.frombuffer(self.raw(result.validity), np.uint8), bitorder="little")
            self.assertFalse(bits[len(data):].any())
            valid = bits[:len(data)].astype(bool)
            self.assertEqual(result.null_count, len(valid) - valid.sum())
            self.assertFalse(data.view(np.uint64)[~valid].any())
        else:
            self.assertEqual(result.null_count, 0)
            valid = np.ones(len(data), dtype=bool)
        return [float(x) if ok else None for x, ok in zip(data, valid)]

    def reduced(self, bounds, positions, source, want_med=True, want_sd=True, mode=CPU):
        med = Result() if want_med else None
        sd = Result() if want_sd else None
        self.ok(self.lib.ma_cpu_segment_median_stddev(self.context, c.byref(bounds),
                c.byref(positions) if positions is not None else None, c.byref(source), mode,
                c.byref(med) if want_med else None, c.byref(sd) if want_sd else None))
        return (self.read(med) if want_med else None, self.read(sd) if want_sd else None)

    def test_projection_masks_infinities_signed_zero_and_empty(self):
        values = self.view([99, np.nan, -np.inf, 3., np.inf, -0., 0., 11.], np.float64,
                           [False, True, True, True, True, True, True, True])
        # Invalid guard positions lie outside the selected interval. Noncontiguous
        # and repeated rows exercise the same primitive used for filtered keys.
        pos = self.view([444, 0, 1, 7, 2, 4, 5, 6, 5, 4, 3, 2, 3, 6, 5, 333], np.uint32)
        bounds = self.view([1, 1, 3, 4, 6, 9, 11, 13, 15], np.uint64)
        med, sd = self.reduced(bounds, pos, values)
        self.assertEqual(med[:3], [None, None, 11.])
        self.assertEqual(sd[:3], [None, None, None])
        self.assertTrue(math.isnan(med[3]) and math.isnan(sd[3]))
        self.assertTrue(np.signbit(med[4]))
        self.assertFalse(np.signbit(med[-1]))
        self.assertEqual(med[5:7], [np.inf, -np.inf])
        self.assertEqual((sd[4], sd[-1]), (0., 0.))
        self.assertTrue(math.isnan(sd[5]) and math.isnan(sd[6]))
        self.assertEqual(self.reduced(self.view([0], np.uint32), None,
                                      self.view([], np.float64)), ([], []))
        self.assertEqual(self.reduced(self.view([0, 0], np.uint32), None,
                                      self.view([], np.float64)), ([None], [None]))

    def test_accurate_finite_extremes_and_input_types(self):
        tiny = float(np.nextafter(0., 1.))
        maximum = float(np.finfo(np.float64).max)
        huge = 1e300
        pairs = [[1e16, 1e16 + 2.], [huge, math.nextafter(huge, math.inf)],
                 [-1e308, 1e308], [-maximum, maximum], [tiny, 3*tiny],
                 [maximum, maximum], [1., 1.00000000000001, 3., 1., 1.]]
        sizes = np.cumsum([0, *(len(group) for group in pairs)])
        med, sd = self.reduced(self.view(sizes, np.uint32), None,
                               self.view([x for group in pairs for x in group], np.float64), mode=AUTO)
        self.assertEqual(med[:6], [1e16, huge + (pairs[1][1] - huge) / 2, 0., 0., 2*tiny, maximum])
        self.assertEqual(sd[3], math.inf)
        for i in (0, 1, 2, 4, 5, 6):
            self.assertTrue(math.isclose(sd[i], statistics.stdev(pairs[i]), rel_tol=4e-16), (i, sd[i]))
        values = self.view([-(2**31), 2**31-1], np.int32)
        bounds = self.view([0, 3], np.uint64)
        order = self.view([0, 1, 1], np.uint64)
        self.assertEqual(self.reduced(bounds, order, values, want_sd=False), ([2**31-1], None))
        both = self.reduced(bounds, order, values)
        self.assertEqual(self.reduced(bounds, order, values, want_med=False), (None, both[1]))

    def test_scratch_failure_rolls_back_and_can_retry(self):
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        value = self.view(np.zeros(16_384), np.float64)
        bounds = self.view([0, value.length], np.uint32)
        ready = self.memory()
        blocker = c.c_void_p()
        self.ok(self.lib.ma_buffer_zeros(self.context, ready.limit - ready.total - 32768, c.byref(blocker)))
        try:
            pinned = self.memory().total
            med, sd = Result(12, 0, 0, 0), Result(13, 0, 0, 0)
            self.assertEqual(self.lib.ma_cpu_segment_median_stddev(self.context, c.byref(bounds), None,
                             c.byref(value), CPU, c.byref(med), c.byref(sd)), EOOM)
            self.assertEqual((med.values, sd.values), (12, 13))
            self.assertEqual(self.memory().total, pinned)
        finally:
            self.lib.ma_buffer_release(blocker)
        self.assertEqual(self.reduced(bounds, None, value), ([0.], [0.]))

    def test_many_groups_match_independent_reference(self):
        rng = np.random.default_rng(785)
        values = rng.integers(-30000, 30000, 30_000, dtype=np.int32)
        order = rng.permutation(len(values)).astype(np.uint32)
        bounds = np.arange(0, len(values) + 1, 200, dtype=np.uint32)
        med, sd = self.reduced(self.view(bounds, np.uint32), self.view(order, np.uint32),
                               self.view(values, np.int32))
        grouped = values[order].reshape(-1, 200)
        np.testing.assert_array_equal(med, np.median(grouped, axis=1))
        np.testing.assert_allclose(sd, np.std(grouped, axis=1, ddof=1), rtol=5e-16)

    def test_invalid_bounds_indices_and_outputs_leave_sentinels(self):
        bounds, order, values = self.view([0, 2], np.uint32), self.view([0, 1], np.uint32), self.view([9, .5], np.float64)
        med, sd = Result(11, 22, 33, 44), Result(55, 66, 77, 88)
        for b, p, v, mode, median, stddev, code in (
                (self.view([], np.uint32), order, values, CPU, med, sd, EINVAL),
                (self.view([0, 2, 1], np.uint32), order, values, CPU, med, sd, EINVAL),
                (self.view([3], np.uint64), order, values, CPU, med, sd, EINVAL),
                (bounds, self.view([1, 2**64-1], np.uint64), values, CPU, med, sd, EINVAL),
                (bounds, self.view([0, 1], np.uint32, [1, 1]), values, CPU, med, sd, EINVAL),
                (bounds, order, self.view([2, 3], np.int16), CPU, med, sd, EINVAL),
                (bounds, order, values, CPU, med, med, EINVAL),
                (bounds, order, values, CPU, None, None, EINVAL),
                (bounds, order, values, GPU, med, sd, ENOTSUP)):
            status = self.lib.ma_cpu_segment_median_stddev(self.context, c.byref(b), c.byref(p), c.byref(v), mode,
                        c.byref(median) if median is not None else None, c.byref(stddev) if stddev is not None else None)
            self.assertEqual(status, code)
            self.assertEqual((med.values, med.validity, med.length, med.null_count), (11, 22, 33, 44))
            self.assertEqual((sd.values, sd.validity, sd.length, sd.null_count), (55, 66, 77, 88))
