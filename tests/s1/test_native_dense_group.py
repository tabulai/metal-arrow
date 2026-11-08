"""Direct C ABI checks for the dense mixed grouped reduction."""
import ctypes as c
import unittest

import numpy as np

from test_native_arrow import NativeArrowCase
from test_native_cpu import View
from test_native_selection import CPU, EINVAL, ENOTSUP, GPU


SLOTS = np.dtype([("first", "<u4"), ("count", "<u4"), ("a", "<i8"), ("b", "<i8"), ("v", "<f8")])


class DenseGroupTests(NativeArrowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        ptr, view = c.c_void_p, c.POINTER(View)
        cls.lib.ma_group_reduce_i32x2_f64.argtypes = [ptr, view, view, view, view, c.c_uint32, c.c_int, c.POINTER(ptr)]
        cls.lib.ma_group_reduce_i32x2_f64.restype = c.c_int
        cls.lib.ma_buffer_copy_from_host.argtypes = [ptr, ptr, c.c_uint64, c.POINTER(ptr)]
        cls.lib.ma_buffer_copy_from_host.restype = c.c_int
        cls.lib.ma_buffer_data.argtypes = [ptr, c.POINTER(ptr), c.POINTER(c.c_uint64)]
        cls.lib.ma_buffer_data.restype = c.c_int
        cls.lib.ma_buffer_release.argtypes = [ptr]
        cls.lib.ma_buffer_release.restype = None

    def view(self, values, dtype, context=None):
        values = np.asarray(values, dtype=dtype)
        data = np.empty(len(values) + 1, dtype=dtype)
        data[0], data[1:] = 0, values
        handle = c.c_void_p()
        self.ok(self.lib.ma_buffer_copy_from_host(context or self.context, data.ctypes.data, data.nbytes,
                                                   c.byref(handle)))
        self.addCleanup(self.lib.ma_buffer_release, handle)
        return View(c.sizeof(View), 1, handle, None, data.itemsize, 0, len(values), data.itemsize, 0)

    def inputs(self, keys=(0, 1), floats=(1., 2.)):
        return [self.view(keys, np.int32), self.view([2**31 - 1] * len(keys), np.int32),
                self.view([-2**31] * len(keys), np.int32), self.view(floats, np.float64)]

    def expect_failure(self, views, domain, status, context, route=GPU):
        out = c.c_void_p(13)
        args = [c.byref(v) if v is not None else None for v in views]
        before = self.memory(context) if context else None
        got = self.lib.ma_group_reduce_i32x2_f64(context, *args, domain, route, c.byref(out))
        self.assertEqual(got, status, self.diagnostic())
        self.assertEqual(out.value, 13, "a rejected call changed its output handle")
        if before is not None:
            after = self.memory(context)
            for name in ("owned", "borrowed", "reserved", "allocation_count"):
                self.assertEqual(getattr(after, name), getattr(before, name), name)

    def test_rejections_leave_the_output_untouched(self):
        v = self.inputs()
        ctx = self.context
        foreign = self.view([1., 2.], np.float64, self.new_context())
        nullable = View.from_buffer_copy(v[1])
        nullable.validity = v[0].values
        for label, bad, domain, status in (
                ("wrong width", [v[0], self.view([1, 2], np.int16), *v[2:]], 2, EINVAL),
                ("wrong length", [*v[:3], self.view([1.], np.float64)], 2, EINVAL),
                ("foreign buffer", [*v[:3], foreign], 2, EINVAL),
                ("missing keys", [None, *v[1:]], 2, EINVAL),
                ("missing measure", [*v[:2], None, v[3]], 2, EINVAL),
                ("validity bitmap", [v[0], nullable, *v[2:]], 2, ENOTSUP),
                ("empty domain", v, 0, ENOTSUP), ("oversize domain", v, (1 << 20) + 1, ENOTSUP)):
            with self.subTest(label=label):
                self.expect_failure(bad, domain, status, ctx)
        self.expect_failure(v, 2, EINVAL, None)
        self.expect_failure(v, 2, EINVAL, ctx, route=999)
        self.expect_failure(v, 2, ENOTSUP, ctx, route=CPU)
        if self.storage_kind != 2:
            self.expect_failure(v, 2, ENOTSUP, ctx)
        self.assertEqual(self.lib.ma_group_reduce_i32x2_f64(ctx, *(c.byref(x) for x in v), 2, GPU, None), EINVAL)

    def test_device_rejections_for_bounds_and_nan_in_both_routes(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        for domain in (2, 4099):
            for keys, floats, status in (([-1, 1], [1., 2.], EINVAL),
                                         ([1, domain], [1., np.nan], EINVAL),
                                         ([domain - 1, 0], [np.nan, 2.], ENOTSUP)):
                with self.subTest(domain=domain, keys=keys, status=status):
                    self.expect_failure(self.inputs(keys, floats), domain, status, self.context)

    def test_small_domain_input_nan_bits_across_host_slices(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        # Two CPU slices: 65 GPU tiles are divided as 33 + 32. Include
        # source-order block edges, both sides of the slice edge, and the tail.
        n = 262_151
        positions = (0, 63, 64, 135_167, 135_168, n - 1)
        nan_bits = (0x7ff8000000000001, 0x7ff0000000000001, 0xfff0000000000011)
        for domain in (1, 256):
            keys = np.arange(n, dtype=np.int32) % domain
            for index, position in enumerate(positions):
                floats = np.full(n, -0., dtype=np.float64)
                floats.view(np.uint64)[position] = nan_bits[index % len(nan_bits)]
                with self.subTest(domain=domain, position=position):
                    self.expect_failure(self.inputs(keys, floats), domain, ENOTSUP, self.context)

    def test_small_domain_bad_key_precedes_host_nan_rejection(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        n, domain = 262_151, 256
        for bad_key, position in ((-1, 0), (domain, n - 1)):
            keys = np.arange(n, dtype=np.int32) % domain
            keys[position] = bad_key
            floats = np.full(n, 1., dtype=np.float64)
            floats.view(np.uint64)[n - 1 - position] = 0x7ff0000000000001
            with self.subTest(bad_key=bad_key, position=position):
                self.expect_failure(self.inputs(keys, floats), domain, EINVAL, self.context)

    def test_sparse_boundary_groups_have_exact_slots_and_empty_padding(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage")
        for domain in (17, 65537):
            hi = domain - 1
            keys = [hi, 0, hi - 1, 0, hi, 3, hi - 1, 3, 7]
            floats = [-np.inf, -0., np.inf, -0., 2., np.inf, 4., -np.inf, np.nextafter(0., 1.)]
            args = self.inputs(keys, floats)
            out = c.c_void_p()
            self.ok(self.lib.ma_group_reduce_i32x2_f64(self.context, *(c.byref(v) for v in args),
                                                       domain, GPU, c.byref(out)))
            self.addCleanup(self.lib.ma_buffer_release, out)
            address, size = c.c_void_p(), c.c_uint64()
            self.ok(self.lib.ma_buffer_data(out, c.byref(address), c.byref(size)))
            self.assertEqual(size.value, domain * SLOTS.itemsize)
            expected = np.zeros(domain, dtype=SLOTS)
            # Infinity cancellation must yield the canonical positive quiet NaN.
            sums = {hi: -np.inf, 0: -0., hi - 1: np.inf, 3: np.nan, 7: np.nextafter(0., 1.)}
            for k, total in sums.items():
                count = keys.count(k)
                expected[k] = (keys.index(k), count, count * (2**31 - 1), count * -2**31, total)
            actual = np.frombuffer((c.c_uint8 * size.value).from_address(address.value), dtype=SLOTS)
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


if __name__ == "__main__":
    unittest.main()
