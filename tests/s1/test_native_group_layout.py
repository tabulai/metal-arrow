"""Check stable two-code layout and the raw C ABI's failure contract."""
import ctypes as c

import numpy as np

from test_native_arrow import NativeArrowCase
from test_native_cpu import View
from test_native_gpu import ExecutionInfo
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOOM, GPU


class GroupLayoutTests(NativeArrowCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        cls.lib.ma_group_layout_codes2.argtypes = [v, p(View), p(View), p(View), c.c_uint32, c.c_uint32,
                                                   c.c_int, p(v), p(v), p(v)]
        cls.lib.ma_buffer_copy_from_host.argtypes = [v, v, c.c_uint64, p(v)]
        cls.lib.ma_buffer_data.argtypes = [v, p(v), p(c.c_uint64)]
        cls.lib.ma_buffer_zeros.argtypes = [v, c.c_uint64, p(v)]
        cls.lib.ma_buffer_release.argtypes = [v]
        cls.lib.ma_buffer_release.restype = None
        cls.lib.ma_context_set_cache_limit.argtypes = [v, c.c_uint64]
        cls.lib.ma_context_execution_info.argtypes = [v, p(ExecutionInfo)]

    def view(self, data, dtype):
        data = np.asarray(data, dtype=dtype)
        prefix = data.itemsize
        buf = c.c_void_p()
        payload = bytes(prefix) + data.tobytes()
        self.ok(self.lib.ma_buffer_copy_from_host(self.context, payload, len(payload), c.byref(buf)))
        self.addCleanup(self.lib.ma_buffer_release, buf)
        return View(c.sizeof(View), 1, buf, None, prefix, 0, len(data), prefix, 0)

    def read(self, handle, dtype):
        ptr, size = c.c_void_p(), c.c_uint64()
        self.addCleanup(self.lib.ma_buffer_release, handle)
        self.ok(self.lib.ma_buffer_data(handle, c.byref(ptr), c.byref(size)))
        return np.frombuffer(c.string_at(ptr.value, size.value), dtype)

    def args(self, keys, second, values, domain):
        return [self.context, c.byref(keys), c.byref(second), c.byref(values), *domain]

    def check_layout(self, a, b, payload, domain):
        source = self.args(self.view(a, np.int32), self.view(b, np.int32), self.view(payload, payload.dtype), domain)
        handles = [c.c_void_p() for _ in range(3)]
        self.ok(self.lib.ma_group_layout_codes2(*source, GPU, *(c.byref(handle) for handle in handles)))
        stable = sorted(range(len(a)), key=lambda i: (a[i], b[i]))
        starts = [j for j, i in enumerate(stable) if not j or (a[stable[j-1]], b[stable[j-1]]) != (a[i], b[i])]
        np.testing.assert_array_equal(self.read(handles[0], payload.dtype), payload[stable])
        np.testing.assert_array_equal(self.read(handles[1], np.uint64), [*starts, len(a)])
        np.testing.assert_array_equal(self.read(handles[2], np.uint32), [stable[j] for j in starts])

    def test_stable_payload_bits_sparse_and_multitile(self):
        if self.storage_kind != 2:
            self.skipTest("layout needs Metal storage")
        # Stable ties preserve each individual NaN payload and signed zero bit.
        rng = np.random.default_rng(12423)
        rows = 17_039
        a = rng.integers(1, 101, rows)
        b = rng.integers(1, 101, rows)
        payload = rng.bit_generator.random_raw(rows)
        payload[:7] = [0x7ff8000000000042, 0xfff8000000000024, 0x8000000000000000, 0,
                       0x7ff0000000000000, 0xfff0000000000000, 0x7ff0000000000001]
        a[:7], b[:7] = 25, 25
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        before = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
        self.check_layout(a, b, payload, (101, 101))
        self.ok(self.lib.ma_context_execution_info(self.context, c.byref(info)))
        after = (info.gpu_operations, info.gpu_command_buffers, info.gpu_dispatches)
        self.assertEqual(tuple(y-x for x, y in zip(before, after)), (1, 4, 13))
        self.check_layout([1023, 0, 1023], [1023, 0, 1023], np.array([5, 6, 7], np.uint32), (1024, 1024))
        self.check_layout([0]*6, [0]*6, np.arange(6, dtype=np.uint32), (1, 1))
        self.check_layout([], [], np.empty(0, np.uint64), (11, 12))

    def test_geometry_domain_bounds_and_output_aliasing(self):
        a, b, v = self.view([0, 1], np.int32), self.view([0, 1], np.int32), self.view([4, 5], np.float64)
        def rejected(args, mode, status, alias=False):
            outs = [c.c_void_p(x) for x in (11, 22, 33)]
            pointers = [c.byref(x) for x in outs]
            if alias:
                pointers[-1] = pointers[0]
            self.assertEqual(self.lib.ma_group_layout_codes2(*args, mode, *pointers), status, self.diagnostic())
            self.assertEqual([x.value for x in outs], [11, 22, 33])
        normal = self.args(a, b, v, (2, 2))
        for mode in [AUTO, CPU]:
            rejected(normal, mode, ENOTSUP)
        rejected(normal, 999, EINVAL)
        rejected(normal, GPU, EINVAL, alias=True)
        rejected(self.args(a, b, self.view([1], np.float64), (2, 2)), GPU, EINVAL)
        for domain in [(0, 1), (1024, 1025), (0xffffffff, 0xffffffff)]:
            rejected(self.args(a, b, v, domain), GPU, ENOTSUP)
        nullable = View.from_buffer_copy(a)
        nullable.validity = a.values
        rejected(self.args(nullable, b, v, (2, 2)), GPU, ENOTSUP)
        if self.storage_kind != 2:
            rejected(normal, GPU, ENOTSUP)
            return
        for x, y in (([-1, 0], [0, 1]), ([0, 2], [0, 1]), ([0, 1], [1, -1]), ([1, 0], [0, 2])):
            rejected(self.args(self.view(x, np.int32), self.view(y, np.int32), v, (2, 2)), GPU, EINVAL)
        aligned = View.from_buffer_copy(a)
        aligned.values_offset = 1
        rejected(self.args(aligned, b, v, (2, 2)), GPU, ENOTSUP)

    def test_budget_rejection_is_atomic_and_retry_works(self):
        if self.storage_kind != 2:
            self.skipTest("layout needs Metal storage")
        self.ok(self.lib.ma_context_set_cache_limit(self.context, 0))
        a, b = self.view([0, 1], np.int32), self.view([0, 1], np.int32)
        v = self.view([4, 5], np.uint32)
        args = self.args(a, b, v, (1024, 1024))
        stats = self.memory()
        blocker = c.c_void_p()
        self.ok(self.lib.ma_buffer_zeros(self.context, stats.limit - stats.total - (1 << 20), c.byref(blocker)))
        outs = [c.c_void_p(x) for x in (5, 6, 7)]
        try:
            pinned = self.memory().total
            self.assertEqual(self.lib.ma_group_layout_codes2(*args, GPU, *(c.byref(x) for x in outs)), EOOM)
            self.assertEqual([x.value for x in outs], [5, 6, 7])
            self.assertEqual(self.memory().total, pinned)
        finally:
            self.lib.ma_buffer_release(blocker)
        self.ok(self.lib.ma_group_layout_codes2(*args, GPU, *(c.byref(x) for x in outs)))
        for handle, dtype, expected in zip(outs, [np.uint32, np.uint64, np.uint32], [[4, 5], [0, 1, 2], [0, 1]]):
            np.testing.assert_array_equal(self.read(handle, dtype), expected)
