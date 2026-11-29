"""Forced-GPU raw primitives through the C ABI, against NumPy and PyArrow.

Build .build/s1 with MA_ENABLE_METAL=ON or set MA_S1_LIBRARY. Every GPU call
also runs on the native CPU route: statuses, diagnostics and bytes must match,
and the context's execution counters must show that the GPU route ran. A core
built without Metal must refuse forced GPU with MA_ENOTSUP; that is asserted,
and only the differential tests that need a GPU are skipped.
"""
import ctypes as c
import random
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from test_native_cpu import LIBRARY, Options, Result, View

CPU, GPU, AUTO = 1, 2, 3
EINVAL, ENOTSUP, EOVERFLOW = 1, 2, 3
CPU_STORAGE, METAL_STORAGE = 1, 2
POISON_UNWRITTEN = 1  # unwritten output reads 0xA5, so differences surface


class ExecutionInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("gpu_operations", c.c_uint64), ("gpu_command_buffers", c.c_uint64),
                ("gpu_dispatches", c.c_uint64), ("gpu_time_ns", c.c_uint64),
                ("native_allocations", c.c_uint64), ("cached_reuses", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class MemoryInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32)] + [
        (name, c.c_uint64) for name in ("limit", "owned", "borrowed", "reserved", "cached", "scratch",
                                        "external", "total", "peak", "allocation_count")] + [
        ("external_accounting_complete", c.c_uint32), ("reserved_word", c.c_uint32)]


class SortPairsResult(c.Structure):
    _fields_ = [("keys", c.c_void_p), ("values", c.c_void_p), ("length", c.c_uint64)]


class NativeGPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Missing core is a configuration failure, not a passing skipped suite.
        cls.lib = lib = c.CDLL(str(LIBRARY))
        p, v = c.POINTER, c.c_void_p
        signatures = {
            "ma_context_create": [p(Options), p(v)],
            "ma_context_execution_info": [v, p(ExecutionInfo)],
            "ma_context_memory_info": [v, p(MemoryInfo)],
            "ma_context_trim": [v],
            "ma_context_error_copy": [v, c.c_char_p, c.c_uint64],
            "ma_buffer_copy_from_host": [v, v, c.c_uint64, p(v)],
            "ma_buffer_zeros": [v, c.c_uint64, p(v)],
            "ma_buffer_data": [v, p(v), p(c.c_uint64)],
            "ma_cpu_take": [v, p(View), p(View), c.c_int, p(Result)],
            "ma_cpu_exclusive_scan_u64": [v, v, c.c_uint64, c.c_uint64, c.c_uint32, c.c_int, p(v)],
            "ma_cpu_sort_pairs": [v, p(View), p(View), c.c_uint32, c.c_int, p(SortPairsResult)],
            "ma_cpu_invert_permutation": [v, p(View), c.c_int, p(v)],
        }
        for name, arguments in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        for name in ("ma_context_release", "ma_buffer_release"):
            function = getattr(lib, name)
            function.argtypes, function.restype = [v], None
        # A Metal-enabled core admits Metal storage; a CPU-only core refuses it.
        context, probe = cls.create(METAL_STORAGE), c.c_void_p()
        cls.metal = lib.ma_buffer_zeros(context, 8, c.byref(probe)) == 0
        lib.ma_buffer_release(probe.value)
        lib.ma_context_release(context)

    @classmethod
    def create(cls, storage):
        options = Options(c.sizeof(Options), 1, storage, POISON_UNWRITTEN, 1 << 32, 0)
        handle = c.c_void_p()
        assert cls.lib.ma_context_create(c.byref(options), c.byref(handle)) == 0
        return handle.value

    def setUp(self):
        self.context = self.create(METAL_STORAGE if self.metal else CPU_STORAGE)
        self.handles = []

    def tearDown(self):
        for handle in self.handles:
            self.lib.ma_buffer_release(handle)
        self.lib.ma_context_release(self.context)

    def require_gpu(self):
        if not self.metal:
            self.skipTest("core built without Metal; test_forced_gpu_refusals covers it")

    def owned(self, payload, context=None):
        payload = bytes(payload)
        handle = c.c_void_p()
        self.assertEqual(self.lib.ma_buffer_copy_from_host(
            context or self.context, c.create_string_buffer(payload), len(payload), c.byref(handle)), 0)
        self.handles.append(handle.value)
        return handle.value

    def raw(self, handle):
        data, length = c.c_void_p(), c.c_uint64()
        self.assertEqual(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(length)), 0)
        return c.string_at(data, length.value)

    def view(self, payload, width, length, validity=None, byte_offset=0, bit_offset=0, context=None):
        values = self.owned(payload, context)
        bitmap = None if validity is None else self.owned(validity, context)
        return View(c.sizeof(View), 1, values, bitmap, byte_offset, bit_offset, length, width, 0)

    def release_outputs(self, keep):
        """Releases every handle after the first `keep` inputs."""
        for handle in self.handles[keep:]:
            self.lib.ma_buffer_release(handle)
        del self.handles[keep:]

    def diagnostic(self, context=None):
        text = c.create_string_buffer(512)
        self.assertEqual(self.lib.ma_context_error_copy(context or self.context, text, len(text)), 0)
        return text.value.decode()

    def counters(self, context=None):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.assertEqual(self.lib.ma_context_execution_info(context or self.context, c.byref(info)), 0)
        return info

    def both(self, call):
        """Runs call(execution) on the CPU, then forced on the GPU. Each call
        returns (status, outputs); both routes must agree exactly."""
        before = self.counters().gpu_operations
        # Read diagnostics first: any later successful call clears them.
        cpu = call(CPU)
        cpu_message = self.diagnostic() if cpu[0] else ""
        self.assertEqual(self.counters().gpu_operations, before)
        gpu = call(GPU)
        gpu_message = self.diagnostic() if gpu[0] else ""
        self.assertEqual((gpu[0], gpu_message), (cpu[0], cpu_message))
        self.assertEqual(gpu[1], cpu[1])
        self.assertEqual(self.counters().gpu_operations, before + (gpu[0] == 0))
        self.last = gpu_message
        return gpu

    def take(self, values, indices, execution):
        result = Result(c.c_void_p(1), c.c_void_p(2), 3, 4)
        status = self.lib.ma_cpu_take(self.context, c.byref(values), c.byref(indices), execution, c.byref(result))
        if status:
            self.assertEqual((result.values, result.validity, result.length, result.null_count), (1, 2, 3, 4))
            return status, None
        self.handles.extend(h for h in (result.values, result.validity) if h)
        bitmap = self.raw(result.validity) if result.validity else None
        return status, (self.raw(result.values), bitmap, result.length, result.null_count)

    def scan(self, buffer, byte_offset, length, total, execution):
        result = c.c_void_p(5)
        status = self.lib.ma_cpu_exclusive_scan_u64(self.context, buffer, byte_offset, length, total, execution,
                                                    c.byref(result))
        if status:
            self.assertEqual(result.value, 5)
            return status, None
        self.handles.append(result.value)
        return status, self.raw(result.value)

    def sort(self, keys, values, bits, execution):
        result = SortPairsResult(c.c_void_p(1), c.c_void_p(2), 3)
        status = self.lib.ma_cpu_sort_pairs(self.context, c.byref(keys), c.byref(values) if values else None,
                                            bits, execution, c.byref(result))
        if status:
            self.assertEqual((result.keys, result.values, result.length), (1, 2, 3))
            return status, None
        self.handles.extend((result.keys, result.values))
        return status, (self.raw(result.keys), self.raw(result.values), result.length)

    def invert(self, permutation, execution):
        result = c.c_void_p(5)
        status = self.lib.ma_cpu_invert_permutation(self.context, c.byref(permutation), execution, c.byref(result))
        if status:
            self.assertEqual(result.value, 5)
            return status, None
        self.handles.append(result.value)
        return status, self.raw(result.value)

    def test_scan_matches_numpy_across_tiles_and_rejects_overflow(self):
        self.require_gpu()
        rng = np.random.default_rng(3)
        for n in (1, 5, 1023, 1024, 1025, 262145, 700001):
            values = rng.integers(0, 1 << 40, n, dtype=np.uint64)
            buffer = self.owned(b"pad-pad!" + values.tobytes())
            expected = np.concatenate(([0], np.cumsum(values, dtype=np.uint64)))
            for total in (0, 1):
                _, output = self.both(lambda mode: self.scan(buffer, 8, n, total, mode))
                np.testing.assert_array_equal(np.frombuffer(output, np.uint64), expected[:n + total])
        for values in ([(1 << 64) - 1, 1], [1 << 63] * 3, [1 << 63] + [0] * 5000 + [1 << 63]):
            buffer = self.owned(np.array(values, dtype=np.uint64).tobytes())
            status, _ = self.both(lambda mode: self.scan(buffer, 0, len(values), 1, mode))
            self.assertEqual((status, self.last), (EOVERFLOW, "uint64 scan total overflow"))

    def test_take_matches_pyarrow_with_nulls_offsets_and_wide_values(self):
        self.require_gpu()
        rng = random.Random(1021)
        types = [(1, pa.int8()), (2, pa.int16()), (4, pa.float32()), (8, pa.float64()), (16, pa.binary(16))]
        for width, dtype in types:
            for n, m in ((1, 1), (37, 300), (5000, 40000)):
                payload = rng.randbytes(n * width)
                valid = [rng.random() > .25 for _ in range(n)]
                indices = [rng.randrange(n) if rng.random() > .2 else None for _ in range(m)]
                shift, index_shift = rng.randrange(8), rng.randrange(8)
                bits = np.packbits([True] * shift + valid, bitorder="little").tobytes()
                index_bits = np.packbits([True] * index_shift + [v is not None for v in indices],
                                         bitorder="little").tobytes()
                # Null index payloads are arbitrary: the GPU must not dereference them either.
                index_payload = np.array([-(1 << 63) if v is None else v for v in indices], dtype="<i8")
                source = self.view(bytes(width) + payload, width, n, bits, width, shift)
                index = self.view(bytes(8) + index_payload.tobytes(), 8, m, index_bits, 8, index_shift)
                _, (values, bitmap, length, nulls) = self.both(lambda mode: self.take(source, index, mode))
                actual = pa.Array.from_buffers(dtype, m, [bitmap and pa.py_buffer(bitmap), pa.py_buffer(values)])
                unshifted = np.packbits(valid, bitorder="little").tobytes()
                base = pa.Array.from_buffers(dtype, n, [pa.py_buffer(unshifted), pa.py_buffer(payload)])
                expected = pc.take(base, pa.array(indices, pa.int64()))
                # Random payloads include NaNs: compare float bit patterns exactly.
                bits_type = {pa.float32(): pa.int32(), pa.float64(): pa.int64()}.get(dtype)
                if bits_type:
                    actual, expected = actual.view(bits_type), expected.view(bits_type)
                self.assertTrue(actual.equals(expected), (width, n, m))
                self.assertEqual((length, nulls), (m, expected.null_count))
        status, _ = self.both(lambda mode: self.take(self.view(bytes(16), 8, 2), self.view(
            np.array([0, 2], dtype="<i8").tobytes(), 8, 2), mode))
        self.assertEqual((status, self.last), (EINVAL, "take index is negative or outside the logical source range"))

    def test_sort_pairs_is_numpy_stable_argsort(self):
        self.require_gpu()
        rng = np.random.default_rng(11)
        for dtype, bits in ((np.uint32, 32), (np.uint32, 12), (np.uint64, 64), (np.uint64, 40)):
            for n in (1, 257, 4097, 300000):
                keys = rng.integers(0, 1 << bits, n, dtype=np.uint64).astype(dtype)
                if n > 1:
                    keys[rng.integers(0, n, n // 3)] = keys[0]  # many ties
                order = np.argsort(keys, kind="stable")
                key_view = self.view(keys.tobytes(), keys.itemsize, n)
                _, (sorted_keys, positions, length) = self.both(lambda mode: self.sort(key_view, None, bits, mode))
                np.testing.assert_array_equal(np.frombuffer(sorted_keys, dtype), keys[order])
                np.testing.assert_array_equal(np.frombuffer(positions, np.uint64), order)
                payload = rng.integers(0, 1 << 16, n, dtype=np.uint16)
                value_view = self.view(payload.tobytes(), 2, n)
                _, (_, moved, _) = self.both(lambda mode: self.sort(key_view, value_view, bits, mode))
                np.testing.assert_array_equal(np.frombuffer(moved, np.uint16), payload[order])
        keys = np.array([1, 2, 1 << 12, 3], dtype=np.uint64)
        status, _ = self.both(lambda mode: self.sort(self.view(keys.tobytes(), 8, 4), None, 12, mode))
        self.assertEqual((status, self.last), (EINVAL, "sort key has bits above key_bits"))

    def test_invert_permutation_matches_numpy_and_cpu_errors(self):
        self.require_gpu()
        rng = np.random.default_rng(5)
        for dtype in (np.uint32, np.uint64):
            for n in (1, 33, 100000):
                permutation = rng.permutation(n).astype(dtype)
                expected = np.empty(n, dtype)
                expected[permutation] = np.arange(n, dtype=dtype)
                view = self.view(permutation.tobytes(), permutation.itemsize, n)
                _, inverse = self.both(lambda mode: self.invert(view, mode))
                np.testing.assert_array_equal(np.frombuffer(inverse, dtype), expected)
            # Both errors present: the message names whichever comes first in row order.
            for values, message in (([1, 1, 7], "permutation repeats an entry"),
                                    ([1, 7, 1], "permutation entry is outside its length")):
                view = self.view(np.array(values, dtype).tobytes(), np.dtype(dtype).itemsize, 3)
                status, _ = self.both(lambda mode: self.invert(view, mode))
                self.assertEqual((status, self.last), (EINVAL, message))

    def test_warm_gpu_calls_reuse_cached_buffers(self):
        self.require_gpu()
        rng = np.random.default_rng(13)
        keys = self.view(rng.integers(0, 1 << 63, 200000, dtype=np.uint64).tobytes(), 8, 200000)
        indices = self.view(rng.integers(0, 200000, 200000, dtype=np.int64).tobytes(), 8, 200000)
        calls = (lambda: self.sort(keys, None, 63, GPU), lambda: self.take(keys, indices, GPU))
        for call in calls:
            first = call()
            self.release_outputs(2)
            warm = self.counters()
            self.assertEqual(call(), first)
            after = self.counters()
            # Outputs and scratch released after the first call serve the second.
            self.assertEqual(after.native_allocations, warm.native_allocations)
            self.assertGreater(after.cached_reuses, warm.cached_reuses)
        memory = MemoryInfo(c.sizeof(MemoryInfo), 1)
        self.release_outputs(2)
        self.assertEqual(self.lib.ma_context_memory_info(self.context, c.byref(memory)), 0)
        self.assertGreater(memory.cached, 0)
        self.assertEqual(memory.total, memory.owned + memory.cached)
        self.assertEqual(self.lib.ma_context_trim(self.context), 0)
        self.assertEqual(self.lib.ma_context_memory_info(self.context, c.byref(memory)), 0)
        self.assertEqual((memory.cached, memory.total), (0, memory.owned))

    def test_auto_sort_switches_to_gpu_at_documented_threshold(self):
        # docs/s1/gpu-execution.md, "AUTO routing": a raw key/value sort with one-byte keys
        # runs on the CPU below 262,144 rows and on the GPU from 262,144 rows.
        self.require_gpu()
        for rows, gpu_operations in ((262_143, 0), (262_144, 1)):
            with self.subTest(rows=rows):
                expected = np.arange(rows, dtype=np.uint64) * 7 % 4
                keys = self.view(expected.tobytes(), 8, rows)
                before = self.counters()
                status, result = self.sort(keys, None, 2, AUTO)
                self.assertEqual(status, 0)
                self.assertEqual(self.counters().gpu_operations - before.gpu_operations, gpu_operations)
                np.testing.assert_array_equal(np.frombuffer(result[0], np.uint64), np.sort(expected, kind="stable"))
                self.release_outputs(0)

    def test_auto_stays_on_cpu(self):
        self.require_gpu()
        before = self.counters()
        keys = self.view(np.array([3, 1, 2], dtype=np.uint64).tobytes(), 8, 3)
        self.assertEqual(self.sort(keys, None, 2, AUTO)[0], 0)
        self.assertEqual(self.invert(self.view(np.array([2, 0, 1], dtype=np.uint64).tobytes(), 8, 3), AUTO)[0], 0)
        after = self.counters()
        self.assertEqual((after.gpu_operations, after.gpu_command_buffers), (before.gpu_operations,
                                                                            before.gpu_command_buffers))
        self.assertEqual(self.sort(keys, None, 2, GPU)[0], 0)
        after = self.counters()
        self.assertEqual(after.gpu_operations, before.gpu_operations + 1)
        self.assertGreater(after.gpu_command_buffers, before.gpu_command_buffers)
        self.assertGreater(after.gpu_time_ns, before.gpu_time_ns)

    def test_forced_gpu_refusals(self):
        # CPU storage has no GPU route; a CPU-only core has none at all.
        context = self.create(CPU_STORAGE)
        try:
            self.context, saved = context, self.context
            message = ("GPU execution requires a Metal-storage context" if self.metal
                       else "GPU execution is disabled in this build")
            numbers = np.array([2, 0, 1], dtype=np.uint64).tobytes()
            calls = [
                lambda: self.scan(self.owned(numbers), 0, 3, 1, GPU),
                lambda: self.take(self.view(numbers, 8, 3), self.view(numbers, 8, 3), GPU),
                lambda: self.sort(self.view(numbers, 8, 3), None, 2, GPU),
                lambda: self.invert(self.view(numbers, 8, 3), GPU),
            ]
            for call in calls:
                self.assertEqual(call()[0], ENOTSUP)
                self.assertEqual(self.diagnostic(), message)
            self.assertEqual(self.counters().gpu_operations, 0)
        finally:
            self.context = saved
            for handle in self.handles:
                self.lib.ma_buffer_release(handle)
            self.handles = []
            self.lib.ma_context_release(context)


if __name__ == "__main__":
    unittest.main()
