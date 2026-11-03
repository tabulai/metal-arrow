"""Differential tests of the actual C ABI; no Python execution fallback.

Build .build/s1 or set MA_S1_LIBRARY to the native shared library. PyArrow is an
independent oracle/consumer here and is never linked into the implementation.
"""
import ctypes as c
import gc
import os
from pathlib import Path
import random
import sys
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = Path(os.environ.get("MA_S1_LIBRARY", ROOT / ".build/s1" /
               ("libmetalarrow.dylib" if sys.platform == "darwin" else "libmetalarrow.so")))


class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("storage_kind", c.c_uint32), ("flags", c.c_uint32),
                ("memory_limit_bytes", c.c_uint64), ("external", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class View(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("values", c.c_void_p), ("validity", c.c_void_p),
                ("values_offset", c.c_uint64), ("validity_bit_offset", c.c_uint64),
                ("length", c.c_uint64), ("byte_width", c.c_uint32),
                ("reserved", c.c_uint32)]


class Result(c.Structure):
    _fields_ = [("values", c.c_void_p), ("validity", c.c_void_p),
                ("length", c.c_uint64), ("null_count", c.c_uint64)]


class NativeCPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Missing core is a configuration failure, not a passing skipped suite.
        cls.lib = lib = c.CDLL(str(LIBRARY))
        lib.ma_context_create.argtypes = [c.POINTER(Options), c.POINTER(c.c_void_p)]
        lib.ma_context_release.argtypes = [c.c_void_p]
        lib.ma_buffer_copy_from_host.argtypes = [c.c_void_p, c.c_void_p, c.c_uint64,
                                                c.POINTER(c.c_void_p)]
        lib.ma_buffer_data.argtypes = [c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_uint64)]
        lib.ma_buffer_retain.argtypes = lib.ma_buffer_release.argtypes = [c.c_void_p]
        lib.ma_buffer_retain.restype = lib.ma_buffer_release.restype = None
        lib.ma_context_release.restype = None
        lib.ma_cpu_take.argtypes = [c.c_void_p, c.POINTER(View), c.POINTER(View), c.c_int,
                                   c.POINTER(Result)]
        lib.ma_cpu_exclusive_scan_u64.argtypes = [c.c_void_p, c.c_void_p, c.c_uint64,
                                                c.c_uint64, c.c_uint32, c.c_int,
                                                c.POINTER(c.c_void_p)]

    def setUp(self):
        options = Options(c.sizeof(Options), 1, 1, 0, 1 << 20, 0)
        self.context = c.c_void_p()
        self.assertEqual(self.lib.ma_context_create(c.byref(options), c.byref(self.context)), 0)
        self.handles = []

    def tearDown(self):
        for handle in self.handles:
            self.lib.ma_buffer_release(handle)
        self.lib.ma_context_release(self.context)

    def owned(self, payload):
        payload = bytes(payload)
        source = c.create_string_buffer(payload)
        handle = c.c_void_p()
        self.assertEqual(self.lib.ma_buffer_copy_from_host(
            self.context, source, len(payload), c.byref(handle)), 0)
        self.handles.append(handle.value)
        return handle.value

    def raw(self, handle):
        data, length = c.c_void_p(), c.c_uint64()
        self.assertEqual(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(length)), 0)
        return c.string_at(data, length.value)

    def view(self, payload, width, length, validity=None, byte_offset=0, bit_offset=0):
        values = self.owned(payload)
        bitmap = None if validity is None else self.owned(validity)
        return View(c.sizeof(View), 1, values, bitmap, byte_offset, bit_offset, length, width, 0)

    def test_take_matches_pyarrow_for_sliced_null_bitmaps_and_duplicate_indices(self):
        rng = random.Random(92187)
        # Bit offsets deliberately cross bytes, and values start unaligned.
        for width, dtype in [(1, pa.int8()), (2, pa.int16()), (4, pa.int32()), (8, pa.int64())]:
            for iteration in range(12):
                n, m = rng.randrange(1, 34), rng.randrange(0, 43)
                numbers = [rng.randrange(-100, 101) for _ in range(n)]
                valid = [rng.random() > .3 for _ in range(n)]
                indices = [rng.randrange(n) if rng.random() > .3 else None for _ in range(m)]
                shift = iteration % 11
                source_bits = np.packbits([False] * shift + valid, bitorder="little").tobytes()
                source_data = b"x" + np.array(numbers, dtype=f"<i{width}").tobytes()
                source = self.view(source_data, width, n, source_bits, 1, shift)
                index_bits = np.packbits([True] * 5 + [v is not None for v in indices],
                                        bitorder="little").tobytes()
                # Invalid payloads in null index slots must never be dereferenced.
                index_data = b"xyz" + np.array([v if v is not None else -(1 << 63)
                                                for v in indices], dtype="<i8").tobytes()
                index = self.view(index_data, 8, m, index_bits, 3, 5)
                result = Result()
                self.assertEqual(self.lib.ma_cpu_take(self.context, c.byref(source), c.byref(index),
                                                     1, c.byref(result)), 0)
                self.handles.extend(h for h in (result.values, result.validity) if h)
                values = pa.py_buffer(self.raw(result.values))
                bitmap = pa.py_buffer(self.raw(result.validity)) if result.validity else None
                actual = pa.Array.from_buffers(dtype, m, [bitmap, values])
                expected = pc.take(pa.array([v if ok else None for v, ok in zip(numbers, valid)],
                                             type=dtype), pa.array(indices, type=pa.int64()))
                self.assertTrue(actual.equals(expected), (width, iteration, actual, expected))
                self.assertEqual(result.null_count, expected.null_count)
                if result.validity and m % 8:
                    self.assertEqual(self.raw(result.validity)[-1] >> (m % 8), 0)

    def test_take_preserves_float64_payload_bits_and_signed_zero(self):
        bits = np.array([0x7ff8000000000042, 0x8000000000000000, 1,
                         0xfff0000000000000, 0x3ff0000000000000], dtype="<u8")
        indices = np.array([4, 0, 2, 1, 3, 0], dtype="<i8")
        source = self.view(bits.tobytes(), 8, len(bits))
        index = self.view(indices.tobytes(), 8, len(indices))
        result = Result()
        self.assertEqual(self.lib.ma_cpu_take(self.context, c.byref(source), c.byref(index),
                                             3, c.byref(result)), 0)
        self.handles.append(result.values)
        self.assertFalse(result.validity)
        self.assertEqual(self.raw(result.values), bits[indices].tobytes())

    def test_scan_matches_exact_integer_oracle_and_empty_terminal(self):
        rng = random.Random(417)
        for n in (0, 1, 7, 63, 129):
            values = [rng.randrange(100000) for _ in range(n)]
            input_buffer = self.owned(b"z" + np.array(values, dtype="<u8").tobytes())
            prefixes = [0]
            for value in values:
                prefixes.append(prefixes[-1] + value)
            for terminal in (0, 1):
                result = c.c_void_p()
                self.assertEqual(self.lib.ma_cpu_exclusive_scan_u64(
                    self.context, input_buffer, 1, n, terminal, 1, c.byref(result)), 0)
                self.handles.append(result.value)
                expected = prefixes if terminal else prefixes[:-1]
                self.assertEqual(np.frombuffer(self.raw(result), dtype="<u8").tolist(), expected)

    def test_overflow_and_forced_gpu_leave_result_unchanged(self):
        values = self.owned(np.array([(1 << 64) - 1, 1], dtype="<u8").tobytes())
        for terminal in (0, 1):
            result = c.c_void_p(0x1234)
            self.assertEqual(self.lib.ma_cpu_exclusive_scan_u64(
                self.context, values, 0, 2, terminal, 1, c.byref(result)), 3)
            self.assertEqual(result.value, 0x1234)
        result = c.c_void_p(0x5678)
        self.assertEqual(self.lib.ma_cpu_exclusive_scan_u64(
            self.context, values, 0, 2, 1, 2, c.byref(result)), 2)
        self.assertEqual(result.value, 0x5678)

    def test_arrow_consumer_outlives_original_handle_and_context(self):
        lib = self.lib
        handle = self.owned(np.array([8, 13, 21], dtype="<i8").tobytes())
        address, length = c.c_void_p(), c.c_uint64()
        self.assertEqual(lib.ma_buffer_data(handle, c.byref(address), c.byref(length)), 0)

        class NativeOwner:
            def __init__(self):
                lib.ma_buffer_retain(handle)
            def __del__(self):
                lib.ma_buffer_release(handle)

        buffer = pa.foreign_buffer(address.value, length.value, base=NativeOwner())
        array = pa.Array.from_buffers(pa.int64(), 3, [None, buffer]).slice(1)
        lib.ma_buffer_release(handle)
        self.handles.remove(handle)
        lib.ma_context_release(self.context)
        self.context = None
        del buffer
        gc.collect()
        self.assertEqual(array.to_pylist(), [13, 21])
        del array
        gc.collect()


if __name__ == "__main__":
    unittest.main()
