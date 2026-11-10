"""Construction and segment primitives (ADR 0006) through the C ABI, against
NumPy references.

Build .build/s1 with MA_ENABLE_METAL=ON or set MA_S1_LIBRARY. Every call runs
on the native CPU route and, with a Metal core, forced on the GPU: statuses,
diagnostics and bytes must match, the execution counters must show which route
ran, and no storage may leak. Contexts poison storage that routes promise to
overwrite, so a byte a route never writes shows up as a difference. A core
built without Metal must refuse forced GPU with MA_ENOTSUP.
"""
import ctypes as c
from fractions import Fraction
import math
import struct
import unittest

import numpy as np

from test_native_cpu import LIBRARY, Options, Result, View
from test_native_gpu import ExecutionInfo, MemoryInfo

CPU, GPU, AUTO = 1, 2, 3
EINVAL, ENOTSUP, EOVERFLOW = 1, 2, 3
CPU_STORAGE, METAL_STORAGE = 1, 2
POISON_UNWRITTEN = 1
ASCENDING, DESCENDING = 0, 1
SUM, MIN, MAX = 0, 1, 2
INT32, INT64, UINT32, UINT64, FLOAT32, FLOAT64 = 1, 2, 3, 4, 5, 6
DTYPES = {INT32: np.int32, INT64: np.int64, UINT32: np.uint32, UINT64: np.uint64,
          FLOAT32: np.float32, FLOAT64: np.float64}
UNSIGNED = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


class CooResult(c.Structure):
    _fields_ = [("rows", c.c_void_p), ("columns", c.c_void_p), ("values", c.c_void_p), ("ids", c.c_void_p),
                ("entries", c.c_uint64)]


class CsrOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("num_rows", c.c_uint64),
                ("num_columns", c.c_uint64), ("offset_width", c.c_uint32), ("position_width", c.c_uint32),
                ("flags", c.c_uint32), ("reserved0", c.c_uint32), ("reserved", c.c_uint64 * 2)]


class CsrResult(c.Structure):
    _fields_ = [("offsets", c.c_void_p), ("columns", c.c_void_p), ("values", c.c_void_p),
                ("positions", c.c_void_p), ("entries", c.c_uint64)]


class SegmentOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("op", c.c_uint32),
                ("value_type", c.c_uint32), ("min_count", c.c_uint64), ("flags", c.c_uint32),
                ("reserved0", c.c_uint32), ("reserved", c.c_uint64 * 2)]


def csr_options(rows, columns, offset_width=4, position_width=4):
    return CsrOptions(c.sizeof(CsrOptions), 1, rows, columns, offset_width, position_width)


def segment_options(op, value_type, min_count=0):
    return SegmentOptions(c.sizeof(SegmentOptions), 1, op, value_type, min_count)


def as_bytes(array):
    return np.ascontiguousarray(array).tobytes()


# ---- references --------------------------------------------------------------

def symmetrize_reference(rows, columns, values):
    rows, columns = np.asarray(rows), np.asarray(columns)
    copies = np.where(rows == columns, 1, 2)
    ids = np.repeat(np.arange(len(rows), dtype=np.uint64), copies)
    second = np.zeros(len(ids), bool)
    second[1:] = ids[1:] == ids[:-1]
    out_rows = np.where(second, columns[ids], rows[ids]).astype(rows.dtype)
    out_columns = np.where(second, rows[ids], columns[ids]).astype(rows.dtype)
    out_values = None if values is None else np.asarray(values)[ids]
    return out_rows, out_columns, out_values, ids


def csr_reference(rows, columns, values, num_rows):
    order = np.argsort(np.asarray(rows, np.uint64), kind="stable")
    counts = np.bincount(np.asarray(rows, np.int64), minlength=num_rows) if len(rows) else np.zeros(num_rows, int)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.uint64)
    return offsets, np.asarray(columns)[order], None if values is None else np.asarray(values)[order], order


def tree_sum(values, valid, dtype):
    """ADR 0006's positional tree, level by level: blocks of 64 positions,
    each -0.0 plus its valid values left to right; node j = node 2j + node
    2j+1; an odd last node carried up."""
    nodes = []
    for start in range(0, len(values), 64):
        partial = dtype(-0.0)
        for value, keep in zip(values[start:start + 64], valid[start:start + 64]):
            if keep:
                with np.errstate(invalid="ignore", over="ignore"):  # inf - inf and overflow are expected
                    partial = dtype(partial + value)
        nodes.append(partial)
    while len(nodes) > 1:
        with np.errstate(invalid="ignore", over="ignore"):
            nodes = [dtype(nodes[2 * j] + nodes[2 * j + 1]) for j in range(len(nodes) // 2)] + \
                    ([nodes[-1]] if len(nodes) % 2 else [])
    return nodes[0]


def segment_reference(offsets, values, valid, op, value_type, min_count):
    """Returns (payload bytes, validity list, overflow)."""
    dtype = DTYPES[value_type]
    floating = value_type in (FLOAT32, FLOAT64)
    result_dtype = dtype if op != SUM or floating else (np.int64 if value_type in (INT32, INT64) else np.uint64)
    out, keep = [], []
    for begin, end in zip(offsets[:-1], offsets[1:]):
        chosen = [values[i] for i in range(begin, end) if valid[i]]
        null = (op != SUM and not chosen) or len(chosen) < min_count
        keep.append(not null)
        if null or not chosen:
            out.append(result_dtype(0))
        elif floating:
            total = tree_sum(values[begin:end], valid[begin:end], dtype)
            if np.isnan(total):
                total = np.frombuffer(b"\x00\x00\xc0\x7f" if dtype is np.float32 else
                                      b"\x00" * 6 + b"\xf8\x7f", dtype)[0]
            out.append(total)
        elif op == SUM:
            exact = sum(int(v) for v in chosen)
            info = np.iinfo(result_dtype)
            if not info.min <= exact <= info.max:
                return None, None, True
            out.append(result_dtype(exact))
        else:
            out.append((min if op == MIN else max)(chosen))
    payload = np.array(out, dtype=result_dtype).tobytes() if out else b""
    return payload, keep, False


class ConstructionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = lib = c.CDLL(str(LIBRARY))
        p, v = c.POINTER, c.c_void_p
        signatures = {
            "ma_context_create": [p(Options), p(v)],
            "ma_context_execution_info": [v, p(ExecutionInfo)],
            "ma_context_memory_info": [v, p(MemoryInfo)],
            "ma_context_error_copy": [v, c.c_char_p, c.c_uint64],
            "ma_buffer_copy_from_host": [v, v, c.c_uint64, p(v)],
            "ma_buffer_zeros": [v, c.c_uint64, p(v)],
            "ma_buffer_data": [v, p(v), p(c.c_uint64)],
            "ma_cpu_histogram": [v, p(View), c.c_uint64, c.c_uint32, c.c_int, p(v)],
            "ma_cpu_sort_positions": [v, p(View), c.c_uint32, c.c_uint32, c.c_uint32, c.c_int, p(v)],
            "ma_cpu_gather": [v, p(View), p(View), c.c_int, p(v)],
            "ma_cpu_symmetrize_coo": [v, p(View), p(View), p(View), c.c_uint64, c.c_uint64, c.c_uint32, c.c_int,
                                      p(CooResult)],
            "ma_cpu_coo_to_csr": [v, p(View), p(View), p(View), p(CsrOptions), c.c_int, p(CsrResult)],
            "ma_cpu_segment_boundaries": [v, p(View), c.c_int, p(v)],
            "ma_cpu_segment_reduce": [v, p(View), p(View), p(SegmentOptions), c.c_int, p(Result)],
        }
        for name, arguments in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        for name in ("ma_context_release", "ma_buffer_release"):
            function = getattr(lib, name)
            function.argtypes, function.restype = [v], None
        context, probe = cls.create(METAL_STORAGE), c.c_void_p()
        cls.metal = lib.ma_buffer_zeros(context, 8, c.byref(probe)) == 0
        lib.ma_buffer_release(probe.value)
        lib.ma_context_release(context)

    @classmethod
    def create(cls, storage, limit=4 << 30):
        options = Options(c.sizeof(Options), 1, storage, POISON_UNWRITTEN, limit, 0)
        handle = c.c_void_p()
        assert cls.lib.ma_context_create(c.byref(options), c.byref(handle)) == 0
        return handle.value

    def setUp(self):
        self.context = self.create(METAL_STORAGE if self.metal else CPU_STORAGE)
        self.handles = []
        self.comparisons = 0

    def tearDown(self):
        for handle in self.handles:
            self.lib.ma_buffer_release(handle)
        self.lib.ma_context_release(self.context)

    # ---- plumbing ------------------------------------------------------------

    def owned(self, payload):
        payload = bytes(payload)
        handle = c.c_void_p()
        self.assertEqual(self.lib.ma_buffer_copy_from_host(
            self.context, c.create_string_buffer(payload), len(payload), c.byref(handle)), 0)
        self.handles.append(handle.value)
        return handle.value

    def view(self, array, width=None, validity=None, front=None, length=None, bit_offset=0):
        """A view of array's bytes after `front` filler elements (default one),
        so routes must honour values_offset; validity starts at bit_offset."""
        raw = as_bytes(array) if not isinstance(array, (bytes, bytearray)) else bytes(array)
        width = width or np.asarray(array).dtype.itemsize
        count = len(raw) // width if length is None else length
        front = 1 if front is None else front
        values = self.owned(b"\xa5" * (front * width) + raw)
        bitmap = None if validity is None else self.owned(validity)
        return View(c.sizeof(View), 1, values, bitmap, front * width, bit_offset, count, width, 0)

    def take_bytes(self, handle):
        """Reads an output's bytes and releases it."""
        if not handle:
            return None
        data, length = c.c_void_p(), c.c_uint64()
        self.assertEqual(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(length)), 0)
        result = c.string_at(data, length.value)
        self.lib.ma_buffer_release(handle)
        return result

    def diagnostic(self):
        text = c.create_string_buffer(512)
        self.assertEqual(self.lib.ma_context_error_copy(self.context, text, len(text)), 0)
        return text.value.decode()

    def counters(self):
        info = ExecutionInfo(c.sizeof(ExecutionInfo), 1)
        self.assertEqual(self.lib.ma_context_execution_info(self.context, c.byref(info)), 0)
        return info

    def memory(self):
        info = MemoryInfo(c.sizeof(MemoryInfo), 1)
        self.assertEqual(self.lib.ma_context_memory_info(self.context, c.byref(info)), 0)
        return info

    def both(self, call):
        """Runs call(mode) -> (status, payload) on the CPU, under AUTO, then
        forced on the GPU with a Metal core: identical statuses, diagnostics
        and payloads, GPU counters moved only by a successful GPU route, and
        no leaks. Returns (status, diagnostic, payload)."""
        baseline = self.memory()
        before = self.counters().gpu_operations
        cpu = call(CPU)
        cpu_message = self.diagnostic() if cpu[0] else ""
        self.assertEqual(self.counters().gpu_operations, before)
        auto = call(AUTO)
        auto_message = self.diagnostic() if auto[0] else ""
        self.assertEqual((auto[0], auto_message, auto[1]), (cpu[0], cpu_message, cpu[1]))
        after_auto = self.counters().gpu_operations
        if not self.metal or auto[0] != 0:
            self.assertEqual(after_auto, before)
        else:
            self.assertIn(after_auto - before, (0, 1))
        if self.metal:
            gpu = call(GPU)
            gpu_message = self.diagnostic() if gpu[0] else ""
            self.assertEqual((gpu[0], gpu_message), (cpu[0], cpu_message))
            self.assertEqual(gpu[1], cpu[1])
            self.assertEqual(self.counters().gpu_operations, after_auto + (gpu[0] == 0))
        end = self.memory()
        self.assertEqual((end.owned, end.reserved, end.allocation_count),
                         (baseline.owned, 0, baseline.allocation_count))
        self.comparisons += 1
        return cpu[0], cpu_message, cpu[1]

    def expect(self, call, status, message):
        result = self.both(call)
        self.assertEqual(result[:2], (status, message))
        return result

    # ---- calls ---------------------------------------------------------------

    def histogram(self, keys, bins, count_width, mode):
        out = c.c_void_p(7)
        status = self.lib.ma_cpu_histogram(self.context, c.byref(keys), bins, count_width, mode, c.byref(out))
        if status:
            self.assertEqual(out.value, 7)
            return status, None
        return status, self.take_bytes(out.value)

    def positions(self, keys, bits, order, width, mode):
        out = c.c_void_p(7)
        status = self.lib.ma_cpu_sort_positions(self.context, c.byref(keys), bits, order, width, mode, c.byref(out))
        if status:
            self.assertEqual(out.value, 7)
            return status, None
        return status, self.take_bytes(out.value)

    def gather(self, values, indices, mode):
        out = c.c_void_p(7)
        status = self.lib.ma_cpu_gather(self.context, c.byref(values), c.byref(indices), mode, c.byref(out))
        if status:
            self.assertEqual(out.value, 7)
            return status, None
        return status, self.take_bytes(out.value)

    def symmetrize(self, rows, columns, values, vertices, limit, id_width, mode):
        out = CooResult(1, 2, 3, 4, 5)
        status = self.lib.ma_cpu_symmetrize_coo(self.context, c.byref(rows), c.byref(columns),
                                                c.byref(values) if values else None, vertices, limit, id_width,
                                                mode, c.byref(out))
        if status:
            self.assertEqual((out.rows, out.columns, out.values, out.ids, out.entries), (1, 2, 3, 4, 5))
            return status, None
        self.assertEqual(out.values is None, values is None)
        return status, (self.take_bytes(out.rows), self.take_bytes(out.columns), self.take_bytes(out.values),
                        self.take_bytes(out.ids), out.entries)

    def csr(self, rows, columns, values, options, mode):
        out = CsrResult(1, 2, 3, 4, 5)
        status = self.lib.ma_cpu_coo_to_csr(self.context, c.byref(rows), c.byref(columns),
                                            c.byref(values) if values else None,
                                            c.byref(options) if options else None, mode, c.byref(out))
        if status:
            self.assertEqual((out.offsets, out.columns, out.values, out.positions, out.entries), (1, 2, 3, 4, 5))
            return status, None
        self.assertEqual(out.values is None, values is None)
        self.assertEqual(out.positions is None, options.position_width == 0)
        return status, (self.take_bytes(out.offsets), self.take_bytes(out.columns), self.take_bytes(out.values),
                        self.take_bytes(out.positions), out.entries)

    def boundaries(self, keys, mode):
        out = c.c_void_p(7)
        status = self.lib.ma_cpu_segment_boundaries(self.context, c.byref(keys), mode, c.byref(out))
        if status:
            self.assertEqual(out.value, 7)
            return status, None
        return status, self.take_bytes(out.value)

    def reduce(self, offsets, values, options, mode):
        out = Result(1, 2, 3, 4)
        status = self.lib.ma_cpu_segment_reduce(self.context, c.byref(offsets), c.byref(values),
                                                c.byref(options) if options else None, mode, c.byref(out))
        if status:
            self.assertEqual((out.values, out.validity, out.length, out.null_count), (1, 2, 3, 4))
            return status, None
        self.assertEqual(out.validity is None, out.null_count == 0)
        return status, (self.take_bytes(out.values), self.take_bytes(out.validity), out.length, out.null_count)

    # ---- histogram -----------------------------------------------------------

    def test_histogram_matches_bincount_across_tiles_and_hubs(self):
        rng = np.random.default_rng(1)
        for n in (0, 1, 31, 32, 255, 256, 257, 4097, 65537, 300001):
            for width in (4, 8):
                for pattern in ("uniform", "hub", "single"):
                    bins = int(rng.integers(1, 3000)) if pattern != "single" else 1
                    keys = rng.integers(0, bins, n, dtype=np.uint64)
                    if pattern == "hub":
                        keys[rng.random(n) < 0.9] = bins - 1
                    keys = keys.astype(UNSIGNED[width])
                    expected = np.bincount(keys.astype(np.int64), minlength=bins)
                    for count_width in (4, 8):
                        view = self.view(keys)
                        _, _, payload = self.expect(lambda mode: self.histogram(view, bins, count_width, mode), 0, "")
                        np.testing.assert_array_equal(np.frombuffer(payload, UNSIGNED[count_width]), expected)

    def test_histogram_star_graph_hub(self):
        keys = np.zeros(1 << 21, np.uint32)
        keys[::1000] = 7
        view = self.view(keys)
        _, _, payload = self.expect(lambda mode: self.histogram(view, 8, 8, mode), 0, "")
        np.testing.assert_array_equal(np.frombuffer(payload, np.uint64), np.bincount(keys, minlength=8))

    def test_histogram_rejections(self):
        keys = self.view(np.array([0, 5, 2], np.uint32))
        message = "histogram key is outside the bin count"
        self.expect(lambda mode: self.histogram(keys, 5, 4, mode), EINVAL, message)
        self.expect(lambda mode: self.histogram(keys, 0, 4, mode), EINVAL, message)
        empty = self.view(np.array([], np.uint64))
        _, _, payload = self.expect(lambda mode: self.histogram(empty, 0, 8, mode), 0, "")
        self.assertEqual(payload, b"")
        _, _, payload = self.expect(lambda mode: self.histogram(empty, 3, 8, mode), 0, "")
        self.assertEqual(payload, bytes(24))
        self.expect(lambda mode: self.histogram(keys, 6, 2, mode), EINVAL, "histogram count width must be 4 or 8")
        narrow = self.view(np.array([1], np.uint16))
        self.expect(lambda mode: self.histogram(narrow, 6, 4, mode), EINVAL,
                    "histogram keys require unsigned 4- or 8-byte storage")
        nullable = self.view(np.array([1], np.uint32), validity=b"\x01")
        self.expect(lambda mode: self.histogram(nullable, 6, 4, mode), EINVAL, "histogram keys cannot have validity")
        self.expect(lambda mode: self.histogram(keys, 1 << 62, 8, mode), EOVERFLOW, "histogram output size overflow")
        self.expect(lambda mode: self.histogram(keys, 6, 4, 7), EINVAL, "invalid execution mode")

    # ---- sort positions --------------------------------------------------------

    def test_sort_positions_are_stable_both_ways(self):
        rng = np.random.default_rng(2)
        for n in (0, 1, 2, 255, 4096, 4097, 70001):
            for width, bits in ((4, 1), (4, 12), (4, 32), (8, 33), (8, 64)):
                for distinct in (1, 3, 1 << 20):
                    keys = (rng.integers(0, distinct, n, dtype=np.uint64) *
                            np.uint64(0x9E3779B97F4A7C15) % np.uint64(1 << min(bits, 63))).astype(UNSIGNED[width])
                    if bits == 64 and n:
                        keys[::7] = np.uint64((1 << 64) - 1)
                    mask = np.uint64((1 << bits) - 1)
                    view = self.view(keys)
                    for order in (ASCENDING, DESCENDING):
                        ranked = keys.astype(np.uint64) if order == ASCENDING else mask - keys.astype(np.uint64)
                        expected = np.argsort(ranked, kind="stable")
                        for position_width in (4, 8):
                            _, _, payload = self.expect(
                                lambda mode: self.positions(view, bits, order, position_width, mode), 0, "")
                            np.testing.assert_array_equal(np.frombuffer(payload, UNSIGNED[position_width]), expected)

    def test_sort_positions_descending_degree_order(self):
        degrees = np.array([3, 0, 3, 1, 0, 7, 1, 3], np.uint32)
        view = self.view(degrees)
        _, _, payload = self.expect(lambda mode: self.positions(view, 32, DESCENDING, 4, mode), 0, "")
        self.assertEqual(list(np.frombuffer(payload, np.uint32)),
                         sorted(range(8), key=lambda vertex: -int(degrees[vertex])))

    def test_sort_positions_rejections(self):
        keys = self.view(np.array([1, 9, 2], np.uint32))
        self.expect(lambda mode: self.positions(keys, 3, ASCENDING, 4, mode), EINVAL,
                    "sort key has bits above key_bits")
        self.expect(lambda mode: self.positions(keys, 3, DESCENDING, 4, mode), EINVAL,
                    "sort key has bits above key_bits")
        self.expect(lambda mode: self.positions(keys, 0, ASCENDING, 4, mode), EINVAL,
                    "invalid significant key bit count")
        self.expect(lambda mode: self.positions(keys, 33, ASCENDING, 4, mode), EINVAL,
                    "invalid significant key bit count")
        self.expect(lambda mode: self.positions(keys, 8, 2, 4, mode), EINVAL, "invalid sort order")
        self.expect(lambda mode: self.positions(keys, 8, ASCENDING, 2, mode), EINVAL,
                    "sort position width must be 4 or 8")
        narrow = self.view(np.array([1], np.uint8))
        self.expect(lambda mode: self.positions(narrow, 8, ASCENDING, 4, mode), EINVAL,
                    "sort keys require unsigned 4- or 8-byte storage")
        nullable = self.view(np.array([1, 2], np.uint32), validity=b"\x03")
        self.expect(lambda mode: self.positions(nullable, 8, ASCENDING, 4, mode), EINVAL,
                    "raw sort keys cannot have validity")

    # ---- gather ----------------------------------------------------------------

    def test_gather_moves_exact_bytes(self):
        rng = np.random.default_rng(3)
        for width in (1, 2, 4, 8, 16):
            for index_width in (4, 8):
                for n in (0, 1, 300, 4097, 100003):
                    source_rows = 1 + int(rng.integers(0, 5000))
                    values = rng.integers(0, 256, source_rows * width, dtype=np.uint8).tobytes()
                    indices = rng.integers(0, source_rows, n, dtype=np.uint64).astype(UNSIGNED[index_width])
                    value_view = self.view(values, width, front=1)
                    index_view = self.view(indices)
                    _, _, payload = self.expect(lambda mode: self.gather(value_view, index_view, mode), 0, "")
                    rows = np.frombuffer(values, np.uint8).reshape(source_rows, width)
                    self.assertEqual(payload, rows[indices.astype(np.int64)].tobytes())

    def test_gather_rejections(self):
        values = self.view(np.arange(5, dtype=np.uint32))
        outside, first, none = (self.view(np.array(rows, np.uint64)) for rows in ([0, 5], [0], []))
        self.expect(lambda mode: self.gather(values, outside, mode), EINVAL, "gather index is outside the source range")
        empty = self.view(np.array([], np.uint32), front=0)
        self.expect(lambda mode: self.gather(empty, first, mode), EINVAL, "gather index is outside the source range")
        _, _, payload = self.expect(lambda mode: self.gather(empty, none, mode), 0, "")
        self.assertEqual(payload, b"")
        narrow = self.view(np.array([0], np.int16))
        self.expect(lambda mode: self.gather(values, narrow, mode), EINVAL,
                    "gather indices require unsigned 4- or 8-byte storage")
        nullable = self.view(np.arange(5, dtype=np.uint32), validity=b"\x1f")
        self.expect(lambda mode: self.gather(nullable, first, mode), EINVAL, "gather values cannot have validity")
        masked = self.view(np.array([0], np.uint32), validity=b"\x01")
        self.expect(lambda mode: self.gather(values, masked, mode), EINVAL, "gather indices cannot have validity")

    # ---- symmetrize ------------------------------------------------------------

    def test_symmetrize_matches_reference(self):
        rng = np.random.default_rng(4)
        for n in (0, 1, 255, 256, 257, 5000, 65537):
            for width in (4, 8):
                vertices = int(rng.integers(1, 50))
                rows = rng.integers(0, vertices, n, dtype=np.uint64).astype(UNSIGNED[width])
                columns = rng.integers(0, vertices, n, dtype=np.uint64).astype(UNSIGNED[width])
                loops = rng.random(n) < 0.15
                columns[loops] = rows[loops]
                for value_width in (None, 1, 4, 8, 16):
                    for id_width in (4, 8):
                        values = None if value_width is None else rng.integers(0, 256, n * value_width,
                                                                               dtype=np.uint8)
                        views = (self.view(rows), self.view(columns),
                                 None if values is None else self.view(values.tobytes(), value_width))
                        _, _, out = self.expect(lambda mode: self.symmetrize(*views, vertices, (1 << 64) - 1,
                                                                             id_width, mode), 0, "")
                        r, col, v, ids = symmetrize_reference(rows, columns, None if values is None else
                                                              values.reshape(n, value_width))
                        self.assertEqual(out[4], len(r))
                        self.assertEqual(out[0], r.tobytes())
                        self.assertEqual(out[1], col.tobytes())
                        self.assertEqual(out[2], None if v is None else v.tobytes())
                        self.assertEqual(out[3], ids.astype(UNSIGNED[id_width]).tobytes())

    def test_symmetrize_limits_and_rejections(self):
        rows = self.view(np.array([0, 1, 2, 2], np.uint32))
        columns = self.view(np.array([1, 1, 0, 2], np.uint32))
        # 2 + 1 + 2 + 1 = 6 entries.
        _, _, out = self.expect(lambda mode: self.symmetrize(rows, columns, None, 3, 6, 4, mode), 0, "")
        self.assertEqual(out[4], 6)
        self.expect(lambda mode: self.symmetrize(rows, columns, None, 3, 5, 4, mode), EOVERFLOW,
                    "symmetrized entry count exceeds max_entries")
        # Endpoint errors precede the entry limit.
        self.expect(lambda mode: self.symmetrize(rows, columns, None, 2, 0, 4, mode), EINVAL,
                    "edge endpoint is outside the vertex count")
        wide = self.view(np.array([0, 1, 2, 2], np.uint64))
        self.expect(lambda mode: self.symmetrize(rows, wide, None, 3, 6, 4, mode), EINVAL,
                    "COO columns width differs from rows")
        short, weights = self.view(np.array([1], np.uint32)), self.view(np.array([1.0], np.float32))
        self.expect(lambda mode: self.symmetrize(rows, short, None, 3, 6, 4, mode), EINVAL,
                    "COO columns length differs from rows")
        self.expect(lambda mode: self.symmetrize(rows, columns, weights, 3, 6, 4, mode), EINVAL,
                    "COO values length differs from rows")
        self.expect(lambda mode: self.symmetrize(rows, columns, None, 3, 6, 2, mode), EINVAL,
                    "COO id width must be 4 or 8")
        narrow = self.view(np.array([0], np.uint16))
        self.expect(lambda mode: self.symmetrize(narrow, narrow, None, 3, 6, 4, mode), EINVAL,
                    "COO endpoints require unsigned 4- or 8-byte storage")
        masked = lambda array: self.view(array, validity=b"\x0f")  # noqa: E731
        masked_rows, masked_columns = masked(np.array([0, 1, 2, 2], np.uint32)), masked(np.array([1, 1, 0, 2], np.uint32))
        masked_values = masked(np.ones(4, np.float32))
        self.expect(lambda mode: self.symmetrize(masked_rows, columns, None, 3, 6, 4, mode), EINVAL,
                    "COO rows cannot have validity")
        self.expect(lambda mode: self.symmetrize(rows, masked_columns, None, 3, 6, 4, mode), EINVAL,
                    "COO columns cannot have validity")
        self.expect(lambda mode: self.symmetrize(rows, columns, masked_values, 3, 6, 4, mode), EINVAL,
                    "COO values cannot have validity")

    # ---- COO -> CSR ------------------------------------------------------------

    def test_coo_to_csr_is_a_stable_counting_fill(self):
        rng = np.random.default_rng(5)
        for n in (0, 1, 255, 4096, 4097, 70001):
            for num_rows in (1, 7, 300, 70000):
                for row_width, column_width in ((4, 4), (4, 8), (8, 4)):
                    rows = rng.integers(0, num_rows, n, dtype=np.uint64)
                    if n:
                        rows[rng.random(n) < 0.3] = num_rows - 1  # a hub row
                    rows = rows.astype(UNSIGNED[row_width])
                    num_columns = int(rng.integers(1, 1 << 20))
                    columns = rng.integers(0, num_columns, n, dtype=np.uint64).astype(UNSIGNED[column_width])
                    views = (self.view(rows), self.view(columns))
                    for value_width in (None, 2, 4, 16):
                        values = None if value_width is None else rng.integers(0, 256, n * value_width,
                                                                               dtype=np.uint8)
                        value_view = None if values is None else self.view(values.tobytes(), value_width)
                        offsets, cols, vals, order = csr_reference(
                            rows, columns, None if values is None else values.reshape(n, value_width), num_rows)
                        for offset_width, position_width in ((4, 4), (8, 0), (4, 8)):
                            options = csr_options(num_rows, num_columns, offset_width, position_width)
                            _, _, out = self.expect(lambda mode: self.csr(*views, value_view, options, mode), 0, "")
                            self.assertEqual(out[0], offsets.astype(UNSIGNED[offset_width]).tobytes())
                            self.assertEqual(out[1], cols.tobytes())
                            self.assertEqual(out[2], None if vals is None else vals.tobytes())
                            self.assertEqual(out[3], None if not position_width else
                                             order.astype(UNSIGNED[position_width]).tobytes())
                            self.assertEqual(out[4], n)

    def test_coo_to_csr_reports_the_first_failure(self):
        rows = np.array([0, 1, 2, 1, 0, 2], np.uint32)
        columns = np.array([0, 1, 2, 3, 0, 1], np.uint32)
        row_message, column_message = "CSR row key is outside the row count", "CSR column is outside the column count"
        cases = [  # (bad rows, bad columns, expected)
            ([4], [], row_message), ([], [2], column_message), ([4], [2], column_message), ([2], [4], row_message),
            ([3], [3], row_message), ([1, 5], [3], row_message)]
        for bad_rows, bad_columns, message in cases:
            r, col = rows.copy(), columns.copy()
            r[bad_rows] = 3
            col[bad_columns] = 9
            views = (self.view(r), self.view(col))
            self.expect(lambda mode: self.csr(*views, None, csr_options(3, 4), mode), EINVAL, message)
        views = (self.view(rows), self.view(columns))
        self.expect(lambda mode: self.csr(*views, None, None, mode), EINVAL,
                    "CSR options are missing or structurally incomplete")
        short = csr_options(3, 4)
        short.struct_size = 8
        self.expect(lambda mode: self.csr(*views, None, short, mode), EINVAL,
                    "CSR options are missing or structurally incomplete")
        for field, value in (("abi_version", 2), ("flags", 1), ("reserved0", 1)):
            options = csr_options(3, 4)
            setattr(options, field, value)
            self.expect(lambda mode: self.csr(*views, None, options, mode), ENOTSUP,
                        "unsupported CSR options version, flags or reserved field")
        options = csr_options(3, 4)
        options.reserved[1] = 1
        self.expect(lambda mode: self.csr(*views, None, options, mode), ENOTSUP,
                    "unsupported CSR options version, flags or reserved field")
        self.expect(lambda mode: self.csr(*views, None, csr_options(3, 4, 2), mode), EINVAL,
                    "CSR offset width must be 4 or 8")
        self.expect(lambda mode: self.csr(*views, None, csr_options(3, 4, 4, 2), mode), EINVAL,
                    "CSR position width must be 0, 4 or 8")
        self.expect(lambda mode: self.csr(*views, None, csr_options((1 << 64) - 1, 4), mode), EOVERFLOW,
                    "CSR offset count overflow")
        short, narrow = self.view(columns[:2]), self.view(rows.astype(np.uint16))
        self.expect(lambda mode: self.csr(views[0], short, None, csr_options(3, 4), mode), EINVAL,
                    "CSR columns length differs from rows")
        self.expect(lambda mode: self.csr(narrow, views[1], None, csr_options(3, 4), mode), EINVAL,
                    "CSR rows require unsigned 4- or 8-byte storage")
        narrow_columns = self.view(columns.astype(np.uint16))
        self.expect(lambda mode: self.csr(views[0], narrow_columns, None, csr_options(3, 4), mode), EINVAL,
                    "CSR columns require unsigned 4- or 8-byte storage")
        masked = lambda array: self.view(array, validity=b"\x3f")  # noqa: E731
        weights, short_weights = self.view(np.ones(6, np.float32)), self.view(np.ones(5, np.float32))
        for arguments, message in (((masked(rows), views[1], None), "CSR rows cannot have validity"),
                                   ((views[0], masked(columns), None), "CSR columns cannot have validity"),
                                   ((*views, masked(np.ones(6, np.float32))), "CSR values cannot have validity"),
                                   ((*views, short_weights), "CSR values length differs from rows"),
                                   # validity is checked before length
                                   ((*views, masked(np.ones(5, np.float32))), "CSR values cannot have validity")):
            self.expect(lambda mode: self.csr(*arguments, csr_options(3, 4), mode), EINVAL, message)
        _, _, out = self.expect(lambda mode: self.csr(*views, weights, csr_options(3, 4), mode), 0, "")
        self.expect(lambda mode: self.csr(*views, None, csr_options(1 << 63, 4), mode), EOVERFLOW,
                    "CSR offsets size overflow")
        self.expect(lambda mode: self.csr(*views, None, csr_options(1 << 61, 4), mode), EOVERFLOW,
                    "CSR row count size overflow")
        # Zero rows admit only empty input; empty input gives all-zero offsets.
        self.expect(lambda mode: self.csr(*views, None, csr_options(0, 4), mode), EINVAL, row_message)
        empty = (self.view(np.array([], np.uint32)), self.view(np.array([], np.uint64)))
        _, _, out = self.expect(lambda mode: self.csr(*empty, None, csr_options(0, 0, 8, 8), mode), 0, "")
        self.assertEqual(out, (bytes(8), b"", None, b"", 0))
        _, _, out = self.expect(lambda mode: self.csr(*empty, None, csr_options(5, 0, 4, 4), mode), 0, "")
        self.assertEqual(out, (bytes(24), b"", None, b"", 0))

    # ---- segment boundaries ----------------------------------------------------

    def test_segment_boundaries_compare_bytes(self):
        rng = np.random.default_rng(6)
        for width in (1, 2, 4, 8, 16):
            for n in (0, 1, 2, 255, 256, 257, 10007, 100003):
                for run in (1, 3, 400):
                    symbols = rng.integers(0, 3, (n + run - 1) // run, dtype=np.uint8)
                    keys = np.repeat(symbols, run)[:n]
                    raw = np.zeros((n, width), np.uint8)
                    raw[:, -1] = keys
                    view = self.view(raw.tobytes(), width, front=1)
                    _, _, payload = self.expect(lambda mode: self.boundaries(view, mode), 0, "")
                    starts = [i for i in range(n) if i == 0 or keys[i] != keys[i - 1]] + [n]
                    np.testing.assert_array_equal(np.frombuffer(payload, np.uint64), starts)
        # NaN payloads and signed zeros differ; equal bytes join.
        floats = struct.pack("<6f", 0.0, -0.0, -0.0, float("nan"), float("nan"), 1.0)
        floats = floats[:16] + struct.pack("<I", 0x7FC00001) + floats[20:]
        view = self.view(floats, 4)
        _, _, payload = self.expect(lambda mode: self.boundaries(view, mode), 0, "")
        self.assertEqual(list(np.frombuffer(payload, np.uint64)), [0, 1, 3, 4, 5, 6])
        nullable = self.view(np.array([1, 1], np.uint8), validity=b"\x03")
        self.expect(lambda mode: self.boundaries(nullable, mode), EINVAL, "segment keys cannot have validity")

    # ---- segment reductions ----------------------------------------------------

    def check_reduce(self, offsets, values, valid, op, value_type, min_count, offset_width=8, front=1,
                     bit_offset=0):
        dtype = DTYPES[value_type]
        values = np.asarray(values, dtype)
        validity = None
        if valid is not None:
            # Filler bits alternate, so a route that misplaces bit_offset reads wrong validity.
            filler = np.arange(bit_offset) % 2 == 0
            bits = np.concatenate((filler, np.asarray(valid, bool)))
            validity = np.packbits(bits, bitorder="little").tobytes() + b"\xff"
        view = self.view(values, validity=validity, front=front, bit_offset=bit_offset)
        offset_view = self.view(np.asarray(offsets, UNSIGNED[offset_width]))
        options = segment_options(op, value_type, min_count)
        expected, keep, overflow = segment_reference(offsets, values, valid if valid is not None else
                                                     [True] * len(values), op, value_type, min_count)
        call = lambda mode: self.reduce(offset_view, view, options, mode)
        if value_type == FLOAT64:  # CPU and AUTO only: GPU segment reductions do not support float64 values
            status, payload = call(CPU)
            self.assertEqual(status, 0, self.diagnostic() if status else "")
            self.assertEqual(call(AUTO), (status, payload))
            if self.metal:
                self.assertEqual(call(GPU), (ENOTSUP, None))
                self.assertEqual(self.diagnostic(), "GPU segment reductions do not support float64 values")
        else:
            status, message, payload = self.both(call)
            if overflow:
                self.assertEqual((status, message), (EOVERFLOW, "segment sum overflows its result type"))
                return
            self.assertEqual(status, 0, message)
        self.assertEqual(payload[0], expected)
        nulls = keep.count(False)
        self.assertEqual((payload[2], payload[3]), (len(keep), nulls))
        if nulls:
            bits = np.unpackbits(np.frombuffer(payload[1], np.uint8), bitorder="little")
            self.assertEqual(list(bits[:len(keep)].astype(bool)), keep)
            self.assertFalse(bits[len(keep):].any())

    def test_integer_segment_reductions(self):
        rng = np.random.default_rng(7)
        for value_type in (INT32, INT64, UINT32, UINT64):
            info = np.iinfo(DTYPES[value_type])
            for n, segments in ((0, 0), (0, 3), (1, 1), (300, 17), (5000, 3), (70001, 1000), (70001, 1)):
                bounds = np.sort(rng.integers(0, n + 1, segments + 1)) if segments else np.array([n // 2])
                low, high = max(info.min, -(1 << 40)), min(info.max, 1 << 40)
                values = rng.integers(low, high, n, dtype=np.int64 if value_type in (INT32, INT64) else np.uint64)
                valid = list(rng.random(n) < 0.8)
                for op in (SUM, MIN, MAX):
                    for min_count, validity in ((0, None), (0, valid), (3, valid)):
                        self.check_reduce(bounds, values, validity, op, value_type, min_count,
                                          offset_width=int(rng.choice([4, 8])))

    def test_long_segments_use_every_tree_level(self):
        rng = np.random.default_rng(8)
        values = rng.integers(-(1 << 62), 1 << 62, 300000, dtype=np.int64)
        for bounds in ([0, 300000], [5, 6, 6, 70000, 300000], [0, 64, 128, 129, 4096 * 64 + 7, 300000]):
            for op in (SUM, MIN, MAX):
                self.check_reduce(bounds, values, None, op, INT64, 0)

    def test_min_max_skip_blocks_without_values(self):
        # The first block of each segment is all null, so tree nodes without
        # values must not take part in a min or max. No value is zero, the
        # payload such a node holds.
        valid = [index >= 70 for index in range(300)]
        positive = 1000 + np.arange(300, dtype=np.int64)
        for op in (MIN, MAX):
            for value_type in (INT32, INT64, UINT32, UINT64):
                self.check_reduce([0, 200, 300], positive, valid, op, value_type, 0)
            for value_type in (INT32, INT64):
                self.check_reduce([0, 200, 300], -positive, valid, op, value_type, 0)

    def test_exact_integer_overflow(self):
        big, small = (1 << 63) - 1, -(1 << 63)
        self.check_reduce([0, 3], [big, 1, -1], None, SUM, INT64, 0)  # exact sum fits
        self.check_reduce([0, 2], [big, 1], None, SUM, INT64, 0)
        self.check_reduce([0, 2], [small, -1], None, SUM, INT64, 0)
        self.check_reduce([0, 2, 4], [small, small, big, big], [True, False, True, False], SUM, INT64, 0)
        self.check_reduce([0, 2], [(1 << 64) - 1, 1], None, SUM, UINT64, 0)
        self.check_reduce([0, 2], [(1 << 64) - 1, 0], None, SUM, UINT64, 0)
        self.check_reduce([0, 3], [(1 << 31) - 1] * 3, None, SUM, INT32, 0)  # int32 sums widen to int64
        # A segment null by min_count publishes no sum, so its sum cannot
        # overflow; a non-null neighbour still can.
        top = (1 << 64) - 1
        self.check_reduce([0, 2], [big, 1], None, SUM, INT64, 3)
        self.check_reduce([0, 2, 5], [top, 1, 1, 2, 3], None, SUM, UINT64, 3)
        self.check_reduce([0, 2, 5], [top, 1, top, 2, 3], None, SUM, UINT64, 3)
        self.check_reduce([0, 2], [small, -1], [True, True], SUM, INT64, 3)
        self.check_reduce([0, 2, 4], [big, 1, big, 1], [True, True, True, False], SUM, INT64, 2)

    def test_validity_bit_offsets(self):
        rng = np.random.default_rng(11)
        values = rng.integers(-1000, 1000, 500)
        valid = list(rng.random(500) < 0.6)
        bounds = [0, 3, 64, 64, 200, 451, 500]
        for bit_offset in (5, 13, 64):
            for op in (SUM, MIN, MAX):
                for min_count in (0, 4):
                    self.check_reduce(bounds, values, valid, op, INT32, min_count, bit_offset=bit_offset)
            self.check_reduce(bounds, values, valid, SUM, FLOAT32, 0, bit_offset=bit_offset)

    def test_float_sums_follow_the_tree(self):
        rng = np.random.default_rng(9)
        for value_type in (FLOAT32, FLOAT64):
            dtype = DTYPES[value_type]
            for n in (0, 1, 63, 64, 65, 129, 1000, 4161):
                values = (rng.standard_normal(n) * 10.0 ** rng.integers(-30, 30, n)).astype(dtype)
                bounds = np.sort(np.concatenate(([0, n], rng.integers(0, n + 1, 3))))
                valid = list(rng.random(n) < 0.7)
                for min_count, validity in ((0, None), (0, valid), (2, valid)):
                    self.check_reduce(bounds, values, validity, SUM, value_type, min_count,
                                      offset_width=int(rng.choice([4, 8])))
            tiny = np.finfo(dtype).smallest_subnormal
            self.check_reduce([0, 3, 5, 8], [tiny, tiny, -tiny, -0.0, -0.0, np.inf, -np.inf, 1.0], None, SUM,
                              value_type, 0)
            self.check_reduce([0, 2, 2], [np.nan, 1.0], [False, False], SUM, value_type, 0)  # empty sums are +0.0
            # Empty interior and odd trailing 64-position blocks contribute -0.0, preserving -0.0.
            blocked_values = np.full(192, np.nan, dtype)
            blocked_values[7] = -0.0
            blocked_valid = [index == 7 for index in range(192)]
            for offset_width in (4, 8):
                for min_count in (0, 1, 2):
                    self.check_reduce([0, 192], blocked_values, blocked_valid, SUM, value_type, min_count,
                                      offset_width=offset_width)
            # A NaN operand's payload and sign are not kept: the canonical quiet NaN is written.
            payload = np.array([0xFFC00123 if value_type == FLOAT32 else 0xFFF8000000000123],
                               np.uint32 if value_type == FLOAT32 else np.uint64).view(dtype)[0]
            self.check_reduce([0, 3], [1.0, payload, 2.0], None, SUM, value_type, 0)
            # Seven blocks leave three tree nodes to fold: (L2 + (L1 + L0)).
            values = (rng.standard_normal(7 * 64 - 3) * 10.0 ** rng.integers(-20, 20, 7 * 64 - 3)).astype(dtype)
            self.check_reduce([0, len(values)], values, None, SUM, value_type, 0)

    def float_sums(self, offsets, values, value_type, valid=None):
        """The CPU route's float segment sums as a NumPy array (nulls as written)."""
        dtype = DTYPES[value_type]
        validity = None if valid is None else np.packbits(np.asarray(valid, bool), bitorder="little").tobytes()
        view = self.view(np.asarray(values, dtype), validity=validity)
        offset_view = self.view(np.asarray(offsets, np.uint64))
        options = segment_options(SUM, value_type)
        call = lambda mode: self.reduce(offset_view, view, options, mode)
        if value_type == FLOAT32:
            status, message, payload = self.both(call)
            self.assertEqual(status, 0, message)
        else:
            status, payload = call(CPU)
            self.assertEqual(status, 0)
        return np.frombuffer(payload[0], dtype)

    def test_float_sum_accuracy_bound(self):
        """ADR 0006's bound against an exact rational reference, independent of
        the tree replica: |sum - exact| <= gamma_k * sum|x|, k = 63 +
        ceil(log2(ceil(n / 64))), for inputs whose partial sums stay normal and
        finite, cancellation-heavy ones included."""
        rng = np.random.default_rng(12)
        for value_type, unit, exponents in ((FLOAT32, Fraction(1, 1 << 24), 20), (FLOAT64, Fraction(1, 1 << 53), 60)):
            dtype = DTYPES[value_type]
            worst = 0.0
            for trial in range(60):
                n = int(rng.choice([1, 2, 63, 64, 65, 200, 1000, 4097]))
                values = rng.standard_normal(n) * 10.0 ** rng.integers(-exponents, exponents, n)
                if trial % 2:  # cancellation: values and their near negations, shuffled
                    half = values[:n // 2]
                    values[n // 2:n // 2 * 2] = -half * (1 + rng.standard_normal(len(half)) * 1e-6)
                    rng.shuffle(values)
                values = values.astype(dtype)
                total = self.float_sums([0, n], values, value_type)[0]
                exact = sum(Fraction(float(value)) for value in values)
                magnitude = sum(abs(Fraction(float(value))) for value in values)
                k = 63 + math.ceil(math.log2(math.ceil(n / 64)))
                gamma = k * unit / (1 - k * unit)
                error = abs(Fraction(float(total)) - exact)
                self.assertLessEqual(error, gamma * magnitude, (value_type, n, trial))
                if magnitude:
                    worst = max(worst, float(error / (gamma * magnitude)))
            self.assertLess(worst, 1.0)

    def test_float_sum_special_values(self):
        for value_type in (FLOAT32, FLOAT64):
            dtype = DTYPES[value_type]
            info = np.finfo(dtype)
            tiny, top = dtype(info.tiny), dtype(info.max)
            below, above = np.nextafter(tiny, dtype(0)), np.nextafter(tiny, dtype(np.inf))
            bits = (lambda value: np.asarray(value, dtype).tobytes())  # noqa: E731
            exact = lambda values: dtype(sum(Fraction(float(v)) for v in values))  # noqa: E731
            # Normal inputs with subnormal results, and the minimum-normal boundary: exact, not flushed.
            for values in ([tiny * dtype(1.5), -tiny], [tiny, -below], [above, -tiny], [tiny / dtype(2), tiny / dtype(2)],
                           [below, -below + info.smallest_subnormal]):
                total = self.float_sums([0, len(values)], values, value_type)[0]
                self.assertEqual(bits(total), bits(exact(values)), values)
                self.assertNotEqual(float(total), 0.0)
            # Very different magnitudes: the bound, not exactness.
            total = self.float_sums([0, 3], [dtype(1e30), dtype(1), dtype(-1e30)], value_type)[0]
            self.assertLessEqual(abs(float(total) - 1.0), 63 * float(np.finfo(dtype).eps) * 2e30)
            # Overflow to infinity in a block partial and in the tree.
            self.assertEqual(bits(self.float_sums([0, 2], [top, top], value_type)[0]), bits(dtype(np.inf)))
            self.assertEqual(bits(self.float_sums([0, 2], [-top, -top], value_type)[0]), bits(dtype(-np.inf)))
            spread = np.full(128, top / dtype(100), dtype)  # each 64-value block is finite, their sum is not
            self.assertTrue(np.isfinite(self.float_sums([0, 64], spread[:64], value_type)[0]))
            self.assertEqual(bits(self.float_sums([0, 128], spread, value_type)[0]), bits(dtype(np.inf)))
            # NaN and infinities.
            nan = bits(np.frombuffer(b"\x00\x00\xc0\x7f" if value_type == FLOAT32 else b"\x00" * 6 + b"\xf8\x7f",
                                     dtype)[0])
            sums = self.float_sums([0, 2, 4, 5], [np.inf, 1, np.inf, -np.inf, -np.inf], value_type)
            self.assertEqual([bits(value) for value in sums], [bits(dtype(np.inf)), nan, bits(dtype(-np.inf))])
            # Signed zeros: -0.0 survives, +0.0 wins a tie, empty and all-null sums are +0.0.
            sums = self.float_sums([0, 1, 3, 5, 5, 6], [-0.0, -0.0, -0.0, 0.0, -0.0, 7.0], value_type,
                                   valid=[True, True, True, True, True, False])
            self.assertEqual([bits(value) for value in sums],
                             [bits(dtype(-0.0)), bits(dtype(-0.0)), bits(dtype(0.0)), bits(dtype(0.0)),
                              bits(dtype(0.0))])

    def test_float_sums_are_position_independent_and_repeatable(self):
        """A segment's blocks start at its own first offset, so moving it within
        the values, or changing its neighbours, leaves its bits unchanged; and
        repeated calls agree."""
        rng = np.random.default_rng(13)
        for value_type in (FLOAT32, FLOAT64):
            dtype = DTYPES[value_type]
            segment = (rng.standard_normal(1000) * 10.0 ** rng.integers(-15, 15, 1000)).astype(dtype)
            expected = self.float_sums([0, 1000], segment, value_type)[0].tobytes()
            for before in (1, 37, 63, 64, 65, 1000):
                neighbours = (rng.standard_normal(before + 500) * 1e10).astype(dtype)
                values = np.concatenate((neighbours[:before], segment, neighbours[before:]))
                sums = self.float_sums([0, before, before + 1000, len(values)], values, value_type)
                self.assertEqual(sums[1].tobytes(), expected, before)
                shifted = self.float_sums([before, before + 1000], values, value_type)
                self.assertEqual(shifted[0].tobytes(), expected, before)
            for _ in range(5):
                self.assertEqual(self.float_sums([0, 1000], segment, value_type)[0].tobytes(), expected)

    def test_segment_reduce_rejections(self):
        values = self.view(np.arange(6, dtype=np.int32))
        offsets = lambda bounds, width=8: self.view(np.asarray(bounds, UNSIGNED[width]))
        sum32 = segment_options(SUM, INT32)
        whole = offsets([0, 6])
        for bounds, message in ((offsets([0, 3, 2, 6]), "segment offsets decrease"),
                                (offsets([0, 7, 1], 4), "segment offsets decrease"),
                                (offsets([0, 3, 7]), "segment offsets exceed the values"),
                                (offsets([7]), "segment offsets exceed the values"),
                                (offsets([]), "segment offsets need at least one entry")):
            self.expect(lambda mode: self.reduce(bounds, values, sum32, mode), EINVAL, message)
        for options, message in ((segment_options(SUM, INT64), "segment value type does not match the value width"),
                                 (segment_options(3, INT32), "invalid segment operation"),
                                 (segment_options(SUM, 7), "invalid segment value type"),
                                 (None, "segment options are missing or structurally incomplete")):
            self.expect(lambda mode: self.reduce(whole, values, options, mode), EINVAL, message)
        floats = self.view(np.arange(6, dtype=np.float32))
        self.expect(lambda mode: self.reduce(whole, floats, segment_options(MIN, FLOAT32), mode),
                    ENOTSUP, "segment min and max do not support floating values")
        options = segment_options(SUM, INT32)
        options.flags = 1
        self.expect(lambda mode: self.reduce(whole, values, options, mode), ENOTSUP,
                    "unsupported segment options version, flags or reserved field")
        narrow = offsets([0, 6], 2)
        self.expect(lambda mode: self.reduce(narrow, values, sum32, mode), EINVAL,
                    "segment offsets require unsigned 4- or 8-byte storage")
        nullable = self.view(np.array([0, 6], np.uint64), validity=b"\x03")
        self.expect(lambda mode: self.reduce(nullable, values, sum32, mode), EINVAL,
                    "segment offsets cannot have validity")

    # ---- contract order, wide values, scratch -------------------------------------

    def test_output_pointer_then_mode_come_first(self):
        broken = View()  # struct_size 0: structurally invalid
        good = self.view(np.array([0, 1], np.uint32))
        bounds = self.view(np.array([0, 2], np.uint64))
        calls = {
            "histogram": lambda view, mode, out: self.lib.ma_cpu_histogram(self.context, c.byref(view), 2, 4, mode, out),
            "sort": lambda view, mode, out: self.lib.ma_cpu_sort_positions(self.context, c.byref(view), 8, 0, 4, mode,
                                                                           out),
            "gather": lambda view, mode, out: self.lib.ma_cpu_gather(self.context, c.byref(view), c.byref(good), mode,
                                                                     out),
            "symmetrize": lambda view, mode, out: self.lib.ma_cpu_symmetrize_coo(
                self.context, c.byref(view), c.byref(good), None, 2, 9, 4, mode, out),
            "CSR": lambda view, mode, out: self.lib.ma_cpu_coo_to_csr(
                self.context, c.byref(view), c.byref(good), None, c.byref(csr_options(2, 2)), mode, out),
            "boundaries": lambda view, mode, out: self.lib.ma_cpu_segment_boundaries(self.context, c.byref(view),
                                                                                     mode, out),
            "segment": lambda view, mode, out: self.lib.ma_cpu_segment_reduce(
                self.context, c.byref(bounds), c.byref(view), c.byref(segment_options(SUM, UINT32)), mode, out),
        }
        outputs = {"symmetrize": CooResult, "CSR": CsrResult, "segment": Result}
        for name, call in calls.items():
            for mode in (CPU, GPU, AUTO, 7):
                self.assertEqual(call(broken, mode, None), EINVAL)
                self.assertEqual(self.diagnostic(), f"{name} output pointer is null")
            out = outputs.get(name, c.c_void_p)()
            self.assertEqual(call(broken, 7, c.byref(out)), EINVAL)
            self.assertEqual(self.diagnostic(), "invalid execution mode")
            self.assertEqual(call(broken, CPU, c.byref(out)), EINVAL)
            self.assertEqual(self.diagnostic(), "fixed-width view is missing or structurally incomplete")

    def test_eight_byte_values_beyond_32_bits(self):
        wide = np.array([3, (1 << 32) + 1], np.uint64)  # the low word is in range
        keys, small = self.view(wide), self.view(np.arange(5, dtype=np.uint32))
        fine = self.view(np.array([1, 2], np.uint64))
        self.expect(lambda mode: self.histogram(keys, 5, 8, mode), EINVAL, "histogram key is outside the bin count")
        self.expect(lambda mode: self.gather(small, keys, mode), EINVAL, "gather index is outside the source range")
        self.expect(lambda mode: self.symmetrize(fine, keys, None, 5, (1 << 64) - 1, 4, mode), EINVAL,
                    "edge endpoint is outside the vertex count")
        self.expect(lambda mode: self.csr(keys, fine, None, csr_options(5, 5), mode), EINVAL,
                    "CSR row key is outside the row count")
        self.expect(lambda mode: self.csr(fine, keys, None, csr_options(5, 5), mode), EINVAL,
                    "CSR column is outside the column count")
        high = self.view(np.array([1, 1 << 40], np.uint64))
        self.expect(lambda mode: self.positions(high, 40, ASCENDING, 4, mode), EINVAL,
                    "sort key has bits above key_bits")
        _, _, payload = self.expect(lambda mode: self.positions(high, 41, DESCENDING, 4, mode), 0, "")
        self.assertEqual(list(np.frombuffer(payload, np.uint32)), [1, 0])
        bounds = self.view(np.array([0, (1 << 32) + 1], np.uint64))
        self.expect(lambda mode: self.reduce(bounds, small, segment_options(SUM, UINT32), mode), EINVAL,
                    "segment offsets exceed the values")

    def scoped(self, storage, limit):
        """A fresh context with its own memory limit, and an upload helper."""
        context = self.create(storage, limit)
        self.addCleanup(self.lib.ma_context_release, context)

        def upload(array):
            payload = np.ascontiguousarray(array).tobytes()
            handle = c.c_void_p()
            self.assertEqual(self.lib.ma_buffer_copy_from_host(context, payload, len(payload), c.byref(handle)), 0)
            self.addCleanup(self.lib.ma_buffer_release, handle.value)
            return View(c.sizeof(View), 1, handle.value, None, 0, 0, len(array), np.asarray(array).itemsize, 0)
        return context, upload

    def test_cpu_scratch_is_charged(self):
        mib = 1 << 20
        # sort_positions: a key copy plus one key and one position scratch, 4 MiB each here.
        count = mib
        for limit, expected in ((64 * mib, 0), (4 * mib + 4 * mib + 6 * mib, 4)):  # inputs, output, not scratch
            context, upload = self.scoped(CPU_STORAGE, limit)
            keys = upload(np.arange(count, dtype=np.uint32)[::-1].copy())
            base = MemoryInfo(c.sizeof(MemoryInfo), 1)
            self.lib.ma_context_memory_info(context, c.byref(base))
            out = c.c_void_p(7)
            status = self.lib.ma_cpu_sort_positions(context, c.byref(keys), 32, 0, 4, CPU, c.byref(out))
            if expected:
                self.assertEqual((status, out.value), (expected, 7))
                text = c.create_string_buffer(256)
                self.lib.ma_context_error_copy(context, text, 256)
                self.assertEqual(text.value.decode(), "context memory limit exceeded")
                continue
            self.assertEqual(status, 0)
            after = MemoryInfo(c.sizeof(MemoryInfo), 1)
            self.lib.ma_context_memory_info(context, c.byref(after))
            self.assertGreaterEqual(after.peak - base.total, 16 * mib)
            self.lib.ma_buffer_release(out.value)
        # coo_to_csr: num_rows + 1 uint64 cursors (32 MiB) beside 16 MiB of offsets.
        rows = 1 << 22
        for limit, expected in ((128 * mib, 0), (24 * mib, 4)):
            context, upload = self.scoped(CPU_STORAGE, limit)
            keys, columns = upload(np.array([5, 1], np.uint32)), upload(np.array([0, 0], np.uint32))
            base = MemoryInfo(c.sizeof(MemoryInfo), 1)
            self.lib.ma_context_memory_info(context, c.byref(base))
            out = CsrResult(1, 2, 3, 4, 5)
            status = self.lib.ma_cpu_coo_to_csr(context, c.byref(keys), c.byref(columns), None,
                                                c.byref(csr_options(rows, 1)), CPU, c.byref(out))
            if expected:
                self.assertEqual((status, out.offsets, out.entries), (expected, 1, 5))
                continue
            self.assertEqual(status, 0)
            after = MemoryInfo(c.sizeof(MemoryInfo), 1)
            self.lib.ma_context_memory_info(context, c.byref(after))
            self.assertGreaterEqual(after.peak - base.total, 48 * mib)
            for handle in (out.offsets, out.columns, out.positions):
                self.lib.ma_buffer_release(handle)

    def test_gpu_segment_checks_precede_scratch(self):
        """Offsets are checked before per-segment scratch is reserved, so a
        budget that admits the inputs but not that scratch still reports the
        data error on both routes."""
        if not self.metal:
            self.skipTest("core built without Metal")
        segments = 1 << 20
        decreasing = np.arange(segments + 1, dtype=np.uint64) // 1024
        decreasing[segments // 2] = 0
        beyond = np.arange(segments + 1, dtype=np.uint64) // 1024 + 1
        for offsets, message in ((decreasing, "segment offsets decrease"),
                                 (beyond, "segment offsets exceed the values")):
            context, upload = self.scoped(METAL_STORAGE, 10 << 20)  # 8 MiB of offsets fit, 8 MiB more do not
            bounds, values = upload(offsets), upload(np.arange(1024, dtype=np.int32))
            options = segment_options(SUM, INT32)
            for mode in (CPU, GPU):
                out = Result(1, 2, 3, 4)
                self.assertEqual(self.lib.ma_cpu_segment_reduce(context, c.byref(bounds), c.byref(values),
                                                                c.byref(options), mode, c.byref(out)), EINVAL)
                text = c.create_string_buffer(256)
                self.lib.ma_context_error_copy(context, text, 256)
                self.assertEqual(text.value.decode(), message)

    # ---- routes ------------------------------------------------------------------

    def test_auto_runs_on_the_cpu_and_gpu_refusals(self):
        keys = self.view(np.array([1, 0, 1], np.uint32))
        before = self.counters().gpu_operations
        self.assertEqual(self.histogram(keys, 2, 4, AUTO)[0], 0)
        self.assertEqual(self.counters().gpu_operations, before)
        if not self.metal:
            self.assertEqual(self.histogram(keys, 2, 4, GPU), (ENOTSUP, None))
            self.assertEqual(self.diagnostic(), "GPU execution is disabled in this build")
            return
        # Forced GPU needs element-aligned offsets.
        misaligned = View(c.sizeof(View), 1, self.owned(bytes(16)), None, 2, 0, 2, 4, 0)
        self.assertEqual(self.histogram(misaligned, 2, 4, CPU)[0], 0)
        self.assertEqual(self.histogram(misaligned, 2, 4, GPU), (ENOTSUP, None))
        self.assertEqual(self.diagnostic(), "GPU routes require element-aligned value offsets")
        # Float32 segment sums run on forced GPU; float64 segment reductions are refused.
        floats = self.view(np.arange(4, dtype=np.float32))
        doubles = self.view(np.arange(4, dtype=np.float64))
        bounds = self.view(np.array([0, 4], np.uint64))
        self.assertEqual(self.both(lambda mode: self.reduce(bounds, floats, segment_options(SUM, FLOAT32), mode))[0], 0)
        self.assertEqual(self.reduce(bounds, doubles, segment_options(SUM, FLOAT64), GPU), (ENOTSUP, None))
        self.assertEqual(self.diagnostic(), "GPU segment reductions do not support float64 values")
        # A CPU-storage context refuses forced GPU.
        cpu_context = self.create(CPU_STORAGE)
        try:
            payload = np.array([1], np.uint32).tobytes()
            handle = c.c_void_p()
            self.assertEqual(self.lib.ma_buffer_copy_from_host(cpu_context, payload, 4, c.byref(handle)), 0)
            view = View(c.sizeof(View), 1, handle.value, None, 0, 0, 1, 4, 0)
            out = c.c_void_p(7)
            self.assertEqual(self.lib.ma_cpu_histogram(cpu_context, c.byref(view), 2, 4, GPU, c.byref(out)), ENOTSUP)
            self.assertEqual(out.value, 7)
            self.lib.ma_buffer_release(handle.value)
        finally:
            self.lib.ma_context_release(cpu_context)


if __name__ == "__main__":
    unittest.main()
