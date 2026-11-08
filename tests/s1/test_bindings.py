"""The Python bindings _ffi.load() gained in X0, each exercised against an oracle.

Factorization and dictionary encoding against PyArrow's dictionary_encode and
first-occurrence tuples; stream import/export through PyArrow's
RecordBatchReader and the PyCapsule stream protocol; table ranges against chunk
boundaries; memory info, cache limit and buffer API against their header
contracts; checked arithmetic against exact integers; and every
metal_arrow.primitives wrapper against NumPy, run on the CPU, under AUTO and,
when the context has Metal storage, forced on the GPU with equal results.

Loads the library metal_arrow loads (MA_LIBRARY, MA_S1_LIBRARY, the installed
copy or .build/s1). A complete run must reach every newly bound export.
"""
import bisect
import ctypes as c
from pathlib import Path
import sys
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from metal_arrow import _ffi as f  # noqa: E402
from metal_arrow import primitives  # noqa: E402
from metal_arrow._context import Context, NativeError, get_context  # noqa: E402

# Exports load() did not bind before X0; tearDownModule checks that a complete
# run of this module reaches each one.
NEW_BINDINGS = frozenset("""
    ma_buffer_copy_from_host ma_buffer_data ma_buffer_export ma_buffer_import ma_buffer_release
    ma_buffer_retain ma_buffer_slice ma_buffer_validate ma_buffer_zeros ma_checked_add ma_checked_mul
    ma_chunked_chunk_offset ma_chunked_dictionary_decode ma_chunked_dictionary_encode ma_chunked_export_stream
    ma_chunked_factorize ma_chunked_import_stream ma_chunked_import_stream_with_copy_count
    ma_column_dictionary_decode ma_column_dictionary_encode
    ma_column_factorize ma_column_invert_permutation ma_context_cache_limit ma_context_memory_info
    ma_context_retain ma_context_set_cache_limit ma_cpu_coo_to_csr ma_cpu_exclusive_scan_u64 ma_cpu_gather
    ma_cpu_histogram ma_cpu_invert_permutation ma_cpu_segment_boundaries ma_cpu_segment_reduce
    ma_cpu_sort_pairs ma_cpu_sort_positions ma_cpu_symmetrize_coo ma_cpu_take ma_table_dictionary_decode
    ma_table_dictionary_encode ma_table_export_schema ma_table_factorize ma_table_get_range
    ma_table_import_stream""".split())
UNSIGNED = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}

# PyCapsule access for the Arrow C stream protocol, on a private handle so the
# process-wide ctypes.pythonapi prototypes stay untouched.
_python = c.PyDLL(None)
_capsule_pointer = _python.PyCapsule_GetPointer
_capsule_pointer.argtypes, _capsule_pointer.restype = [c.py_object, c.c_char_p], c.c_void_p
_capsule_new = _python.PyCapsule_New
_capsule_new.argtypes, _capsule_new.restype = [c.c_void_p, c.c_char_p, c.c_void_p], c.py_object
STREAM_CAPSULE = b"arrow_array_stream"  # must outlive the capsules named by it


class Recorder:
    """The loaded library, noting every ma_ function looked up through it."""

    def __init__(self, lib):
        self._lib, self.reached = lib, set()

    def __getattr__(self, name):
        if name.startswith("ma_"):
            self.reached.add(name)
        return getattr(self._lib, name)


LIB = None
METAL = False
_RAN = set()


def setUpModule():
    global LIB, METAL
    LIB = Recorder(f.load())  # a missing library is a configuration failure, not a skip
    # A Metal-enabled core allocates Metal storage; a CPU-only core refuses it.
    options, context = f.Options(c.sizeof(f.Options), 1, f.METAL_STORAGE, 0, 1 << 30, 0), c.c_void_p()
    if LIB.ma_context_create(c.byref(options), c.byref(context)) == f.OK:
        probe = c.c_void_p()
        METAL = LIB.ma_buffer_zeros(context, 8, c.byref(probe)) == f.OK
        LIB.ma_buffer_release(probe)
        LIB.ma_context_release(context)


def tearDownModule():
    cases = [case for case in globals().values() if isinstance(case, type) and issubclass(case, BindingCase)]
    names = unittest.defaultTestLoader.getTestCaseNames
    expected = {f"{case.__name__}.{name}" for case in cases for name in names(case)}
    if LIB is None or _RAN != expected:
        return  # a partial run proves nothing about coverage
    missing = sorted(NEW_BINDINGS - LIB.reached)
    if missing:
        raise AssertionError(f"newly bound exports no test reached: {missing}")


def storages():
    return (f.CPU_STORAGE, f.METAL_STORAGE) if METAL else (f.CPU_STORAGE,)


def first_rows(codes, count):
    """First row of each code in [0, count); None codes are skipped."""
    rows = [None] * count
    for row, code in enumerate(codes):
        if code is not None and rows[code] is None:
            rows[code] = row
    return rows


class BindingCase(unittest.TestCase):
    def setUp(self):
        _RAN.add(f"{type(self).__name__}.{self._testMethodName}")

    def new_context(self, storage=None, flags=0, limit=1 << 30, external=0):
        """A Context over the recording library, closed at cleanup. Context makes
        its handle without flags or external headroom; one made with them
        replaces it."""
        storage = storage or (f.METAL_STORAGE if METAL else f.CPU_STORAGE)
        context = Context(lib=LIB, storage=storage, memory_limit=limit)
        self.addCleanup(context.close)
        if flags or external:
            options = f.Options(c.sizeof(f.Options), f.RUNTIME_ABI_VERSION, storage, flags, limit, external)
            handle = c.c_void_p()
            self.assertEqual(LIB.ma_context_create(c.byref(options), c.byref(handle)), f.OK)
            LIB.ma_context_release(context.handle)
            context.handle = handle.value
        return context

    def memory(self, context):
        info = f.MemoryInfo(c.sizeof(f.MemoryInfo), f.RUNTIME_ABI_VERSION)
        context.check(LIB.ma_context_memory_info(context.handle, c.byref(info)))
        return info

    def counters(self, context):
        info = f.ExecutionInfo(c.sizeof(f.ExecutionInfo), f.RUNTIME_ABI_VERSION)
        context.check(LIB.ma_context_execution_info(context.handle, c.byref(info)))
        return info

    def diagnostic(self, context):
        text = c.create_string_buffer(512)
        LIB.ma_context_error_copy(context.handle, text, len(text))
        return text.value.decode()

    def upload(self, context, payload):
        """An owned buffer holding payload, released at cleanup."""
        handle = c.c_void_p()
        context.check(LIB.ma_buffer_copy_from_host(context.handle, payload, len(payload), c.byref(handle)))
        self.addCleanup(LIB.ma_buffer_release, handle.value)
        return handle.value

    def data(self, context, handle):
        address, size = c.c_void_p(), c.c_uint64()
        context.check(LIB.ma_buffer_data(handle, c.byref(address), c.byref(size)))
        return c.string_at(address, size.value)


class RuntimeBindingTests(BindingCase):
    def test_checked_arithmetic_matches_exact_integers(self):
        top = (1 << 64) - 1
        rng = np.random.default_rng(1)
        pairs = [(top, 1), (top, 0), (top, top), (1 << 63, 1 << 63), (1 << 32, 1 << 32), (1 << 32, 8), (0, top),
                 (3, 5)]
        pairs += [tuple(map(int, pair)) for pair in rng.integers(0, 1 << 64, (50, 2), dtype=np.uint64)]
        pairs += [tuple(map(int, pair)) for pair in rng.integers(0, 1 << 33, (50, 2), dtype=np.uint64)]
        for a, b in pairs:
            for function, exact in ((LIB.ma_checked_add, a + b), (LIB.ma_checked_mul, a * b)):
                out = c.c_uint64(123)
                status = function(a, b, c.byref(out))
                if exact > top:  # failure leaves the output unchanged
                    self.assertEqual((status, out.value), (f.EOVERFLOW, 123), (function.__name__, a, b))
                else:
                    self.assertEqual((status, out.value), (f.OK, exact), (function.__name__, a, b))
        self.assertEqual(LIB.ma_checked_add(1, 2, None), f.EINVAL)
        self.assertEqual(LIB.ma_checked_mul(1, 2, None), f.EINVAL)

    def test_context_retain_keeps_it_usable_until_the_last_release(self):
        options, handle = f.Options(c.sizeof(f.Options), 1, f.CPU_STORAGE, 0, 1 << 20, 0), c.c_void_p()
        self.assertEqual(LIB.ma_context_create(c.byref(options), c.byref(handle)), f.OK)
        LIB.ma_context_retain(handle)
        LIB.ma_context_release(handle)
        info, buffer = f.MemoryInfo(c.sizeof(f.MemoryInfo), 1), c.c_void_p()
        self.assertEqual(LIB.ma_buffer_zeros(handle, 100, c.byref(buffer)), f.OK)
        self.assertEqual(LIB.ma_context_memory_info(handle, c.byref(info)), f.OK)
        self.assertEqual(info.allocation_count, 1)
        LIB.ma_buffer_release(buffer)
        LIB.ma_context_release(handle)

    def test_memory_info_totals_and_validation(self):
        limit, external = 1 << 26, 1 << 12
        for storage in storages():
            with self.subTest(storage=storage):
                context = self.new_context(storage, limit=limit, external=external)

                def accounted():
                    info = self.memory(context)
                    self.assertEqual((info.struct_size, info.abi_version), (c.sizeof(f.MemoryInfo), 1))
                    self.assertEqual((info.limit_bytes, info.external_bytes, info.reserved_bytes), (limit, external, 0))
                    self.assertEqual(info.total_bytes, info.owned_bytes + info.borrowed_bytes + info.reserved_bytes
                                     + info.cached_bytes + info.external_bytes)
                    self.assertGreaterEqual(info.peak_bytes, info.total_bytes)
                    self.assertEqual(info.external_accounting_complete, 0)
                    return info

                empty = accounted()
                self.assertEqual((empty.owned_bytes, empty.borrowed_bytes, empty.allocation_count), (0, 0, 0))
                held = [c.c_void_p(), c.c_void_p()]
                context.check(LIB.ma_buffer_copy_from_host(context.handle, b"x" * 1000, 1000, c.byref(held[0])))
                context.check(LIB.ma_buffer_zeros(context.handle, 5000, c.byref(held[1])))
                busy = accounted()
                self.assertEqual(busy.allocation_count, 2)
                self.assertGreaterEqual(busy.owned_bytes, 6000)
                for handle in held:
                    LIB.ma_buffer_release(handle)
                idle = accounted()
                self.assertEqual((idle.owned_bytes, idle.allocation_count), (0, 0))
                self.assertGreaterEqual(idle.peak_bytes, busy.total_bytes)
                # Metal storage released by its last reference waits in the cache.
                self.assertEqual(idle.cached_bytes > 0, storage == f.METAL_STORAGE)
                for broken in (f.MemoryInfo(8, 1), f.MemoryInfo(c.sizeof(f.MemoryInfo), 2)):
                    self.assertEqual(LIB.ma_context_memory_info(context.handle, c.byref(broken)), f.EINVAL)
                    self.assertEqual(self.diagnostic(context), "memory info requires initialized size and version")

    def test_cache_limit_round_trip(self):
        cpu, limit = self.new_context(f.CPU_STORAGE), c.c_uint64(7)
        self.assertEqual(LIB.ma_context_cache_limit(cpu.handle, c.byref(limit)), f.OK)
        self.assertEqual(limit.value, 0)  # CPU storage never caches
        self.assertEqual(LIB.ma_context_set_cache_limit(cpu.handle, 1 << 20), f.ENOTSUP)
        self.assertEqual(self.diagnostic(cpu), "only Metal storage caches buffers")
        self.assertEqual(LIB.ma_context_set_cache_limit(cpu.handle, 0), f.OK)
        self.assertEqual(LIB.ma_context_cache_limit(cpu.handle, None), f.EINVAL)
        if not METAL:
            return
        memory_limit, external = 1 << 28, 1 << 20
        metal = self.new_context(f.METAL_STORAGE, limit=memory_limit, external=external)

        def cache_limit():
            metal.check(LIB.ma_context_cache_limit(metal.handle, c.byref(limit)))
            return limit.value

        def cycle():  # allocate and release one buffer, then report the cached bytes
            buffer = c.c_void_p()
            metal.check(LIB.ma_buffer_zeros(metal.handle, 1 << 16, c.byref(buffer)))
            LIB.ma_buffer_release(buffer)
            return self.memory(metal).cached_bytes

        self.assertEqual(cache_limit(), (memory_limit - external) // 4)  # the documented default
        metal.check(LIB.ma_context_set_cache_limit(metal.handle, 1 << 22))
        self.assertEqual(cache_limit(), 1 << 22)
        self.assertGreater(cycle(), 0)
        metal.check(LIB.ma_context_set_cache_limit(metal.handle, 0))  # shrinking evicts
        self.assertEqual((cache_limit(), self.memory(metal).cached_bytes), (0, 0))
        self.assertEqual(cycle(), 0)  # zero disables caching

    def test_host_wait_and_fill_counters_when_the_library_reports_them(self):
        context = self.new_context()
        keys = np.arange(1 << 14, dtype=np.uint32)[::-1].copy()
        before = self.counters(context)
        primitives.sort_positions(keys, context=context, execution="cpu")
        cpu = self.counters(context)
        if context.metal:
            primitives.sort_positions(keys, context=context, execution="gpu")
        gpu = self.counters(context)
        buffer = c.c_void_p()
        context.check(LIB.ma_buffer_zeros(context.handle, 1 << 16, c.byref(buffer)))
        LIB.ma_buffer_release(buffer)
        after = self.counters(context)
        if not any((before.host_wait_ns, after.host_wait_ns, before.host_fill_bytes, after.host_fill_bytes)):
            self.skipTest("this library leaves host_wait_ns and host_fill_bytes at zero (it predates them)")
        self.assertEqual(cpu.host_wait_ns, before.host_wait_ns)  # the CPU route commits no command buffer
        if context.metal:
            self.assertGreater(gpu.host_wait_ns, cpu.host_wait_ns)
        self.assertGreaterEqual(after.host_fill_bytes - gpu.host_fill_bytes, 1 << 16)  # zeroed storage counts whole


class BufferBindingTests(BindingCase):
    def test_owned_buffers_slices_and_references(self):
        payload = bytes(range(256)) * 5 + b"tail"
        for storage in storages():
            with self.subTest(storage=storage):
                context = self.new_context(storage)
                handle = c.c_void_p()
                context.check(LIB.ma_buffer_copy_from_host(context.handle, payload, len(payload), c.byref(handle)))
                self.assertEqual(self.data(context, handle), payload)
                piece, nested, zeros, empty = c.c_void_p(), c.c_void_p(), c.c_void_p(), c.c_void_p()
                context.check(LIB.ma_buffer_slice(handle, 300, 700, c.byref(piece)))
                context.check(LIB.ma_buffer_slice(piece, 10, 20, c.byref(nested)))
                self.assertEqual(self.data(context, piece), payload[300:1000])
                self.assertEqual(self.data(context, nested), payload[310:330])
                outside = c.c_void_p(0x1234)
                self.assertEqual(LIB.ma_buffer_slice(handle, len(payload) - 3, 4, c.byref(outside)), f.EINVAL)
                self.assertEqual((outside.value, self.diagnostic(context)), (0x1234, "slice exceeds logical bounds"))
                context.check(LIB.ma_buffer_zeros(context.handle, 3000, c.byref(zeros)))
                self.assertEqual(self.data(context, zeros), bytes(3000))
                context.check(LIB.ma_buffer_copy_from_host(context.handle, None, 0, c.byref(empty)))
                self.assertEqual(self.data(context, empty), b"")
                self.assertEqual(self.memory(context).allocation_count, 3)  # slices share their allocation
                # One retain balances one release; slices keep the allocation alive.
                LIB.ma_buffer_retain(handle)
                LIB.ma_buffer_release(handle)
                self.assertEqual(self.data(context, handle), payload)
                LIB.ma_buffer_release(handle)
                self.assertEqual(self.data(context, nested), payload[310:330])
                for buffer in (piece, nested, zeros, empty):
                    LIB.ma_buffer_release(buffer)
                info = self.memory(context)
                self.assertEqual((info.owned_bytes, info.allocation_count), (0, 0))

    def test_export_import_and_descriptor_validation(self):
        source, target = self.new_context(f.CPU_STORAGE), self.new_context(f.CPU_STORAGE)
        payload = b"metal-arrow\x00buffer" * 7
        handle = c.c_void_p()
        source.check(LIB.ma_buffer_copy_from_host(source.handle, payload, len(payload), c.byref(handle)))
        view = f.BufferView()
        try:
            source.check(LIB.ma_buffer_export(handle, c.byref(view)))
            self.assertEqual((view.struct_size, view.abi_version, view.kind),
                             (c.sizeof(f.BufferView), f.BUFFER_ABI_VERSION, f.CPU_STORAGE))
            self.assertEqual(view.flags, f.BUFFER_HOST_READABLE | f.BUFFER_IMMUTABLE | f.BUFFER_PRODUCER_COMPLETE)
            self.assertEqual((view.byte_offset, view.byte_length), (0, len(payload)))
            self.assertGreaterEqual(view.capacity, len(payload))
            self.assertEqual(c.string_at(view.host_base + view.byte_offset, view.byte_length), payload)
            self.assertEqual(LIB.ma_buffer_validate(c.byref(view), 64), f.OK)  # owned storage is 64-byte aligned
            self.assertEqual(LIB.ma_buffer_validate(c.byref(view), 3), f.EINVAL)  # not a power of two
            self.assertEqual(LIB.ma_buffer_validate(None, 8), f.EINVAL)
            for field, value, status in (("struct_size", 8, f.EINVAL), ("abi_version", 2, f.ENOTSUP),
                                         ("byte_length", view.capacity + 1, f.EINVAL), ("release", None, f.EINVAL)):
                broken = f.BufferView.from_buffer_copy(view)
                setattr(broken, field, value)
                self.assertEqual(LIB.ma_buffer_validate(c.byref(broken), 8), status, field)
            # NEVER borrows the immutable CPU export; ALWAYS snapshots it.
            borrowed, copied = f.ImportResult(), f.ImportResult()
            target.check(LIB.ma_buffer_import(target.handle, c.byref(view), f.COPY_NEVER, c.byref(borrowed)))
            self.addCleanup(LIB.ma_buffer_release, borrowed.buffer)
            target.check(LIB.ma_buffer_import(target.handle, c.byref(view), f.COPY_ALWAYS, c.byref(copied)))
            self.addCleanup(LIB.ma_buffer_release, copied.buffer)
            self.assertEqual((borrowed.copied_bytes, borrowed.borrowed_bytes), (0, view.capacity))
            self.assertEqual((copied.copied_bytes, copied.borrowed_bytes), (len(payload), 0))
            self.assertEqual(self.memory(target).borrowed_bytes, view.capacity)
            unchanged = f.ImportResult(17, 41, 42)
            self.assertEqual(LIB.ma_buffer_import(target.handle, c.byref(view), 7, c.byref(unchanged)), f.EINVAL)
            self.assertEqual((unchanged.buffer, unchanged.copied_bytes, unchanged.borrowed_bytes), (17, 41, 42))
            # The export and the borrowed buffer outlive the source handle.
            LIB.ma_buffer_release(handle)
            handle = None
            for imported in (borrowed, copied):
                self.assertEqual(self.data(target, imported.buffer), payload)
            self.assertEqual(c.string_at(view.host_base + view.byte_offset, view.byte_length), payload)
        finally:
            if handle:
                LIB.ma_buffer_release(handle)
            f.release_view(view)


class ArrowBindingTests(BindingCase):
    def setUp(self):
        super().setUp()
        self.context = self.new_context()

    def own(self, kind, handle):
        self.addCleanup(self.context.release, kind, handle)
        return handle

    def column(self, array):
        return self.own("column", self.context.import_array(array, pa.field("v", array.type))[0])

    def chunked(self, chunked):
        return self.own("chunked", self.context.import_chunked(chunked)[0])

    def export(self, handle):
        """A native column, owned by the test, as a PyArrow array."""
        return self.context.export_column(self.own("column", handle))

    def import_table(self, table):
        """table through ma_table_import_stream: one chunk per batch in every column."""
        stream, handle = f.ArrowArrayStream(), c.c_void_p()
        pa.RecordBatchReader.from_batches(table.schema, table.to_batches())._export_to_c(c.addressof(stream))
        try:
            self.context.check(LIB.ma_table_import_stream(self.context.handle, c.byref(stream), None,
                                                          c.byref(handle)))
        finally:
            f.release_export(stream)
        return self.own("table", handle.value)

    def read_table(self, handle):
        stream = f.ArrowArrayStream()
        self.context.check(LIB.ma_table_export_stream(handle, c.byref(stream)))
        try:
            return pa.RecordBatchReader._import_from_c(c.addressof(stream)).read_all()
        finally:
            f.release_export(stream)

    def chunk_offsets(self, handle, count):
        offsets = []
        for index in range(count + 1):
            offset = c.c_int64(-1)
            self.context.check(LIB.ma_chunked_chunk_offset(handle, index, c.byref(offset)))
            offsets.append(offset.value)
        return offsets

    def test_column_and_chunked_factorize_match_dictionary_encode(self):
        values = pa.array(["b", "a", None, "b", "東京", "", "a", None, ""])
        expected = pc.dictionary_encode(values)
        indices = expected.indices.to_pylist()
        chunks = pa.chunked_array([values.slice(0, 4), values.slice(4, 0), values.slice(4)])
        for name, handle in (("ma_column_factorize", self.column(values)),
                             ("ma_chunked_factorize", self.chunked(chunks))):
            with self.subTest(name):
                result = f.FactorizeResult()
                self.context.check(getattr(LIB, name)(self.context.handle, handle, None, f.CPU, c.byref(result)))
                codes, uniques, representatives = map(self.export, (result.codes, result.uniques,
                                                                    result.representatives))
                self.assertEqual(codes.type, pa.int64())
                self.assertEqual(codes.to_pylist(), indices)  # NULL options: FIRST, MASK, BITWISE
                self.assertTrue(uniques.equals(expected.dictionary))
                self.assertEqual(representatives.to_pylist(), first_rows(indices, len(expected.dictionary)))
                self.assertEqual(result.num_uniques, len(expected.dictionary))
        # Explicit options: ranks in sort order (UTF-8 bytes order as code points do), -1 when missing.
        options = f.FactorizeOptions(c.sizeof(f.FactorizeOptions), f.ARROW_ABI_VERSION, f.FACTORIZE_SORTED,
                                     f.NULLS_SENTINEL, f.EQUIVALENCE_BITWISE)
        result, handle = f.FactorizeResult(), self.column(values)
        self.context.check(LIB.ma_column_factorize(self.context.handle, handle, c.byref(options), f.CPU,
                                                   c.byref(result)))
        codes, uniques, _ = map(self.export, (result.codes, result.uniques, result.representatives))
        ranks = {value: rank for rank, value in enumerate(sorted(set(values.drop_null().to_pylist())))}
        self.assertEqual(codes.to_pylist(), [-1 if value is None else ranks[value] for value in values.to_pylist()])
        self.assertEqual(uniques.to_pylist(), sorted(ranks))
        untouched = f.FactorizeResult(None, None, None, -5)
        self.assertEqual(LIB.ma_column_factorize(self.context.handle, handle, None, f.GPU, c.byref(untouched)),
                         f.ENOTSUP)  # factorization has no GPU route
        self.assertEqual(untouched.num_uniques, -5)

    def test_table_factorize_matches_first_occurrence_tuples(self):
        table = pa.table({"k": pa.array([1, 2, None, 1, 2, 1, 2], pa.int64()),
                          "s": ["x", "y", "x", "x", None, "x", "y"], "other": [0.5] * 7})
        handle = self.import_table(table)
        result, columns = f.TableFactorizeResult(), (c.c_int64 * 2)(0, 1)
        self.context.check(LIB.ma_table_factorize(self.context.handle, handle, columns, 2, None, f.CPU,
                                                  c.byref(result)))
        self.own("table", result.uniques)
        codes, representatives = self.export(result.codes), self.export(result.representatives)
        seen, expected = {}, []
        for row in zip(table["k"].to_pylist(), table["s"].to_pylist()):
            expected.append(None if None in row else seen.setdefault(row, len(seen)))
        self.assertEqual(codes.to_pylist(), expected)
        self.assertEqual(representatives.to_pylist(), first_rows(expected, len(seen)))
        self.assertEqual(result.num_uniques, len(seen))
        uniques = self.read_table(result.uniques)
        self.assertTrue(uniques.equals(table.select(["k", "s"]).take(representatives)))

    def test_dictionary_encode_decode_round_trips(self):
        values = pa.array(["b", None, "a", "b", "東京", "a"])
        expected = pc.dictionary_encode(values)
        encoded, decoded = c.c_void_p(), c.c_void_p()
        self.context.check(LIB.ma_column_dictionary_encode(self.context.handle, self.column(values), None, f.CPU,
                                                           c.byref(encoded)))
        actual = self.export(encoded.value)
        self.assertEqual(actual.type, pa.dictionary(pa.int32(), pa.string()))
        self.assertEqual(actual.indices.to_pylist(), expected.indices.to_pylist())
        self.assertTrue(actual.dictionary.equals(expected.dictionary))
        self.context.check(LIB.ma_column_dictionary_decode(self.context.handle, encoded.value, f.CPU,
                                                           c.byref(decoded)))
        self.assertTrue(self.export(decoded.value).equals(values))
        # Chunked: one output chunk per input chunk, empty ones included, sharing one dictionary.
        chunks = pa.chunked_array([values.slice(0, 2), values.slice(2, 0), values.slice(2)])
        self.context.check(LIB.ma_chunked_dictionary_encode(self.context.handle, self.chunked(chunks), None, f.CPU,
                                                            c.byref(encoded)))
        actual = self.context.export_chunked(self.own("chunked", encoded.value))
        self.assertEqual([len(chunk) for chunk in actual.chunks], [2, 0, 4])
        self.assertEqual(pa.concat_arrays([chunk.indices for chunk in actual.chunks]).to_pylist(),
                         expected.indices.to_pylist())
        self.assertTrue(all(chunk.dictionary.equals(expected.dictionary) for chunk in actual.chunks))
        self.context.check(LIB.ma_chunked_dictionary_decode(self.context.handle, encoded.value, f.CPU,
                                                            c.byref(decoded)))
        round_trip = self.context.export_chunked(self.own("chunked", decoded.value))
        self.assertTrue(round_trip.equals(chunks))
        self.assertEqual([len(chunk) for chunk in round_trip.chunks], [2, 0, 4])
        # Table: the listed column is encoded, the others are shared.
        table = pa.table({"s": values, "n": pa.array(range(6), pa.int64())}, metadata={b"origin": b"bindings"})
        listed = (c.c_int64 * 1)(0)
        self.context.check(LIB.ma_table_dictionary_encode(self.context.handle, self.import_table(table), listed, 1,
                                                          None, f.CPU, c.byref(encoded)))
        as_arrow = self.read_table(self.own("table", encoded.value))
        self.assertEqual(as_arrow.schema.field("s").type, pa.dictionary(pa.int32(), pa.string()))
        self.assertTrue(as_arrow["n"].equals(table["n"]))
        self.context.check(LIB.ma_table_dictionary_decode(self.context.handle, encoded.value, listed, 1, f.CPU,
                                                          c.byref(decoded)))
        self.assertTrue(self.read_table(self.own("table", decoded.value)).equals(table, check_metadata=True))

    def test_chunked_streams_round_trip(self):
        schema = pa.schema([pa.field("id", pa.int64()), pa.field("name", pa.string())], metadata={b"k": b"v\x00"})
        batches = [pa.record_batch([[1, 2], ["a", None]], schema=schema),
                   pa.record_batch([pa.array([], pa.int64()), pa.array([], pa.string())], schema=schema),
                   pa.record_batch([[3, None, 5], ["東京", "", "c"]], schema=schema)]

        def reader_stream():
            stream = f.ArrowArrayStream()
            pa.RecordBatchReader.from_batches(schema, batches)._export_to_c(c.addressof(stream))
            return stream

        # Record batches in through RecordBatchReader._export_to_c, out through _import_from_c.
        stream, handle = reader_stream(), c.c_void_p()
        try:
            self.context.check(LIB.ma_chunked_import_stream(self.context.handle, c.byref(stream), None,
                                                            c.byref(handle)))
        finally:
            f.release_export(stream)
        self.own("chunked", handle.value)
        self.assertEqual(self.chunk_offsets(handle.value, 3), [0, 2, 2, 5])
        offset = c.c_int64(-1)
        self.assertEqual(LIB.ma_chunked_chunk_offset(handle.value, 4, c.byref(offset)), f.EINVAL)
        exported = f.ArrowArrayStream()
        self.context.check(LIB.ma_chunked_export_stream(handle.value, c.byref(exported)))
        try:
            received = list(pa.RecordBatchReader._import_from_c(c.addressof(exported)))
        finally:
            f.release_export(exported)
        self.assertEqual([len(batch) for batch in received], [2, 0, 3])
        for actual, expected in zip(received, batches):
            self.assertTrue(actual.equals(expected))
            self.assertTrue(actual.schema.equals(schema, check_metadata=True))
        # Import options bound the stream; exceeding max_rows publishes nothing.
        options = f.ArrowImportOptions(c.sizeof(f.ArrowImportOptions), f.ARROW_ABI_VERSION, f.COPY_AUTO, 0, 1 << 20, 4)
        stream, untouched = reader_stream(), c.c_void_p(0x1212)
        try:
            status = LIB.ma_chunked_import_stream(self.context.handle, c.byref(stream), c.byref(options),
                                                  c.byref(untouched))
        finally:
            f.release_export(stream)
        self.assertEqual((status, untouched.value), (f.EOOM, 0x1212))
        # A plain chunked column through the PyCapsule stream protocol, both ways.
        plain = pa.chunked_array([[1, None], [], [3, 4, 5]], pa.int64())
        capsule = plain.__arrow_c_stream__()
        pointer = c.cast(_capsule_pointer(capsule, STREAM_CAPSULE), c.POINTER(f.ArrowArrayStream))
        self.context.check(LIB.ma_chunked_import_stream(self.context.handle, pointer, None, c.byref(handle)))
        del capsule  # the caller keeps and releases its stream
        self.own("chunked", handle.value)
        self.context.check(LIB.ma_chunked_export_stream(handle.value, c.byref(exported)))
        try:
            round_trip = pa.ChunkedArray._import_from_c_capsule(_capsule_new(c.addressof(exported), STREAM_CAPSULE,
                                                                             None))
        finally:
            f.release_export(exported)  # a no-op once PyArrow moved the stream
        self.assertTrue(round_trip.equals(plain))
        self.assertEqual([len(chunk) for chunk in round_trip.chunks], [2, 0, 3])

    def test_counted_stream_import_snapshots_sliced_mutable_buffers(self):
        values = np.arange(12, dtype=np.int64)
        validity = np.array([0b11011011, 0b00001111], dtype=np.uint8)
        original = pa.Array.from_buffers(pa.int64(), 12, [pa.py_buffer(validity), pa.py_buffer(values)])
        source = pa.chunked_array([original.slice(0, 0), original.slice(3, 3),
                                   original.slice(6, 4), original.slice(12, 0)])
        expected = pa.chunked_array([pa.array(chunk.to_pylist(), pa.int64()) for chunk in source.chunks])
        capsule = source.__arrow_c_stream__()
        pointer = c.cast(_capsule_pointer(capsule, STREAM_CAPSULE), c.POINTER(f.ArrowArrayStream))
        handle, copied = c.c_void_p(), c.c_uint64(0xabcdef)
        self.addCleanup(lambda: self.context.release("chunked", handle.value))
        self.context.check(LIB.ma_chunked_import_stream_with_copy_count(
            self.context.handle, pointer, None, c.byref(handle), c.byref(copied)))
        self.assertTrue(pointer.contents.release)  # caller still owns the stream
        self.assertEqual(copied.value, 7 * 8 + 1)  # one normalized nullable chunk bitmap
        del capsule
        values[:] = -123
        validity[:] = 0
        result = self.context.export_chunked(handle.value, pa.int64())
        self.assertTrue(result.equals(expected))
        self.assertEqual([len(chunk) for chunk in result.chunks], [0, 3, 4, 0])
        self.assertEqual(result.chunk(1).buffers()[0].to_pybytes(), b"\x03")
        # A new capsule over this context's retained exports reports no copies.
        capsule = result.__arrow_c_stream__()
        pointer = c.cast(_capsule_pointer(capsule, STREAM_CAPSULE), c.POINTER(f.ArrowArrayStream))
        retained, retained_bytes = c.c_void_p(), c.c_uint64(0xabcdef)
        self.addCleanup(lambda: self.context.release("chunked", retained.value))
        self.context.check(LIB.ma_chunked_import_stream_with_copy_count(
            self.context.handle, pointer, None, c.byref(retained), c.byref(retained_bytes)))
        self.assertEqual(retained_bytes.value, 0)
        del capsule
        self.assertTrue(self.context.export_chunked(retained.value, pa.int64()).equals(expected))

    def test_table_streams_schema_and_ranges(self):
        schema = pa.schema([pa.field("a", pa.int64(), metadata={b"k": b"\x00"}), pa.field("b", pa.string())],
                           metadata={b"table": b"independent chunks"})
        table = pa.Table.from_arrays([pa.chunked_array([[1, 2, 3], [], [4, None], [6]], pa.int64()),
                                      pa.chunked_array([["a"], ["b", "cc", "", "d"], [], ["e"]])], schema=schema)
        imported = self.import_table(table)
        self.assertTrue(self.read_table(imported).equals(table, check_metadata=True))
        exported = f.ArrowSchema()
        self.context.check(LIB.ma_table_export_schema(imported, c.byref(exported)))
        try:
            self.assertTrue(pa.Schema._import_from_c(c.addressof(exported)).equals(schema, check_metadata=True))
        finally:
            f.release_export(exported)
        # Aligned ranges: the nonempty intervals between every column's chunk boundaries.
        columns = [self.chunked(column) for column in table.columns]
        native = self.own("table", self.context.table_create(columns, table.num_rows))
        starts = [np.concatenate(([0], np.cumsum([len(chunk) for chunk in column.chunks]))).tolist()
                  for column in table.columns]
        edges = sorted({edge for column in starts for edge in column})
        info = f.TableInfo(c.sizeof(f.TableInfo), 1)
        self.context.check(LIB.ma_table_get_info(native, c.byref(info)))
        self.assertEqual(info.num_ranges, len(edges) - 1)
        for index in range(info.num_ranges):
            start, length = c.c_int64(-1), c.c_int64(-1)
            chunks, offsets = (c.c_int64 * 2)(), (c.c_int64 * 2)()
            self.context.check(LIB.ma_table_get_range(native, index, c.byref(start), c.byref(length), chunks, offsets))
            self.assertEqual((start.value, length.value), (edges[index], edges[index + 1] - edges[index]))
            for column, running in enumerate(starts):
                chunk = bisect.bisect_right(running, start.value) - 1
                self.assertEqual((chunks[column], offsets[column]), (chunk, start.value - running[chunk]))
        start, length = c.c_int64(-1), c.c_int64(-1)
        self.context.check(LIB.ma_table_get_range(native, 0, c.byref(start), c.byref(length), None, None))
        self.assertEqual((start.value, length.value), (0, edges[1]))
        self.assertEqual(LIB.ma_table_get_range(native, info.num_ranges, c.byref(start), c.byref(length), None, None),
                         f.EINVAL)

    def test_column_invert_permutation_matches_pyarrow(self):
        indices = pa.array([2, 0, None, 3], pa.int64())
        handle = self.column(indices)
        expected = pc.inverse_permutation(indices)  # equal to PyArrow when no index repeats
        for mode in (f.CPU, f.AUTO) + ((f.GPU,) if self.context.metal else ()):
            with self.subTest(mode=mode):
                out = c.c_void_p()
                self.context.check(LIB.ma_column_invert_permutation(self.context.handle, handle, mode, c.byref(out)))
                actual = self.export(out.value)
                self.assertEqual((actual.type, actual.to_pylist()), (indices.type, expected.to_pylist()))
        repeated, out = self.column(pa.array([1, 1], pa.int32())), c.c_void_p(0x77)
        self.assertEqual(LIB.ma_column_invert_permutation(self.context.handle, repeated, f.CPU, c.byref(out)),
                         f.EINVAL)
        self.assertEqual(out.value, 0x77)


def segment_reference(offsets, values, valid, op, min_count, dtype):
    """Exact per-segment results (zero when null) and the validity mask."""
    out, keep = [], []
    for begin, end in zip(offsets[:-1].tolist(), offsets[1:].tolist()):
        chosen = [int(value) for value, ok in zip(values[begin:end], valid[begin:end]) if ok]
        null = (op != "sum" and not chosen) or len(chosen) < min_count
        keep.append(not null)
        out.append(0 if null or not chosen else {"sum": sum, "min": min, "max": max}[op](chosen))
    return np.array(out, dtype), np.array(keep)


class PrimitiveTests(BindingCase):
    def setUp(self):
        super().setUp()
        # Poisoned storage: bytes a route promises to write but does not read 0xA5.
        self.context = self.new_context(flags=f.POISON_UNWRITTEN, limit=1 << 32)
        self.rng = np.random.default_rng(20261104)

    def assertSame(self, actual, expected):
        """Equal structure, dtypes and bytes (floats compare by bit pattern)."""
        if isinstance(expected, tuple):
            self.assertEqual((type(actual), len(actual)), (type(expected), len(expected)))
            for left, right in zip(actual, expected):
                self.assertSame(left, right)
        elif expected is None:
            self.assertIsNone(actual)
        else:
            self.assertEqual((actual.dtype, actual.shape), (expected.dtype, expected.shape))
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def balanced(self, baseline):
        end = self.memory(self.context)
        self.assertEqual((end.owned_bytes, end.reserved_bytes, end.allocation_count),
                         (baseline.owned_bytes, 0, baseline.allocation_count), "a native handle was left behind")

    def routes(self, call):
        """call(execution) on the CPU, under AUTO and, with Metal storage, forced
        on the GPU: equal results, GPU counters moved by the GPU route only, no
        handle left behind. Returns the CPU result."""
        baseline, before = self.memory(self.context), self.counters(self.context).gpu_operations
        cpu = call("cpu")
        self.assertSame(call("auto"), cpu)
        self.assertEqual(self.counters(self.context).gpu_operations, before)
        if self.context.metal:
            self.assertSame(call("gpu"), cpu)
            self.assertEqual(self.counters(self.context).gpu_operations, before + 1)
        self.balanced(baseline)
        return cpu

    def rejected(self, call, status, message):
        """Every route raises NativeError with status and the context's message,
        and releases what it uploaded."""
        baseline = self.memory(self.context)
        for mode in ("cpu", "auto") + (("gpu",) if self.context.metal else ()):
            with self.subTest(mode=mode):
                with self.assertRaises(NativeError) as raised:
                    call(mode)
                self.assertEqual((raised.exception.status, str(raised.exception)),
                                 (status, f"metal-arrow status {status}: {message}"))
        self.balanced(baseline)

    def test_take_matches_numpy_with_validity(self):
        for dtype in (np.int8, np.uint16, np.float32, np.float64, np.dtype("V16")):
            with self.subTest(dtype=str(np.dtype(dtype))):
                width, n, m = np.dtype(dtype).itemsize, 777, 5000
                raw = self.rng.integers(0, 256, (n, width), dtype=np.uint8)  # NaN payloads included
                values = raw.reshape(-1).view(dtype)
                valid, indices = self.rng.random(n) < 0.8, self.rng.integers(0, n, m, dtype=np.int64)
                index_valid = self.rng.random(m) < 0.9
                payload, mask = self.routes(lambda mode: primitives.take(
                    values, indices, valid, index_valid, context=self.context, execution=mode))
                keep = valid[indices] & index_valid
                expected = raw[indices]
                expected[~keep] = 0  # null rows hold zero payload
                self.assertEqual(payload.dtype, values.dtype)
                self.assertEqual(payload.tobytes(), expected.tobytes())
                np.testing.assert_array_equal(mask, keep)
                payload, mask = self.routes(lambda mode: primitives.take(values, indices, context=self.context,
                                                                         execution=mode))
                self.assertIsNone(mask)
                self.assertEqual(payload.tobytes(), raw[indices].tobytes())
        self.rejected(lambda mode: primitives.take(np.arange(3, dtype=np.int32), [0, 3], context=self.context,
                                                   execution=mode),
                      f.EINVAL, "take index is negative or outside the logical source range")

    def test_exclusive_scan_matches_cumsum_and_rejects_overflow(self):
        for n in (0, 1, 1000, 4097):
            values = self.rng.integers(0, 1 << 40, n, dtype=np.uint64)
            exact = np.concatenate(([0], np.cumsum(values, dtype=np.uint64))).astype(np.uint64)
            for total in (False, True):
                out = self.routes(lambda mode: primitives.exclusive_scan_u64(values, total, context=self.context,
                                                                             execution=mode))
                self.assertSame(out, exact[:n + total])
        self.rejected(lambda mode: primitives.exclusive_scan_u64([(1 << 64) - 1, 1], True, context=self.context,
                                                                 execution=mode),
                      f.EOVERFLOW, "uint64 scan total overflow")

    def test_sort_pairs_is_a_stable_argsort(self):
        for dtype, bits in ((np.uint32, 32), (np.uint32, 12), (np.uint64, 64), (np.uint64, 40)):
            with self.subTest(dtype=np.dtype(dtype).name, bits=bits):
                keys = self.rng.integers(0, 1 << bits, 5000, dtype=np.uint64).astype(dtype)
                keys[self.rng.integers(0, 5000, 1500)] = keys[0]  # many ties
                order = np.argsort(keys, kind="stable")
                sorted_keys, positions = self.routes(lambda mode: primitives.sort_pairs(
                    keys, key_bits=bits, context=self.context, execution=mode))
                self.assertSame(sorted_keys, keys[order])
                self.assertSame(positions, order.astype(np.uint64))
                payload = self.rng.integers(0, 1 << 16, 5000, dtype=np.uint16)
                _, moved = self.routes(lambda mode: primitives.sort_pairs(keys, payload, bits, context=self.context,
                                                                          execution=mode))
                self.assertSame(moved, payload[order])
        self.rejected(lambda mode: primitives.sort_pairs(np.array([1, 1 << 12], np.uint64), key_bits=12,
                                                         context=self.context, execution=mode),
                      f.EINVAL, "sort key has bits above key_bits")

    def test_sort_positions_are_stable_both_ways(self):
        keys = self.rng.integers(0, 50, 3000, dtype=np.uint32)
        for ascending in (True, False):
            for width in (4, 8):
                for bits in (None, 6):
                    ranked = keys.astype(np.int64) * (1 if ascending else -1)
                    out = self.routes(lambda mode: primitives.sort_positions(
                        keys, bits, ascending, width, context=self.context, execution=mode))
                    self.assertSame(out, np.argsort(ranked, kind="stable").astype(UNSIGNED[width]))
        self.rejected(lambda mode: primitives.sort_positions(keys, 8, True, 2, context=self.context, execution=mode),
                      f.EINVAL, "sort position width must be 4 or 8")

    def test_histogram_matches_bincount(self):
        for width in (4, 8):
            for count_width in (4, 8):
                keys = self.rng.integers(0, 300, 10000, dtype=np.uint64).astype(UNSIGNED[width])
                keys[self.rng.random(10000) < 0.5] = 7  # a hub
                out = self.routes(lambda mode: primitives.histogram(keys, 300, count_width, context=self.context,
                                                                    execution=mode))
                self.assertSame(out, np.bincount(keys.astype(np.int64), minlength=300).astype(UNSIGNED[count_width]))
        self.rejected(lambda mode: primitives.histogram(np.array([0, 5], np.uint32), 5, context=self.context,
                                                        execution=mode),
                      f.EINVAL, "histogram key is outside the bin count")

    def test_gather_moves_exact_bytes(self):
        for dtype in (np.uint8, np.int16, np.float32, np.complex128):
            for index_dtype in (np.uint32, np.uint64):
                values = self.rng.integers(0, 256, 1234 * np.dtype(dtype).itemsize, dtype=np.uint8).view(dtype)
                indices = self.rng.integers(0, 1234, 7000).astype(index_dtype)
                out = self.routes(lambda mode: primitives.gather(values, indices, context=self.context,
                                                                 execution=mode))
                self.assertSame(out, values[indices])
        self.rejected(lambda mode: primitives.gather(np.arange(5, dtype=np.int32), np.array([0, 5], np.uint64),
                                                     context=self.context, execution=mode),
                      f.EINVAL, "gather index is outside the source range")

    def test_invert_permutation_matches_numpy(self):
        for dtype in (np.uint32, np.uint64):
            permutation = self.rng.permutation(10007).astype(dtype)
            expected = np.empty_like(permutation)
            expected[permutation] = np.arange(len(permutation), dtype=dtype)
            out = self.routes(lambda mode: primitives.invert_permutation(permutation, context=self.context,
                                                                         execution=mode))
            self.assertSame(out, expected)
        self.rejected(lambda mode: primitives.invert_permutation(np.array([1, 1, 7], np.uint32), context=self.context,
                                                                 execution=mode),
                      f.EINVAL, "permutation repeats an entry")

    def test_segment_boundaries_compare_bytes(self):
        for width in (1, 2, 4, 8, 16):
            symbols = np.repeat(self.rng.integers(0, 3, 400), self.rng.integers(1, 5, 400))
            raw = np.zeros((len(symbols), width), np.uint8)
            raw[:, -1] = symbols
            keys = raw.reshape(-1).view(UNSIGNED.get(width, np.dtype("V16")))
            out = self.routes(lambda mode: primitives.segment_boundaries(keys, context=self.context, execution=mode))
            starts = [i for i in range(len(symbols)) if i == 0 or symbols[i] != symbols[i - 1]] + [len(symbols)]
            self.assertSame(out, np.array(starts, np.uint64))
        floats = np.array([0.0, -0.0, -0.0, np.nan, np.nan, 1.0], np.float32)
        floats.view(np.uint32)[4] = 0x7FC00001  # another NaN payload
        out = self.routes(lambda mode: primitives.segment_boundaries(floats, context=self.context, execution=mode))
        self.assertEqual(out.tolist(), [0, 1, 3, 4, 5, 6])  # NaN payloads and signed zeros differ

    def test_segment_reduce_matches_exact_integers_and_float_order(self):
        offsets = np.array([0, 0, 3, 64, 64, 200, 451, 500], np.uint64)
        valid = self.rng.random(500) < 0.7
        for dtype in (np.int32, np.int64, np.uint32, np.uint64):
            info = np.iinfo(dtype)
            values = self.rng.integers(max(info.min, -(1 << 40)), min(info.max, 1 << 40), 500).astype(dtype)
            result = np.int64 if info.min else np.uint64  # integer sums widen to 64 bits
            for op in ("sum", "min", "max"):
                for min_count, validity in ((0, None), (0, valid), (3, valid)):
                    with self.subTest(dtype=np.dtype(dtype).name, op=op, min_count=min_count):
                        mask = np.ones(500, bool) if validity is None else validity
                        expected, keep = segment_reference(offsets, values, mask, op, min_count,
                                                           result if op == "sum" else dtype)
                        out, out_valid = self.routes(lambda mode: primitives.segment_reduce(
                            offsets, values, op, validity, min_count, context=self.context, execution=mode))
                        self.assertSame(out, expected)
                        self.assertSame(out_valid, None if keep.all() else keep)
        decreasing = np.array([0, 3, 2], np.uint64)
        self.rejected(lambda mode: primitives.segment_reduce(decreasing, np.arange(3, dtype=np.int32),
                                                             context=self.context, execution=mode),
                      f.EINVAL, "segment offsets decrease")
        # float32 sums of at most 64 values are one tree block: -0.0 plus the values left to right.
        values = self.rng.standard_normal(200).astype(np.float32)
        bounds = np.array([0, 10, 10, 74, 138, 200], np.uint64)
        expected = []
        for begin, end in zip(bounds[:-1], bounds[1:]):
            total = np.float32(0.0 if begin == end else -0.0)  # empty sums are +0.0
            for value in values[begin:end]:
                total = np.float32(total + value)
            expected.append(total)
        out = primitives.segment_reduce(bounds, values, context=self.context, execution="cpu")
        self.assertSame(out, (np.array(expected, np.float32), None))
        self.assertSame(primitives.segment_reduce(bounds, values, context=self.context, execution="auto"), out)
        if self.context.metal:
            with self.assertRaises(NativeError) as raised:
                primitives.segment_reduce(bounds, values, context=self.context, execution="gpu")
            self.assertEqual(raised.exception.status, f.ENOTSUP)

    def test_symmetrize_coo_matches_reference(self):
        vertices = 40
        for width in (4, 8):
            for id_width in (4, 8):
                rows = self.rng.integers(0, vertices, 3000).astype(UNSIGNED[width])
                columns = self.rng.integers(0, vertices, 3000).astype(UNSIGNED[width])
                loops = self.rng.random(3000) < 0.15
                columns[loops] = rows[loops]
                weights = self.rng.standard_normal(3000).astype(np.float32)
                out = self.routes(lambda mode: primitives.symmetrize_coo(rows, columns, vertices, weights,
                                                                         id_width=id_width, context=self.context,
                                                                         execution=mode))
                ids = np.repeat(np.arange(3000), np.where(rows == columns, 1, 2))
                second = np.zeros(len(ids), bool)
                second[1:] = ids[1:] == ids[:-1]
                self.assertSame(out, primitives.Coo(np.where(second, columns[ids], rows[ids]).astype(rows.dtype),
                                                    np.where(second, rows[ids], columns[ids]).astype(rows.dtype),
                                                    weights[ids], ids.astype(UNSIGNED[id_width])))
        rows, columns = np.array([0, 1, 2, 2], np.uint32), np.array([1, 1, 0, 2], np.uint32)
        self.assertEqual(len(primitives.symmetrize_coo(rows, columns, 3, max_entries=6, context=self.context).rows), 6)
        self.rejected(lambda mode: primitives.symmetrize_coo(rows, columns, 3, max_entries=5, context=self.context,
                                                             execution=mode),
                      f.EOVERFLOW, "symmetrized entry count exceeds max_entries")
        self.rejected(lambda mode: primitives.symmetrize_coo(rows, columns, 2, context=self.context, execution=mode),
                      f.EINVAL, "edge endpoint is outside the vertex count")

    def test_coo_to_csr_is_a_stable_counting_fill(self):
        num_rows, num_columns = 300, 1 << 16
        for row_width, column_width in ((4, 4), (8, 4)):
            rows = self.rng.integers(0, num_rows, 5000)
            rows[self.rng.random(5000) < 0.3] = num_rows - 1  # a hub row
            rows = rows.astype(UNSIGNED[row_width])
            columns = self.rng.integers(0, num_columns, 5000).astype(UNSIGNED[column_width])
            values = self.rng.integers(0, 1 << 16, 5000, dtype=np.uint16)
            order = np.argsort(rows, kind="stable")
            offsets = np.concatenate(([0], np.cumsum(np.bincount(rows.astype(np.int64), minlength=num_rows))))
            for offset_width, position_width in ((4, 4), (8, 0), (8, 8)):
                with self.subTest(rows=row_width, offsets=offset_width, positions=position_width):
                    out = self.routes(lambda mode: primitives.coo_to_csr(
                        rows, columns, num_rows, num_columns, values, offset_width, position_width,
                        context=self.context, execution=mode))
                    self.assertSame(out, primitives.Csr(
                        offsets.astype(UNSIGNED[offset_width]), columns[order], values[order],
                        order.astype(UNSIGNED[position_width]) if position_width else None))
        self.rejected(lambda mode: primitives.coo_to_csr(np.array([0, 3], np.uint32), np.array([0, 0], np.uint32), 3, 4,
                                                         context=self.context, execution=mode),
                      f.EINVAL, "CSR row key is outside the row count")

    def test_integer_options_reject_out_of_range_values_before_ctypes(self):
        keys = np.array([0], np.uint32)
        cases = [
            (primitives.sort_pairs, (keys,), {}, {"key_bits": 32}),
            (primitives.sort_positions, (keys,), {}, {"key_bits": 32, "position_width": 32}),
            (primitives.histogram, (keys,), {"bins": 1}, {"bins": 64, "count_width": 32}),
            (primitives.segment_reduce, ([0, 1], keys), {}, {"min_count": 64}),
            (primitives.symmetrize_coo, (keys, keys), {"vertices": 1},
             {"vertices": 64, "max_entries": 64, "id_width": 32}),
            (primitives.coo_to_csr, (keys, keys), {"num_rows": 1, "num_columns": 1},
             {"num_rows": 64, "num_columns": 64, "offset_width": 32, "position_width": 32}),
        ]
        for function, args, defaults, widths in cases:
            for name, bits in widths.items():
                for bad in (-1, 1 << bits):
                    with self.subTest(function=function.__name__, name=name, value=bad):
                        with self.assertRaisesRegex(OverflowError, name):
                            function(*args, **(defaults | {name: bad}), context=self.context)

        with self.assertRaises(TypeError):
            primitives.histogram(keys, bins=1.5, context=self.context)
        out = primitives.symmetrize_coo(keys, keys, vertices=np.uint64(2**64 - 1),
                                        id_width=np.int32(4), context=self.context)
        self.assertSame(out.ids, keys)

    def test_default_context_execution_and_argument_checks(self):
        keys = np.array([1, 0, 1, 1], np.uint32)
        before = self.counters(self.context).gpu_operations
        self.assertSame(primitives.histogram(keys, 2, context=self.context), np.array([1, 3], np.uint64))
        self.assertEqual(self.counters(self.context).gpu_operations, before + self.context.metal)  # default route
        # Inputs become contiguous, native-endian storage.
        self.assertSame(primitives.gather(np.array([1, 2, 3], ">i4")[::-1], np.array([0], np.uint32),
                                          context=self.context), np.array([3], np.int32))
        with self.assertRaises(ValueError):
            primitives.histogram(keys, 2, context=self.context, execution="metal")
        with self.assertRaises(ValueError):
            primitives.gather(np.zeros((2, 2), np.uint32), np.array([0], np.uint32), context=self.context)
        with self.assertRaisesRegex(ValueError, "values must be one-dimensional"):
            primitives.gather(np.uint32(7), np.array([0], np.uint32), context=self.context)
        with self.assertRaises(TypeError):
            primitives.gather(np.array([None, 1], dtype=object), np.array([0], np.uint32), context=self.context)
        with self.assertRaises(TypeError):
            primitives.segment_reduce(np.array([0, 1], np.uint64), np.array([1], np.int16), context=self.context)
        cpu = self.new_context(f.CPU_STORAGE)  # CPU storage has no GPU route
        with self.assertRaises(NativeError) as raised:
            primitives.histogram(keys, 2, context=cpu, execution="gpu")
        self.assertEqual(raised.exception.status, f.ENOTSUP)
        self.assertEqual(self.memory(cpu).allocation_count, 0)
        # Without a context the shared one serves, on its default route. A
        # CPU-only core must give it CPU storage, which it can allocate.
        shared = get_context()
        self.assertEqual(shared.metal, METAL)
        before = shared.counters()["gpu_operations"]
        self.assertSame(primitives.histogram(keys, 2), np.array([1, 3], np.uint64))
        self.assertEqual(shared.counters()["gpu_operations"], before + shared.metal)


if __name__ == "__main__":
    unittest.main()
