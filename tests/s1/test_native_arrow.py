"""PyArrow consumers/oracles for the native Arrow C Data/Stream boundary.

Build the S1 shared core or set MA_S1_LIBRARY. These tests invoke the native C
ABI directly; PyArrow is neither a native dependency nor an execution fallback.
MA_S1_ARROW_STORAGE=metal explicitly exercises CPU-readable shared Metal storage;
MA_S1_POISON=1 poisons unwritten output bytes in every context.
"""

import ctypes as c
from decimal import Decimal
import gc
import os
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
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


class MemoryInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                *[(name, c.c_uint64) for name in (
                    "limit", "owned", "borrowed", "reserved", "cached", "scratch",
                    "external", "total", "peak", "allocation_count")],
                ("external_accounting_complete", c.c_uint32), ("reserved_word", c.c_uint32)]


class ArrowSchema(c.Structure):
    pass


class ArrowArray(c.Structure):
    pass


class ArrowArrayStream(c.Structure):
    pass


ArrowSchema._fields_ = [
    ("format", c.c_char_p), ("name", c.c_char_p), ("metadata", c.c_void_p),
    ("flags", c.c_int64), ("n_children", c.c_int64),
    ("children", c.POINTER(c.POINTER(ArrowSchema))), ("dictionary", c.POINTER(ArrowSchema)),
    ("release", c.c_void_p), ("private_data", c.c_void_p),
]
ArrowArray._fields_ = [
    ("length", c.c_int64), ("null_count", c.c_int64), ("offset", c.c_int64),
    ("n_buffers", c.c_int64), ("n_children", c.c_int64), ("buffers", c.POINTER(c.c_void_p)),
    ("children", c.POINTER(c.POINTER(ArrowArray))), ("dictionary", c.POINTER(ArrowArray)),
    ("release", c.c_void_p), ("private_data", c.c_void_p),
]
ArrowArrayStream._fields_ = [
    ("get_schema", c.c_void_p), ("get_next", c.c_void_p), ("get_last_error", c.c_void_p),
    ("release", c.c_void_p), ("private_data", c.c_void_p),
]


def release(value):
    """Release a still-owned C export; consumed exports are already inert."""
    if value.release:
        c.CFUNCTYPE(None, c.POINTER(type(value)))(value.release)(c.byref(value))


class Producer:
    """Keep real PyArrow exported structs and optional callback counters alive."""

    def __init__(self, value, field=None, count_releases=False):
        self.array, self.schema = ArrowArray(), ArrowSchema()
        self.calls = {"array": 0, "schema": 0}
        self.callbacks = []
        value._export_to_c(c.addressof(self.array))
        try:
            schema = field if field is not None else (
                value.schema if isinstance(value, pa.RecordBatch) else pa.field("", value.type))
            schema._export_to_c(c.addressof(self.schema))
        except BaseException:
            release(self.array)
            raise
        if count_releases:
            self._count("array", self.array)
            self._count("schema", self.schema)

    def _count(self, name, value):
        callback_type = c.CFUNCTYPE(None, c.POINTER(type(value)))
        original = callback_type(value.release)

        @callback_type
        def counted(pointer):
            self.calls[name] += 1
            original(pointer)

        self.callbacks.extend([original, counted])
        value.release = c.cast(counted, c.c_void_p).value

    def close(self):
        release(self.array)
        release(self.schema)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def pandas_fixture():
    index = pd.MultiIndex.from_arrays(
        [["東京", "東京", "Zürich", "東京"], [2, 2, 9, 1]], names=["city", "sample"])
    frame = pd.DataFrame({
        "category": pd.Categorical(["b", "a", None, "b"],
                                    categories=["b", "a", "unused"], ordered=True),
        "nullable": pd.array([1, None, 3, 4], dtype="Int64"),
        "when": pd.date_range("2024-03-01", periods=4, tz="Asia/Tokyo"),
        "text": pd.array(["東京", "e\u0301", "", None], dtype=pd.ArrowDtype(pa.large_string())),
        "numeric": np.array([-0.0, 1.5, 2.25, 7.0], dtype=np.float64),
    }, index=index)
    table = pa.Table.from_pandas(frame, preserve_index=True)
    metadata = dict(table.schema.metadata or {})
    metadata[b"binary\x00key"] = b"schema\x00value\xff"
    table = table.replace_schema_metadata(metadata)
    return frame, table.to_batches()[0]


def nested_fixture():
    coordinates = pa.list_(pa.field("xy", pa.float64(), nullable=False,
                                    metadata={b"axes": b"x\x00y"}), 2)
    rings = pa.list_(pa.field("vertices", coordinates, nullable=False))
    polygons = pa.list_(pa.field("rings", rings, nullable=False))
    square = [[[0.0, -0.0], [2.0, 0.0], [2.0, 2.0], [0.0, -0.0]]]
    triangle = [[[5.0, 5.0], [6.0, 5.0], [5.0, 6.0], [5.0, 5.0]]]
    geometry = pa.array([square, None, [], square, triangle, None], type=polygons).slice(1, 4)
    geo_field = pa.field("geometry", polygons, metadata={
        b"ARROW:extension:name": b"geoarrow.polygon",
        b"ARROW:extension:metadata": b'{"crs":"EPSG:4326","edges":"planar"}',
        b"binary": b"metadata\x00preserved",
    })
    attributes = pa.StructArray.from_arrays(
        [pa.array([1, 2, 3, 4], type=pa.int32()),
         pa.array(["東京", None, "", "coast"], type=pa.large_string())],
        fields=[pa.field("id", pa.int32(), nullable=False),
                pa.field("label", pa.large_string(), metadata={b"encoding": b"UTF-8"})])
    schema = pa.schema([geo_field, pa.field("attributes", attributes.type)],
                       metadata={b"geo": b"fixture", b"nul": b"a\x00b"})
    return pa.RecordBatch.from_arrays([geometry, attributes], schema=schema)


def primitive_fixtures():
    fixtures = [
        pa.array([True, False, None, True, False, True, None, False, True, True, False]).slice(3, 7),
        pa.array([-99, 0, None, -(1 << 63), (1 << 63) - 1, 7], type=pa.int64()).slice(1, 5),
        pa.array([0, None, (1 << 64) - 1, 3], type=pa.uint64()).slice(1, 3),
        pa.array(["prefix", "東京", None, "", "é\x00tail", "suffix"]).slice(1, 4),
        pa.array(["prefix", "東京", None, "", "é\x00tail", "suffix"],
                 type=pa.large_string()).slice(1, 4),
        pa.array([b"prefix", b"\x00\xff", None, b"", b"abc"], type=pa.binary()).slice(1, 4),
        pa.array([None, None, None], type=pa.null()).slice(1, 2),
        pa.DictionaryArray.from_arrays(
            pa.array([2, None, 0, 1, 2], type=pa.int8()),
            pa.array(["é", "東京", "a"]), ordered=True).slice(1, 4),
        pa.array([0, None, 1, -1, 4], type=pa.timestamp("ns", tz="Europe/Paris")).slice(1, 4),
        pa.array([b"xxx", None, b"a\x00b", b"def"], type=pa.binary(3)).slice(1, 3),
        pa.array([Decimal("1.25"), None, Decimal("-123.75")], type=pa.decimal128(20, 2)).slice(1, 2),
        pa.array([Decimal("1.25"), None, Decimal("-123.75")], type=pa.decimal256(40, 2)).slice(1, 2),
        pa.array([[1, None], [], None, [3, 4]], type=pa.list_(pa.int32())).slice(1, 3),
        pa.array([[1, None], [], None, [3, 4]], type=pa.large_list(pa.int32())).slice(1, 3),
    ]
    for dtype in (pa.int8(), pa.int16(), pa.int32(), pa.uint8(), pa.uint16(), pa.uint32(),
                  pa.float32(), pa.date32(), pa.date64(), pa.time32("s"), pa.time64("us"),
                  pa.duration("us")):
        unit = 86400000 if pa.types.is_date64(dtype) else 1
        fixtures.append(pa.array([0, unit, None, 3 * unit], type=dtype).slice(1, 3))
    fixtures.append(pa.array(np.array([1, -2.5, -0.0], dtype=np.float16)).slice(1, 2))
    return fixtures


class ImportOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("copy_policy", c.c_uint32), ("flags", c.c_uint32),
                ("max_chunks", c.c_uint64), ("max_rows", c.c_int64),
                ("reserved", c.c_uint64 * 2)]


class ColumnInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("length", c.c_int64), ("null_count", c.c_int64), ("offset", c.c_int64),
                ("copied_bytes", c.c_uint64), ("owned_capacity_bytes", c.c_uint64),
                ("normalized_empty_arrays", c.c_uint64)]


class ChunkedInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("length", c.c_int64), ("num_chunks", c.c_int64)]


def import_options(policy=0, max_chunks=1048576, max_rows=(1 << 63) - 1):
    return ImportOptions(c.sizeof(ImportOptions), 1, policy, 0, max_chunks, max_rows)


class NativeArrowCase(unittest.TestCase):
    """Native library bindings and handle bookkeeping shared by S1 Arrow suites."""

    @classmethod
    def setUpClass(cls):
        cls.lib = lib = c.CDLL(str(LIBRARY))
        p = c.POINTER
        signatures = {
            "ma_context_create": [p(Options), p(c.c_void_p)],
            "ma_context_memory_info": [c.c_void_p, p(MemoryInfo)],
            "ma_context_error_copy": [c.c_void_p, c.c_void_p, c.c_uint64],
            "ma_column_import": [c.c_void_p, p(ArrowArray), p(ArrowSchema),
                                 p(ImportOptions), p(c.c_void_p)],
            "ma_column_get_info": [c.c_void_p, p(ColumnInfo)],
            "ma_column_export": [c.c_void_p, p(ArrowArray), p(ArrowSchema)],
            "ma_column_export_schema": [c.c_void_p, p(ArrowSchema)],
            "ma_chunked_create": [c.c_void_p, p(ArrowSchema), p(c.c_void_p), c.c_int64,
                                  p(c.c_void_p)],
            "ma_chunked_get_info": [c.c_void_p, p(ChunkedInfo)],
            "ma_chunked_get_chunk": [c.c_void_p, c.c_int64, p(c.c_void_p)],
            "ma_chunked_chunk_offset": [c.c_void_p, c.c_int64, p(c.c_int64)],
            "ma_chunked_export_schema": [c.c_void_p, p(ArrowSchema)],
            "ma_chunked_export_stream": [c.c_void_p, p(ArrowArrayStream)],
            "ma_chunked_import_stream": [c.c_void_p, p(ArrowArrayStream),
                                         p(ImportOptions), p(c.c_void_p)],
        }
        for name, arguments in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        for name in ("ma_context_release", "ma_column_retain", "ma_column_release",
                     "ma_chunked_retain", "ma_chunked_release"):
            function = getattr(lib, name)
            function.argtypes, function.restype = [c.c_void_p], None

    def setUp(self):
        self.columns, self.collections, self.contexts = [], [], []
        storage = os.environ.get("MA_S1_ARROW_STORAGE", "cpu")
        self.assertIn(storage, ("cpu", "metal"))
        self.storage_kind = 2 if storage == "metal" else 1
        self.context = self.new_context()

    def tearDown(self):
        for handle in reversed(self.collections):
            self.lib.ma_chunked_release(handle)
        for handle in reversed(self.columns):
            self.lib.ma_column_release(handle)
        for handle in reversed(self.contexts):
            self.lib.ma_context_release(handle)

    def new_context(self, budget=64 << 20):
        # MA_S1_POISON=1: unwritten output bytes read 0xA5, so a missed byte fails.
        flags = 1 if os.environ.get("MA_S1_POISON") == "1" else 0
        options = Options(c.sizeof(Options), 1, self.storage_kind, flags, budget, 0)
        result = c.c_void_p()
        self.assertEqual(self.lib.ma_context_create(c.byref(options), c.byref(result)), 0)
        self.contexts.append(result.value)
        return result.value

    def drop_column(self, handle):
        self.columns.remove(handle)
        self.lib.ma_column_release(handle)

    def drop_collection(self, handle):
        self.collections.remove(handle)
        self.lib.ma_chunked_release(handle)

    def drop_context(self, handle):
        self.contexts.remove(handle)
        self.lib.ma_context_release(handle)

    def diagnostic(self, context=None):
        value = c.create_string_buffer(512)
        self.lib.ma_context_error_copy(context or self.context, value, len(value))
        return value.value.decode("utf-8", errors="replace")

    def ok(self, status, context=None):
        self.assertEqual(status, 0, self.diagnostic(context))

    def memory(self, context=None):
        info = MemoryInfo(c.sizeof(MemoryInfo), 1)
        self.ok(self.lib.ma_context_memory_info(context or self.context, c.byref(info)), context)
        return info

    def info(self, handle):
        info = ColumnInfo(c.sizeof(ColumnInfo), 1)
        self.ok(self.lib.ma_column_get_info(handle, c.byref(info)))
        return info

    def chunk_info(self, handle):
        info = ChunkedInfo(c.sizeof(ChunkedInfo), 1)
        self.ok(self.lib.ma_chunked_get_info(handle, c.byref(info)))
        return info

    def import_producer(self, producer, options=None, context=None):
        context = context or self.context
        result = c.c_void_p()
        self.ok(self.lib.ma_column_import(context, c.byref(producer.array), c.byref(producer.schema),
                                         c.byref(options) if options is not None else None,
                                         c.byref(result)), context)
        self.assertFalse(producer.array.release)
        self.assertFalse(producer.schema.release)
        self.columns.append(result.value)
        return result.value

    def import_value(self, value, field=None, options=None, context=None):
        with Producer(value, field) as producer:
            return self.import_producer(producer, options, context)

    def export_raw(self, handle):
        array, schema = ArrowArray(), ArrowSchema()
        self.ok(self.lib.ma_column_export(handle, c.byref(array), c.byref(schema)))
        self.assertTrue(array.release)
        self.assertTrue(schema.release)
        return array, schema

    def export_array(self, handle):
        array, schema = self.export_raw(handle)
        try:
            field = pa.Field._import_from_c(c.addressof(schema))
            value = pa.Array._import_from_c(c.addressof(array), field.type)
            value.validate(full=True)
            return value, field
        finally:
            release(array)
            release(schema)

    def export_batch(self, handle):
        array, schema = self.export_raw(handle)
        try:
            value = pa.RecordBatch._import_from_c(c.addressof(array), c.addressof(schema))
            value.validate(full=True)
            return value
        finally:
            release(array)
            release(schema)

    def create_chunks(self, handles, schema, context=None):
        exported = ArrowSchema()
        schema._export_to_c(c.addressof(exported))
        result = c.c_void_p()
        pointers = (c.c_void_p * len(handles))(*handles)
        try:
            self.ok(self.lib.ma_chunked_create(context or self.context, c.byref(exported),
                                               pointers, len(handles), c.byref(result)), context)
            self.assertTrue(exported.release, "chunk construction must borrow its schema")
        finally:
            release(exported)
        self.collections.append(result.value)
        return result.value

    def get_chunk(self, handle, index):
        result = c.c_void_p()
        self.ok(self.lib.ma_chunked_get_chunk(handle, index, c.byref(result)))
        self.columns.append(result.value)
        return result.value

    def chunk_offsets(self, handle):
        result = []
        for index in range(self.chunk_info(handle).num_chunks + 1):
            offset = c.c_int64(-1)
            self.ok(self.lib.ma_chunked_chunk_offset(handle, index, c.byref(offset)))
            result.append(offset.value)
        return result

    def export_stream(self, handle):
        stream = ArrowArrayStream()
        self.ok(self.lib.ma_chunked_export_stream(handle, c.byref(stream)))
        return stream

    def next_array(self, stream):
        result = ArrowArray()
        function = c.CFUNCTYPE(c.c_int, c.POINTER(ArrowArrayStream), c.POINTER(ArrowArray))(stream.get_next)
        self.assertEqual(function(c.byref(stream), c.byref(result)), 0)
        return result

    def stream_schema(self, stream):
        result = ArrowSchema()
        function = c.CFUNCTYPE(c.c_int, c.POINTER(ArrowArrayStream), c.POINTER(ArrowSchema))(stream.get_schema)
        self.assertEqual(function(c.byref(stream), c.byref(result)), 0)
        return result

class NativeArrowTests(NativeArrowCase):
    def test_sliced_primitives_dictionary_and_field_metadata_roundtrip(self):
        for source in primitive_fixtures():
            with self.subTest(dtype=str(source.type)):
                field = pa.field("列", source.type, nullable=True,
                                 metadata={b"a\x00b": b"value\x00tail\xff", b"empty": b""})
                handle = self.import_value(source, field)
                actual, actual_field = self.export_array(handle)
                self.assertTrue(actual.equals(source), (source, actual))
                self.assertTrue(actual_field.equals(field, check_metadata=True))
                self.assertEqual(actual.offset, 0)
                info = self.info(handle)
                self.assertEqual((info.length, info.null_count, info.offset),
                                 (len(source), source.null_count, 0))
                self.assertLessEqual(info.copied_bytes, info.owned_capacity_bytes)
                if pa.types.is_dictionary(source.type):
                    self.assertTrue(actual.dictionary.equals(source.dictionary))
                    self.assertTrue(actual.type.ordered)

    def test_snapshot_auto_and_always_do_not_alias_mutable_numpy_producer(self):
        for policy in (0, 2):
            with self.subTest(copy_policy=policy):
                backing = np.array([91, 11, 22, 33, 94], dtype=np.int64)
                source = pa.array(backing).slice(1, 3)
                handle = self.import_value(source, options=import_options(policy))
                backing[:] = -999
                actual, _ = self.export_array(handle)
                self.assertEqual(actual.to_pylist(), [11, 22, 33])
                self.assertNotEqual(actual.buffers()[1].address, source.buffers()[1].address)
                self.assertEqual(self.memory().borrowed, 0)

    def test_large_snapshots_copy_every_byte_across_parallel_threshold(self):
        context = self.new_context(budget=2 << 30)
        for length in ((256 << 20) - 1, 256 << 20, (256 << 20) + 117):
            with self.subTest(bytes=length, storage=self.storage_kind):
                # Position-distinct words expose repeated or misplaced lanes;
                # a periodic uint8 pattern would miss page-sized repetitions.
                owner = np.arange((length + 26) // 8, dtype=np.uint64).view(np.uint8)
                source = pa.array(owner[3:], type=pa.uint8()).slice(4, length)
                values = owner[7:7 + length]
                expected = values.copy()
                self.assertEqual(source.offset, 4)
                self.assertEqual(source.buffers()[1].address + source.offset, values.ctypes.data)
                self.assertNotEqual(values.ctypes.data % (16 << 10), 0)
                handle = self.import_value(source, context=context)
                self.assertEqual(self.info(handle).copied_bytes, length)
                self.assertTrue(np.array_equal(values, expected), "import modified the producer")
                actual, _ = self.export_array(handle)
                self.assertEqual(actual.offset, 0)
                self.assertNotEqual(actual.buffers()[1].address, values.ctypes.data)
                snapshot = actual.to_numpy(zero_copy_only=True)
                self.drop_column(handle)
                values.fill(0x5a)
                self.assertTrue(np.array_equal(snapshot, expected),
                                "incomplete copy or aliased mutable producer")
                self.assertEqual(self.memory(context).borrowed, 0)
                self.assertEqual(self.memory(context).reserved, 0)
                del snapshot, actual

    def test_large_copy_completes_before_producer_release_reuses_bytes(self):
        context = self.new_context(budget=2 << 30)
        length = (256 << 20) + 117
        owner = np.arange((length + 26) // 8, dtype=np.uint64).view(np.uint8)
        values = owner[3:3 + length]
        expected = values.copy()
        source = pa.array(values, type=pa.uint8())
        self.assertEqual(source.buffers()[1].address, values.ctypes.data)
        with Producer(source, count_releases=True) as producer:
            callback_type = c.CFUNCTYPE(None, c.POINTER(ArrowArray))
            original = callback_type(producer.array.release)

            @callback_type
            def release_and_reuse(pointer):
                values.fill(0xa5)
                original(pointer)

            producer.callbacks.extend([original, release_and_reuse])
            producer.array.release = c.cast(release_and_reuse, c.c_void_p).value
            handle = self.import_producer(producer, context=context)
            self.assertEqual(producer.calls, {"array": 1, "schema": 1})
            self.assertTrue(np.all(values == 0xa5))
            actual, _ = self.export_array(handle)
            self.assertTrue(np.array_equal(actual.to_numpy(zero_copy_only=True), expected),
                            "producer released before every copy lane finished")
            self.drop_column(handle)

    def test_float64_payloads_signed_zero_and_null_slice(self):
        bits = np.array([0x1111111111111111, 0x7ff8000000000042, 0x8000000000000000,
                         0x7ff0000000000001, 1, 0xfff0000000000000, 0x3ff0000000000000], dtype="<u8")
        valid = np.array([True, True, True, False, True, True, True])
        source = pa.Array.from_buffers(pa.float64(), len(bits),
            [pa.py_buffer(np.packbits(valid, bitorder="little")), pa.py_buffer(bits)]).slice(1, 6)
        handle = self.import_value(source)
        actual, _ = self.export_array(handle)
        actual_bits = np.frombuffer(actual.buffers()[1], dtype="<u8", count=len(actual))
        self.assertEqual(actual.is_valid().to_pylist(), valid[1:].tolist())
        self.assertEqual(actual_bits[valid[1:]].tolist(), bits[1:][valid[1:]].tolist())

    def test_pandas_recordbatch_preserves_index_categories_timezone_and_metadata(self):
        frame, batch = pandas_fixture()
        handle = self.import_value(batch)
        actual = self.export_batch(handle)
        self.assertTrue(actual.equals(batch))
        self.assertTrue(actual.schema.equals(batch.schema, check_metadata=True))
        self.assertEqual(actual.schema.metadata[b"binary\x00key"], b"schema\x00value\xff")
        pd.testing.assert_frame_equal(pa.Table.from_batches([actual]).to_pandas(), frame)

    def test_nested_geoarrow_storage_and_child_metadata_preserved(self):
        source = nested_fixture()
        handle = self.import_value(source)
        actual = self.export_batch(handle)
        self.assertTrue(actual.equals(source))
        self.assertTrue(actual.schema.equals(source.schema, check_metadata=True))
        self.assertEqual(actual.column(0).to_pylist(), source.column(0).to_pylist())
        self.assertEqual(actual.schema.field("geometry").metadata[b"ARROW:extension:name"],
                         b"geoarrow.polygon")
        self.assertFalse(actual.schema.field("attributes").type.field("id").nullable)

    def test_nested_parent_and_child_offsets_are_applied_independently(self):
        sources = [
            pa.StructArray.from_arrays(
                [pa.array([100, None, 1, 2, None, 4, 200]).slice(2, 4)], names=["x"]).slice(1, 2),
            pa.FixedSizeListArray.from_arrays(pa.array(range(20)).slice(2, 12), 3).slice(1, 2),
            pa.ListArray.from_arrays(pa.array([0, 2, 4, 6, 8], type=pa.int32()).slice(1, 4),
                                     pa.array(range(20)).slice(2, 8)),
        ]
        for source in sources:
            with self.subTest(dtype=str(source.type)):
                source.validate(full=True)
                actual, field = self.export_array(self.import_value(source))
                self.assertTrue(actual.equals(source))
                self.assertEqual(actual.type, field.type)
                self.assertEqual(actual.offset, 0)

    def test_nonnullable_struct_child_null_is_allowed_when_parent_masks_it(self):
        # Arrow fields constrain logical values. A null parent can mask physical
        # child nulls, including a non-nullable field's null payload slots.
        source = pa.StructArray.from_arrays(
            [pa.array([None, 1])], fields=[pa.field("x", pa.int64(), nullable=False)],
            mask=pa.array([True, False]))
        source.validate(full=True)
        actual, field = self.export_array(self.import_value(source))
        self.assertTrue(actual.equals(source))
        self.assertEqual(actual.to_pylist(), [None, {"x": 1}])
        self.assertFalse(field.type.field("x").nullable)

    def test_success_consumes_both_roots_once_and_failure_consumes_neither(self):
        source = pa.array([1, None, 3], type=pa.int64())
        with Producer(source, count_releases=True) as producer:
            old_array = bytes(producer.array)
            old_schema = bytes(producer.schema)
            result = c.c_void_p(0x1234)
            never = import_options(1)
            status = self.lib.ma_column_import(self.context, c.byref(producer.array),
                c.byref(producer.schema), c.byref(never), c.byref(result))
            self.assertEqual(status, 2)
            self.assertEqual(result.value, 0x1234)
            self.assertEqual(bytes(producer.array), old_array)
            self.assertEqual(bytes(producer.schema), old_schema)
            self.assertEqual(producer.calls, {"array": 0, "schema": 0})
            handle = self.import_producer(producer)
            self.assertEqual(producer.calls, {"array": 1, "schema": 1})
            self.assertEqual(self.export_array(handle)[0].to_pylist(), [1, None, 3])
        self.assertEqual(producer.calls, {"array": 1, "schema": 1})

    def test_unknown_null_count_is_computed_from_sliced_bitmap(self):
        for source in (pa.array([9, 1, None, 3, None, 5]).slice(1, 5),
                       pa.array([9, 1, 2, 3]).slice(1, 3)):
            with self.subTest(nulls=source.null_count), Producer(source) as producer:
                producer.array.null_count = -1
                handle = self.import_producer(producer)
                actual, _ = self.export_array(handle)
                self.assertTrue(actual.equals(source))
                self.assertEqual(self.info(handle).null_count, source.null_count)

    def test_unsupported_layout_rejects_without_consuming_roots(self):
        source = pa.array([[('a', 1)], None, []], type=pa.map_(pa.string(), pa.int64()))
        with Producer(source, count_releases=True) as producer:
            original_array, original_schema = bytes(producer.array), bytes(producer.schema)
            result = c.c_void_p(0x5656)
            status = self.lib.ma_column_import(self.context, c.byref(producer.array),
                c.byref(producer.schema), None, c.byref(result))
            self.assertEqual(status, 2)
            self.assertEqual(result.value, 0x5656)
            self.assertEqual(bytes(producer.array), original_array)
            self.assertEqual(bytes(producer.schema), original_schema)
            self.assertEqual(producer.calls, {"array": 0, "schema": 0})

    def test_export_does_not_overwrite_live_consumer_targets(self):
        handle = self.import_value(pa.array([7, 8, 9], type=pa.int64()))
        with Producer(pa.array([11, 12]), count_releases=True) as producer:
            original_array, original_schema = bytes(producer.array), bytes(producer.schema)
            status = self.lib.ma_column_export(handle, c.byref(producer.array), c.byref(producer.schema))
            self.assertEqual(status, 1)
            self.assertEqual(bytes(producer.array), original_array)
            self.assertEqual(bytes(producer.schema), original_schema)
            fresh_array = ArrowArray()
            status = self.lib.ma_column_export(handle, c.byref(fresh_array), c.byref(producer.schema))
            self.assertEqual(status, 1)
            self.assertEqual(bytes(fresh_array), bytes(ArrowArray()))
            self.assertEqual(bytes(producer.schema), original_schema)
            self.assertEqual(producer.calls, {"array": 0, "schema": 0})

    def test_budget_and_invalid_array_failure_preserve_inputs_and_output(self):
        tiny = self.new_context(1)
        with Producer(pa.array([1, None, 3]), count_releases=True) as producer:
            original_array, original_schema = bytes(producer.array), bytes(producer.schema)
            out = c.c_void_p(0x4321)
            status = self.lib.ma_column_import(tiny, c.byref(producer.array),
                                               c.byref(producer.schema), None, c.byref(out))
            self.assertEqual(status, 4)
            self.assertEqual(out.value, 0x4321)
            self.assertEqual(bytes(producer.array), original_array)
            self.assertEqual(bytes(producer.schema), original_schema)
            self.assertEqual(producer.calls, {"array": 0, "schema": 0})
            self.assertEqual((self.memory(tiny).total, self.memory(tiny).reserved), (0, 0))
            old_length = producer.array.length
            producer.array.length = -1
            invalid_array = bytes(producer.array)
            try:
                status = self.lib.ma_column_import(self.context, c.byref(producer.array),
                    c.byref(producer.schema), None, c.byref(out))
                self.assertEqual(status, 1)
                self.assertEqual(bytes(producer.array), invalid_array)
                self.assertEqual(bytes(producer.schema), original_schema)
                self.assertEqual(out.value, 0x4321)
                self.assertEqual(producer.calls, {"array": 0, "schema": 0})
            finally:
                producer.array.length = old_length

    def test_repeated_exports_have_independent_lifetimes_and_share_accounted_payload(self):
        handle = self.import_value(pa.array([8, None, 21], type=pa.int64()))
        before = self.memory()
        first, _ = self.export_array(handle)
        second, _ = self.export_array(handle)
        self.assertEqual(self.memory().owned, before.owned)
        self.assertEqual(first.buffers()[1].address, second.buffers()[1].address)
        self.drop_column(handle)
        del first
        gc.collect()
        self.assertEqual(second.to_pylist(), [8, None, 21])
        self.assertEqual(self.memory().owned, before.owned)
        del second
        gc.collect()
        self.assertEqual((self.memory().owned, self.memory().allocation_count), (0, 0))

    def test_exported_array_and_schema_outlive_column_and_context(self):
        source = nested_fixture()
        handle = self.import_value(source)
        array, schema = self.export_raw(handle)
        independent_schema = ArrowSchema()
        self.ok(self.lib.ma_column_export_schema(handle, c.byref(independent_schema)))
        self.drop_column(handle)
        self.drop_context(self.context)
        try:
            actual = pa.RecordBatch._import_from_c(c.addressof(array), c.addressof(schema))
            actual_schema = pa.Schema._import_from_c(c.addressof(independent_schema))
            self.assertTrue(actual.equals(source))
            self.assertTrue(actual_schema.equals(source.schema, check_metadata=True))
        finally:
            release(array)
            release(schema)
            release(independent_schema)

    def test_chunk_boundaries_and_empty_slices_work_with_pyarrow_concat_and_take(self):
        geometry = nested_fixture().column(0)
        bases = [pa.array([1, None, 3, 4, 5], type=pa.int64()),
                 pa.array(["東京", None, "", "é", "tail"], type=pa.large_string()),
                 pa.array([True, None, False, True, False]), geometry,
                 pa.DictionaryArray.from_arrays(pa.array([0, 1, None, 0, 2], type=pa.int8()),
                                                 pa.array(["東京", "é", "unused"]), ordered=True)]
        for base in bases:
            with self.subTest(dtype=str(base.type)):
                source_chunks = [base.slice(0, 2), base.slice(3, 0), base.slice(2, 2)]
                field = pa.field("data", base.type, metadata={b"tag": b"chunk\x00metadata"})
                handles = [self.import_value(chunk, field) for chunk in source_chunks]
                collection = self.create_chunks(handles, field)
                self.assertEqual((self.chunk_info(collection).length, self.chunk_info(collection).num_chunks), (4, 3))
                self.assertEqual(self.chunk_offsets(collection), [0, 2, 2, 4])
                actual_chunks = [self.export_array(self.get_chunk(collection, i))[0] for i in range(3)]
                self.assertEqual([len(chunk) for chunk in actual_chunks], [2, 0, 2])
                self.assertEqual([chunk.offset for chunk in actual_chunks], [0, 0, 0])
                self.assertGreaterEqual(self.info(handles[1]).normalized_empty_arrays, 1)
                actual = pa.concat_arrays(actual_chunks)
                expected = base.slice(0, 4)
                self.assertTrue(actual.equals(expected))
                selection = pa.array([3, 0, None, 2], type=pa.int64())
                self.assertTrue(pc.take(actual, selection).equals(pc.take(expected, selection)))

    def test_different_chunk_dictionaries_remain_distinct(self):
        chunks = [pa.DictionaryArray.from_arrays(pa.array([0, 1], type=pa.int8()),
                                                pa.array(["a", "東京"]), ordered=True),
                  pa.DictionaryArray.from_arrays(pa.array([0, 1], type=pa.int8()),
                                                pa.array(["東京", "a"]), ordered=True)]
        field = pa.field("category", chunks[0].type)
        handles = [self.import_value(value, field) for value in chunks]
        collection = self.create_chunks(handles, field)
        for index, expected in enumerate(chunks):
            actual, actual_field = self.export_array(self.get_chunk(collection, index))
            self.assertTrue(actual.equals(expected))
            self.assertTrue(actual.dictionary.equals(expected.dictionary))
            self.assertTrue(actual_field.equals(field, check_metadata=True))

    def test_zero_chunks_keep_schema_and_stream_ends_without_fake_batch(self):
        _, batch = pandas_fixture()
        collection = self.create_chunks([], batch.schema)
        self.assertEqual((self.chunk_info(collection).length, self.chunk_info(collection).num_chunks), (0, 0))
        self.assertEqual(self.chunk_offsets(collection), [0])
        schema = ArrowSchema()
        self.ok(self.lib.ma_chunked_export_schema(collection, c.byref(schema)))
        try:
            actual_schema = pa.Schema._import_from_c(c.addressof(schema))
            self.assertTrue(actual_schema.equals(batch.schema, check_metadata=True))
        finally:
            release(schema)
        stream = self.export_stream(collection)
        try:
            end = self.next_array(stream)
            self.assertFalse(end.release)
        finally:
            release(stream)

    def test_two_streams_and_returned_batch_own_their_lifetimes_independently(self):
        source = nested_fixture()
        batches = [source.slice(0, 1), source.slice(2, 0), source.slice(1, 3)]
        handles = [self.import_value(batch) for batch in batches]
        collection = self.create_chunks(handles, source.schema)
        first, second = self.export_stream(collection), self.export_stream(collection)
        first_schema = self.stream_schema(first)
        first_array = self.next_array(first)
        self.assertTrue(first_array.release)
        release(first)
        self.drop_collection(collection)
        for handle in handles:
            self.drop_column(handle)
        self.drop_context(self.context)
        try:
            actual_first = pa.RecordBatch._import_from_c(c.addressof(first_array), c.addressof(first_schema))
            self.assertTrue(actual_first.equals(batches[0]))
            reader = pa.RecordBatchReader._import_from_c(c.addressof(second))
            received = list(reader)
            self.assertEqual([len(batch) for batch in received], [1, 0, 3])
            for actual, expected in zip(received, batches):
                self.assertTrue(actual.equals(expected))
                self.assertTrue(actual.schema.equals(expected.schema, check_metadata=True))
        finally:
            release(first)
            release(second)
            release(first_array)
            release(first_schema)

    def test_import_real_pyarrow_stream_preserves_chunks_and_caller_stream_ownership(self):
        _, source = pandas_fixture()
        batches = [source.slice(0, 2), source.slice(3, 0), source.slice(2, 2)]
        reader = pa.RecordBatchReader.from_batches(source.schema, batches)
        stream = ArrowArrayStream()
        reader._export_to_c(c.addressof(stream))
        collection = c.c_void_p()
        try:
            self.ok(self.lib.ma_chunked_import_stream(self.context, c.byref(stream), None,
                                                      c.byref(collection)))
            self.collections.append(collection.value)
            self.assertTrue(stream.release)
            self.assertEqual(self.chunk_offsets(collection.value), [0, 2, 2, 4])
            for index, expected in enumerate(batches):
                actual = self.export_batch(self.get_chunk(collection.value, index))
                self.assertTrue(actual.equals(expected))
                self.assertTrue(actual.schema.equals(expected.schema, check_metadata=True))
        finally:
            release(stream)

    def test_import_stream_limit_failure_has_no_partial_collection_or_leaked_payload(self):
        schema = pa.schema([pa.field("value", pa.int64())], metadata={b"source": b"stream"})
        batches = [pa.RecordBatch.from_arrays([pa.array([1, 2])], schema=schema),
                   pa.RecordBatch.from_arrays([pa.array([], type=pa.int64())], schema=schema),
                   pa.RecordBatch.from_arrays([pa.array([3, 4])], schema=schema)]
        for options in (import_options(max_chunks=1), import_options(max_rows=3)):
            with self.subTest(max_chunks=options.max_chunks, max_rows=options.max_rows):
                reader = pa.RecordBatchReader.from_batches(schema, batches)
                stream = ArrowArrayStream()
                reader._export_to_c(c.addressof(stream))
                out = c.c_void_p(0x1212)
                try:
                    status = self.lib.ma_chunked_import_stream(self.context, c.byref(stream),
                                                               c.byref(options), c.byref(out))
                    self.assertNotEqual(status, 0)
                    self.assertEqual(out.value, 0x1212)
                    self.assertTrue(stream.release)
                    memory = self.memory()
                    self.assertEqual((memory.owned, memory.reserved, memory.allocation_count), (0, 0, 0))
                    # Failure is deliberately non-transactional for stream input:
                    # the caller may continue, but never receives the first batch again.
                    next_value = self.next_array(stream)
                    try:
                        if next_value.release and next_value.length:
                            remaining = pa.RecordBatch._import_from_c(c.addressof(next_value), schema)
                            self.assertNotEqual(remaining.column(0).to_pylist(), [1, 2])
                    finally:
                        release(next_value)
                finally:
                    release(stream)

    def test_chunk_schema_mismatch_and_cross_context_reject_without_publication(self):
        source = pa.array([1, 2], type=pa.int64())
        field = pa.field("value", source.type, metadata={b"required": b"original"})
        handle = self.import_value(source, field)
        pointer = (c.c_void_p * 1)(handle)
        other_context = self.new_context()
        for context, schema in ((self.context, field.with_metadata({b"required": b"changed"})),
                                (other_context, field)):
            exported = ArrowSchema()
            schema._export_to_c(c.addressof(exported))
            original = bytes(exported)
            result = c.c_void_p(0x7676)
            try:
                status = self.lib.ma_chunked_create(context, c.byref(exported), pointer, 1, c.byref(result))
                self.assertEqual(status, 1)
                self.assertEqual(result.value, 0x7676)
                self.assertEqual(bytes(exported), original)
            finally:
                release(exported)
        self.assertEqual(self.memory(other_context).total, 0)


def buffer_addresses(value):
    """Every buffer address of an array or record batch tree, dictionaries included."""
    arrays = value.columns if isinstance(value, pa.RecordBatch) else [value]
    result = []
    for array in arrays:
        result.extend(buffer.address if buffer is not None else None for buffer in array.buffers())
        if pa.types.is_dictionary(array.type):
            result.extend(buffer_addresses(array.dictionary))
    return result


class OwnExportReimportTests(NativeArrowCase):
    """Native exports that round-trip through PyArrow come back without copies.

    PyArrow re-exports with its own release callback but our buffer pointers, so
    the core recognizes its live exported buffers rather than the root struct.
    """

    NEVER = 1

    def fixtures(self):
        _, pandas_batch = pandas_fixture()
        return [*primitive_fixtures(), nested_fixture(), pandas_batch]

    def roundtrip(self, source, context=None):
        """Snapshot source, export it to a live PyArrow value and return both."""
        handle = self.import_value(source, context=context)
        if isinstance(source, pa.RecordBatch):
            return handle, self.export_batch(handle), None
        value, field = self.export_array(handle)
        return handle, value, field

    def test_pyarrow_held_export_reimports_with_zero_copies(self):
        for source in self.fixtures():
            for policy in (0, self.NEVER):
                with self.subTest(dtype=str(source.schema if isinstance(source, pa.RecordBatch) else source.type),
                                  policy=policy):
                    handle, value, field = self.roundtrip(source)
                    before = self.memory()
                    again = self.import_value(value, field, import_options(policy))
                    info = self.info(again)
                    self.assertEqual(info.copied_bytes, 0)
                    self.assertEqual(info.owned_capacity_bytes, self.info(handle).owned_capacity_bytes)
                    after = self.memory()
                    self.assertEqual((after.owned, after.reserved, after.allocation_count),
                                     (before.owned, before.reserved, before.allocation_count))
                    actual = (self.export_batch(again) if isinstance(source, pa.RecordBatch)
                              else self.export_array(again)[0])
                    self.assertTrue(actual.equals(source))
                    self.assertEqual(buffer_addresses(actual), buffer_addresses(value))
                    # The re-import alone keeps the shared payload alive.
                    self.drop_column(handle)
                    del value
                    gc.collect()
                    self.assertTrue(actual.equals(source))
                    self.drop_column(again)

    def test_chained_pandas_style_take_stays_zero_copy(self):
        handle, value, field = self.roundtrip(pa.array([5, None, 7, 8], type=pa.int64()))
        for _ in range(3):
            handle = self.import_value(value, field, import_options(self.NEVER))
            self.assertEqual(self.info(handle).copied_bytes, 0)
            value, field = self.export_array(handle)
        self.assertEqual(value.to_pylist(), [5, None, 7, 8])

    def test_cross_context_reimport_still_snapshots(self):
        for source in (pa.array(["a", None, "東京"]), nested_fixture()):
            with self.subTest(source=type(source).__name__):
                handle, value, field = self.roundtrip(source)
                other = self.new_context()
                with Producer(value, field) as producer:
                    original = bytes(producer.array)
                    out = c.c_void_p(0x5151)
                    status = self.lib.ma_column_import(other, c.byref(producer.array), c.byref(producer.schema),
                                                       c.byref(import_options(self.NEVER)), c.byref(out))
                    self.assertEqual(status, 2, self.diagnostic(other))  # MA_ENOTSUP
                    self.assertEqual((out.value, bytes(producer.array)), (0x5151, original))
                    self.assertTrue(producer.schema.release)
                self.assertEqual(self.memory(other).total, 0)
                copied = self.import_value(value, field, context=other)
                self.assertEqual(self.info(copied).copied_bytes, self.info(handle).copied_bytes)
                self.assertGreater(self.memory(other).owned, 0)
                actual = (self.export_batch(copied) if isinstance(source, pa.RecordBatch)
                          else self.export_array(copied)[0])
                self.assertTrue(actual.equals(source))
                self.assertTrue(set(filter(None, buffer_addresses(actual))).isdisjoint(
                    filter(None, buffer_addresses(value))))

    def test_sliced_pyarrow_views_of_an_export_are_normalized(self):
        sources = [pa.array([1, None, 3, 4, 5, 6, 7, 8, 9, 10], type=pa.int32()),
                   pa.array(["a", "bb", None, "", "東京", "f", "g", "h", "i"]),
                   pa.array([True, False, None, True, True, False, True, True, True]),
                   pa.DictionaryArray.from_arrays(pa.array([0, 1, None, 1, 0], type=pa.int8()),
                                                  pa.array(["x", "y"])),
                   pa.array([[1, 2], None, [], [3]], type=pa.list_(pa.int64())),
                   nested_fixture().column(1)]
        for source in sources:
            _, value, field = self.roundtrip(source)
            for start, length in ((1, len(source) - 2), (0, len(source) - 1), (1, len(source) - 1)):
                with self.subTest(dtype=str(source.type), start=start, length=length):
                    view = value.slice(start, length)
                    with Producer(view, field) as producer:
                        original = bytes(producer.array)
                        out = c.c_void_p(0x5252)
                        status = self.lib.ma_column_import(self.context, c.byref(producer.array),
                                                           c.byref(producer.schema),
                                                           c.byref(import_options(self.NEVER)), c.byref(out))
                        self.assertEqual(status, 2, self.diagnostic())
                        self.assertEqual((out.value, bytes(producer.array)), (0x5252, original))
                    handle = self.import_value(view, field)
                    self.assertGreater(self.info(handle).copied_bytes, 0)
                    actual, _ = self.export_array(handle)
                    actual.validate(full=True)
                    self.assertEqual(actual.offset, 0)
                    self.assertTrue(actual.equals(source.slice(start, length)))
                    if pa.types.is_dictionary(source.type):  # dictionaries are never sliced
                        self.assertEqual(buffer_addresses(actual.dictionary), buffer_addresses(value.dictionary))

    def test_foreign_pyarrow_arrays_still_snapshot_and_never_rejects_them(self):
        source = pa.array([1, 2, 3], type=pa.int64())
        with Producer(source) as producer:
            out = c.c_void_p(0x5353)
            status = self.lib.ma_column_import(self.context, c.byref(producer.array), c.byref(producer.schema),
                                               c.byref(import_options(self.NEVER)), c.byref(out))
            self.assertEqual((status, out.value), (2, 0x5353))
            self.assertTrue(producer.array.release)
        handle = self.import_value(source)
        self.assertEqual(self.info(handle).copied_bytes, 24)
        # A PyArrow copy of an export's values is foreign memory.
        _, value, field = self.roundtrip(source)
        copy = pa.concat_arrays([value.slice(0, 1), value.slice(1)])
        self.assertEqual(self.info(self.import_value(copy, field)).copied_bytes, 24)

    def test_record_batch_stream_of_exports_reimports_with_zero_copies(self):
        _, batch = pandas_fixture()
        exported = []
        for piece in (batch.slice(0, 2), batch.slice(2, 2)):
            exported.append(self.export_batch(self.import_value(piece)))
        for policy in (0, self.NEVER):
            with self.subTest(policy=policy):
                before = self.memory()
                reader = pa.RecordBatchReader.from_batches(batch.schema, exported)
                stream = ArrowArrayStream()
                reader._export_to_c(c.addressof(stream))
                collection = c.c_void_p()
                try:
                    self.ok(self.lib.ma_chunked_import_stream(self.context, c.byref(stream),
                                                              c.byref(import_options(policy)),
                                                              c.byref(collection)))
                finally:
                    release(stream)
                self.collections.append(collection.value)
                self.assertEqual(self.chunk_offsets(collection.value), [0, 2, 4])
                for index, expected in enumerate(exported):
                    chunk = self.get_chunk(collection.value, index)
                    self.assertEqual(self.info(chunk).copied_bytes, 0)
                    actual = self.export_batch(chunk)
                    self.assertTrue(actual.equals(expected))
                    self.assertEqual(buffer_addresses(actual), buffer_addresses(expected))
                self.assertEqual(self.memory().owned, before.owned)
        # The same exports streamed into another context are copied.
        other = self.new_context()
        reader = pa.RecordBatchReader.from_batches(batch.schema, exported)
        stream = ArrowArrayStream()
        reader._export_to_c(c.addressof(stream))
        out = c.c_void_p(0x5454)
        try:
            status = self.lib.ma_chunked_import_stream(other, c.byref(stream), c.byref(import_options(self.NEVER)),
                                                       c.byref(out))
        finally:
            release(stream)
        self.assertEqual((status, out.value), (2, 0x5454))
        self.assertEqual(self.memory(other).owned, 0)


if __name__ == "__main__":
    unittest.main()
