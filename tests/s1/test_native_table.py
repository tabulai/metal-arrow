"""PyArrow-oracle tests for native tables over independently chunked columns.

The native core never calls PyArrow. PyArrow builds inputs, consumes the native
record batch stream through the C stream interface, and supplies expected
take/filter results. MA_S1_ARROW_STORAGE=metal runs every case on shared Metal storage.
"""

import bisect
import ctypes as c
import random
import unittest

import pandas as pd
import pyarrow as pa

from test_native_arrow import ArrowArrayStream, ArrowSchema, nested_fixture, pandas_fixture, release
from test_native_selection import (BEHAVIOR, CPU, DROP, EINVAL, EMIT_NULL, ENOTSUP, GPU,
                                   NativeSelectionCase, random_indices, random_mask, random_nested, split)


class TableInfo(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("num_rows", c.c_int64), ("num_columns", c.c_int64), ("num_ranges", c.c_int64)]


class ExprNode(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("op", c.c_uint32), ("flags", c.c_uint32),
                ("lhs", c.c_int64), ("rhs", c.c_int64),
                ("scalar_bits", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class ProjectOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("overflow_mode", c.c_uint32), ("flags", c.c_uint32),
                ("reserved", c.c_uint64 * 2)]


class SortKey(c.Structure):
    _fields_ = [("column", c.c_int64), ("order", c.c_uint32), ("reserved", c.c_uint32)]


class TopKOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("group_order", c.c_uint32), ("null_placement", c.c_uint32),
                ("float_equivalence", c.c_uint32), ("flags", c.c_uint32),
                ("k", c.c_int64), ("max_cardinality", c.c_uint64),
                ("reserved", c.c_uint64 * 2)]


class AggSpec(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("op", c.c_uint32), ("flags", c.c_uint32),
                ("column", c.c_int64), ("aux_column", c.c_int64),
                ("reserved", c.c_uint64 * 2)]


class GroupAggregateOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("order", c.c_uint32), ("overflow_mode", c.c_uint32),
                ("float_equivalence", c.c_uint32), ("flags", c.c_uint32),
                ("max_cardinality", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class JoinOptions(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32),
                ("kind", c.c_uint32), ("null_keys", c.c_uint32),
                ("uniqueness", c.c_uint32), ("flags", c.c_uint32),
                ("max_output_rows", c.c_uint64), ("reserved", c.c_uint64 * 2)]


class JoinIndexersResult(c.Structure):
    _fields_ = [("left_indices", c.c_void_p), ("right_indices", c.c_void_p), ("num_rows", c.c_int64)]


def rechunk(rng, column):
    """The same rows under new random boundaries; slices keep shared dictionaries."""
    whole = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
    sizes = [len(piece) for piece in split(rng, list(range(len(whole))))]
    pieces, start = [], 0
    for size in sizes:
        pieces.append(whole.slice(start, size))
        start += size
    return pa.chunked_array(pieces, type=column.type)


def random_table(rng, length):
    nested = random_nested(rng, length)
    columns = {
        "id": pa.array([None if rng.random() < 0.2 else rng.randrange(-99, 99) for _ in range(length)],
                       type=pa.int64()),
        "label": pa.array([None if rng.random() < 0.2 else "é" * rng.randrange(4) for _ in range(length)],
                          type=pa.large_string()),
        "flag": pa.array([rng.choice((True, False, None)) for _ in range(length)]),
        "nested": nested,
        "code": pa.array([rng.choice(("x", "東", None)) for _ in range(length)]).dictionary_encode(),
    }
    fields = [pa.field(name, value.type, metadata={b"column": name.encode()}) for name, value in columns.items()]
    schema = pa.schema(fields, metadata={b"table": b"independent\x00chunks"})
    chunked = [rechunk(rng, pa.chunked_array([value])) for value in columns.values()]
    return pa.Table.from_arrays(chunked, schema=schema)


def expected_ranges(table):
    edges = {0, table.num_rows}
    for column in table.columns:
        start = 0
        for chunk in column.chunks:
            start += len(chunk)
            edges.add(start)
    return sorted(edges)


class NativeTableCase(NativeSelectionCase):
    """Table bindings and stream helpers shared by S1 table and sort suites."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        signatures = {
            "ma_table_create": [v, p(ArrowSchema), p(v), c.c_int64, c.c_int64, p(v)],
            "ma_table_get_info": [v, p(TableInfo)],
            "ma_table_get_column": [v, c.c_int64, p(v)],
            "ma_table_export_schema": [v, p(ArrowSchema)],
            "ma_table_get_range": [v, c.c_int64, p(c.c_int64), p(c.c_int64), p(c.c_int64), p(c.c_int64)],
            "ma_table_export_stream": [v, p(ArrowArrayStream)],
            "ma_table_import_stream": [v, p(ArrowArrayStream), v, p(v)],
            "ma_table_take": [v, v, v, c.c_int, p(v)],
            "ma_table_filter": [v, v, v, c.c_uint32, c.c_int, p(v)],
            "ma_table_combine": [v, v, c.c_int, p(v)],
            "ma_table_project": [v, v, p(ExprNode), c.c_int64, p(c.c_int64), p(c.c_char_p),
                                 c.c_int64, p(ProjectOptions), c.c_int, p(v)],
            "ma_table_top_k": [v, v, p(c.c_int64), c.c_int64, p(SortKey), c.c_int64,
                               p(TopKOptions), c.c_int, p(v)],
            "ma_table_group_aggregate": [v, v, p(c.c_int64), c.c_int64, p(AggSpec), p(c.c_char_p),
                                         c.c_int64, p(GroupAggregateOptions), c.c_int, p(v)],
            "ma_table_join_indexers": [v, v, v, p(c.c_int64), p(c.c_int64), c.c_int64,
                                       p(JoinOptions), c.c_int, p(JoinIndexersResult)],
            "ma_table_join": [v, v, v, p(c.c_int64), p(c.c_int64), c.c_int64,
                              c.c_char_p, c.c_char_p, p(JoinOptions), c.c_int, p(v)],
            "ma_table_join_writable": [v, v, v, p(c.c_int64), p(c.c_int64), c.c_int64,
                                       c.c_char_p, c.c_char_p, p(JoinOptions), c.c_int,
                                       p(ArrowSchema), p(v), c.c_int64, p(c.c_int64)],
        }
        for name, arguments in signatures.items():
            function = getattr(cls.lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        for name in ("ma_table_retain", "ma_table_release"):
            function = getattr(cls.lib, name)
            function.argtypes, function.restype = [v], None

    def setUp(self):
        super().setUp()
        self.tables = []

    def tearDown(self):
        for handle in reversed(self.tables):
            self.lib.ma_table_release(handle)
        super().tearDown()

    def native_table(self, table, context=None):
        context = context or self.context
        columns = [self.create_chunks([self.import_value(chunk, field, context=context) for chunk in column.chunks],
                                      field, context)
                   for column, field in zip(table.columns, table.schema)]
        schema = ArrowSchema()
        table.schema._export_to_c(c.addressof(schema))
        result = c.c_void_p()
        try:
            self.ok(self.lib.ma_table_create(context, c.byref(schema), (c.c_void_p * len(columns))(*columns),
                                             len(columns), table.num_rows, c.byref(result)), context)
        finally:
            release(schema)
        self.tables.append(result.value)
        return result.value

    def table_info(self, handle):
        info = TableInfo(c.sizeof(TableInfo), 1)
        self.ok(self.lib.ma_table_get_info(handle, c.byref(info)))
        return info

    def read_stream(self, handle):
        stream = ArrowArrayStream()
        self.ok(self.lib.ma_table_export_stream(handle, c.byref(stream)))
        reader = pa.RecordBatchReader._import_from_c(c.addressof(stream))
        batches = list(reader)
        for batch in batches:
            batch.validate(full=True)
        return pa.Table.from_batches(batches, schema=reader.schema), batches

    def column(self, handle, index):
        result = c.c_void_p()
        self.ok(self.lib.ma_table_get_column(handle, index, c.byref(result)))
        self.collections.append(result.value)
        return result.value

    def table_call(self, name, *arguments):
        result = c.c_void_p()
        self.ok(getattr(self.lib, name)(self.context, *arguments, c.byref(result)))
        self.tables.append(result.value)
        return result.value

    def native_chunks(self, value, name="i"):
        return self.import_chunked(value, pa.field(name, value.type))

    def get_range(self, handle, index, columns):
        start, length = c.c_int64(-1), c.c_int64(-1)
        chunks, offsets = (c.c_int64 * max(columns, 1))(), (c.c_int64 * max(columns, 1))()
        self.ok(self.lib.ma_table_get_range(handle, index, c.byref(start), c.byref(length), chunks, offsets))
        return start.value, length.value, list(chunks)[:columns], list(offsets)[:columns]


class NativeTableTests(NativeTableCase):
    def test_independent_chunks_stream_as_aligned_zero_copy_batches(self):
        dictionary = pa.array(["é", "東京", "a"])
        codes = pa.DictionaryArray.from_arrays(pa.array([0, 2, None, 1, 1, 0], pa.int8()), dictionary)
        schema = pa.schema([pa.field("a", pa.int64(), metadata={b"k": b"\x00"}),
                            pa.field("b", pa.string()),
                            pa.field("d", codes.type)], metadata={b"pandas": b"{}", b"bin": b"\xff\x00"})
        table = pa.Table.from_arrays([
            pa.chunked_array([[1, 2, 3], [], [4, None], [6]], pa.int64()),
            pa.chunked_array([["a"], ["b", "cc", "", "d"], [], ["e"]]),
            pa.chunked_array([codes.slice(0, 4), codes.slice(4, 2)]),
        ], schema=schema)
        handle = self.native_table(table)
        actual, batches = self.read_stream(handle)
        self.assertTrue(actual.equals(table, check_metadata=True))
        self.assertEqual([len(batch) for batch in batches], [1, 2, 1, 1, 1])
        # PyArrow 20 also emits empty batches at empty-chunk positions.
        self.assertEqual([batch.num_rows for batch in table.to_batches() if batch.num_rows],
                         [len(batch) for batch in batches])
        info = self.table_info(handle)
        self.assertEqual((info.num_rows, info.num_columns, info.num_ranges), (6, 3, 5))
        for index, batch in enumerate(batches):
            start, length, chunks, offsets = self.get_range(handle, index, 3)
            self.assertEqual(length, len(batch))
            for column in range(3):
                source, _ = self.export_array(self.get_chunk(self.column(handle, column), chunks[column]))
                view = batch.column(column)
                self.assertEqual(view.offset, offsets[column])
                # Offset views share the chunk's storage rather than copying it.
                self.assertEqual(view.buffers()[1].address, source.buffers()[1].address)

    def test_range_lookup_matches_independent_reference(self):
        rng = random.Random(41)
        for trial in range(8):
            table = random_table(rng, rng.randrange(1, 120))
            handle = self.native_table(table)
            edges = expected_ranges(table)
            self.assertEqual(self.table_info(handle).num_ranges, len(edges) - 1)
            offsets = []
            for column in table.columns:
                running = [0]
                for chunk in column.chunks:
                    running.append(running[-1] + len(chunk))
                offsets.append(running)
            for index in range(len(edges) - 1):
                start, length, chunks, chunk_offsets = self.get_range(handle, index, table.num_columns)
                self.assertEqual((start, length), (edges[index], edges[index + 1] - edges[index]))
                for column, running in enumerate(offsets):
                    chunk = bisect.bisect_right(running, start) - 1
                    self.assertEqual((chunks[column], chunk_offsets[column]), (chunk, start - running[chunk]))
            actual, _ = self.read_stream(handle)
            self.assertTrue(actual.equals(table, check_metadata=True), trial)

    def test_pandas_frame_survives_independent_rechunking_take_and_filter(self):
        frame, batch = pandas_fixture()
        rng = random.Random(5)
        table = pa.Table.from_batches([batch])
        table = pa.Table.from_arrays([rechunk(rng, column) for column in table.columns], schema=table.schema)
        handle = self.native_table(table)
        actual, _ = self.read_stream(handle)
        self.assertTrue(actual.schema.equals(table.schema, check_metadata=True))
        pd.testing.assert_frame_equal(actual.to_pandas(), frame)
        indices = pa.chunked_array([[3, 1], [], [0, 3]], pa.int32())
        taken, _ = self.read_stream(self.table_call("ma_table_take", handle, self.native_chunks(indices), CPU))
        pd.testing.assert_frame_equal(taken.to_pandas(), frame.iloc[[3, 1, 0, 3]])
        mask = pa.chunked_array([[True], [None, False, True]])
        filtered, _ = self.read_stream(self.table_call("ma_table_filter", handle, self.native_chunks(mask, "m"),
                                                       DROP, CPU))
        pd.testing.assert_frame_equal(filtered.to_pandas(), frame.iloc[[0, 3]])

    def test_randomized_table_selection_matches_pyarrow_and_keeps_chunk_contracts(self):
        rng = random.Random(20261021)
        for trial in range(10):
            length = rng.randrange(0, 150)
            table = random_table(rng, length)
            handle = self.native_table(table)
            indices = pa.chunked_array(split(rng, random_indices(rng, length, rng.randrange(120)).to_pylist()),
                                       pa.int64())
            with self.subTest(trial=trial, operation="take"):
                result = self.table_call("ma_table_take", handle, self.native_chunks(indices), CPU)
                actual, _ = self.read_stream(result)
                self.assertTrue(actual.equals(table.take(indices.combine_chunks()), check_metadata=True))
                for column in range(table.num_columns):
                    self.assertEqual(self.chunk_info(self.column(result, column)).num_chunks, indices.num_chunks)
            mask_rows = random_mask(rng, length)
            mask = pa.chunked_array(split(rng, mask_rows.to_pylist()), pa.bool_())
            native_mask = self.native_chunks(mask, "m")
            for mode, name in BEHAVIOR.items():
                with self.subTest(trial=trial, operation=name):
                    result = self.table_call("ma_table_filter", handle, native_mask, mode, CPU)
                    actual, _ = self.read_stream(result)
                    expected = table.filter(mask_rows, null_selection_behavior=name)
                    self.assertTrue(actual.equals(expected, check_metadata=True))
                    self.assertEqual(self.table_info(result).num_rows, expected.num_rows)
                    for column in range(table.num_columns):
                        self.assertEqual(self.chunk_info(self.column(result, column)).num_chunks,
                                         table.column(column).num_chunks)

    def test_geoarrow_batch_columns_rechunk_and_select(self):
        batch = nested_fixture()
        table = pa.Table.from_arrays([pa.chunked_array([batch.column(0).slice(0, 1), batch.column(0).slice(1, 3)]),
                                      pa.chunked_array([batch.column(1).slice(0, 3), batch.column(1).slice(3, 1)])],
                                     schema=batch.schema)
        handle = self.native_table(table)
        actual, batches = self.read_stream(handle)
        self.assertTrue(actual.equals(table, check_metadata=True))
        self.assertEqual([len(item) for item in batches], [1, 2, 1])
        indices = pa.chunked_array([[3, 0, 2]], pa.uint16())
        taken, _ = self.read_stream(self.table_call("ma_table_take", handle, self.native_chunks(indices), CPU))
        self.assertTrue(taken.equals(table.take(indices.combine_chunks()), check_metadata=True))

    def test_null_rows_require_every_field_nullable_unlike_pyarrow(self):
        schema = pa.schema([pa.field("loose", pa.int64()), pa.field("strict", pa.int64(), nullable=False)])
        table = pa.table({"loose": [1, 2, 3], "strict": [4, 5, 6]}, schema=schema)
        handle = self.native_table(table)
        null_index = self.native_chunks(pa.chunked_array([[0, None]], pa.int64()))
        message = self.rejected(lambda out: self.lib.ma_table_take(self.context, handle, null_index, CPU, out),
                                EINVAL)
        self.assertIn("non-nullable", message)
        # PyArrow 20 returns a non-nullable field that contains a null.
        self.assertEqual(table.take(pa.array([0, None])).column("strict").null_count, 1)
        mask = self.native_chunks(pa.chunked_array([[True, None, True]]), "m")
        self.rejected(lambda out: self.lib.ma_table_filter(self.context, handle, mask, EMIT_NULL, CPU, out), EINVAL)
        dropped, _ = self.read_stream(self.table_call("ma_table_filter", handle, mask, DROP, CPU))
        self.assertTrue(dropped.equals(table.filter(pa.array([True, None, True]))))

    def test_stream_import_of_pyarrow_reader_keeps_batch_chunking(self):
        table = random_table(random.Random(9), 90)
        batches = table.to_batches()
        stream = ArrowArrayStream()
        pa.RecordBatchReader.from_batches(table.schema, batches)._export_to_c(c.addressof(stream))
        result = c.c_void_p()
        try:
            self.ok(self.lib.ma_table_import_stream(self.context, c.byref(stream), None, c.byref(result)))
        finally:
            release(stream)
        self.tables.append(result.value)
        info = self.table_info(result.value)
        self.assertEqual(info.num_ranges, sum(1 for batch in batches if batch.num_rows))
        for column in range(table.num_columns):
            self.assertEqual(self.chunk_info(self.column(result.value, column)).num_chunks, len(batches))
        actual, _ = self.read_stream(result.value)
        self.assertTrue(actual.equals(table, check_metadata=True))
        # A stream of plain columns is not a record batch stream.
        self.ok(self.lib.ma_chunked_export_stream(self.column(result.value, 0), c.byref(stream)))
        try:
            self.rejected(lambda out: self.lib.ma_table_import_stream(self.context, c.byref(stream), None, out),
                          EINVAL)
        finally:
            release(stream)

    def test_zero_column_and_zero_row_tables(self):
        rows_only = pa.Table.from_batches([pa.record_batch({"x": [1, 2, 3]}).select([])])
        handle = self.native_table(rows_only)
        actual, batches = self.read_stream(handle)
        self.assertEqual((actual.num_rows, actual.num_columns, len(batches)), (3, 0, 1))
        indices = pa.chunked_array([[2, None], [], [0]], pa.int64())
        taken = self.table_call("ma_table_take", handle, self.native_chunks(indices), CPU)
        # Without columns, index chunks alone define the output ranges.
        self.assertEqual([len(batch) for batch in self.read_stream(taken)[1]], [2, 1])
        # PyArrow 20 returns zero rows for this take.
        self.assertEqual(rows_only.take(indices.combine_chunks()).num_rows, 0)
        empty = pa.table({"x": pa.array([], pa.int32())}, metadata={b"m": b"v"})
        handle = self.native_table(empty)
        actual, batches = self.read_stream(handle)
        self.assertEqual(batches, [])
        self.assertTrue(actual.equals(empty, check_metadata=True))
        self.assertEqual(self.table_info(handle).num_ranges, 0)

    def test_explicit_coalescing_reports_copies(self):
        table = random_table(random.Random(3), 70)
        handle = self.native_table(table)
        label = table.column("label")
        combined = c.c_void_p()
        self.ok(self.lib.ma_chunked_combine(self.context, self.column(handle, 1), CPU, c.byref(combined)))
        self.columns.append(combined.value)
        array, _ = self.export_array(combined.value)
        self.assertTrue(array.equals(label.combine_chunks()))
        self.assertEqual(self.info(combined.value).copied_bytes,
                         sum(buffer.size for buffer in array.buffers() if buffer is not None))
        coalesced = self.table_call("ma_table_combine", handle, CPU)
        self.assertEqual(self.table_info(coalesced).num_ranges, 1)
        actual, _ = self.read_stream(coalesced)
        self.assertTrue(actual.equals(table, check_metadata=True))

    def test_distinct_chunk_dictionaries_stream_but_do_not_mix(self):
        field = pa.field("d", pa.dictionary(pa.int8(), pa.string()))
        column = pa.chunked_array([pa.DictionaryArray.from_arrays(pa.array([0, 1], pa.int8()), pa.array(["a", "b"])),
                                   pa.DictionaryArray.from_arrays(pa.array([0], pa.int8()), pa.array(["z"]))])
        table = pa.Table.from_arrays([column, pa.chunked_array([[1, 2, 3]], pa.int64())],
                                     schema=pa.schema([field, pa.field("n", pa.int64())]))
        handle = self.native_table(table)
        actual, batches = self.read_stream(handle)
        self.assertTrue(actual.equals(table))
        self.assertEqual([batch.column(0).dictionary.to_pylist() for batch in batches], [["a", "b"], ["z"]])
        mixed = self.native_chunks(pa.chunked_array([[2, 0]], pa.int64()))
        self.assertIn("dictionar", self.rejected(
            lambda out: self.lib.ma_table_take(self.context, handle, mixed, CPU, out), ENOTSUP, reserves=True))
        self.rejected(lambda out: self.lib.ma_table_combine(self.context, handle, CPU, out), ENOTSUP,
                      reserves=True)
        mask = self.native_chunks(pa.chunked_array([[False, True, True]]), "m")
        filtered, _ = self.read_stream(self.table_call("ma_table_filter", handle, mask, DROP, CPU))
        self.assertEqual(filtered.column("d").to_pylist(), ["b", "z"])

    def test_batches_outlive_table_and_context(self):
        table = random_table(random.Random(17), 40)
        context = self.new_context(1 << 30)
        handle = self.native_table(table, context)
        stream = ArrowArrayStream()
        self.ok(self.lib.ma_table_export_stream(handle, c.byref(stream)), context)
        self.tables.remove(handle)
        self.lib.ma_table_release(handle)
        for collection in list(self.collections):
            self.drop_collection(collection)
        for column in list(self.columns):
            self.drop_column(column)
        self.drop_context(context)
        reader = pa.RecordBatchReader._import_from_c(c.addressof(stream))
        self.assertTrue(reader.read_all().equals(table, check_metadata=True))

    def test_invalid_tables_and_selections_publish_nothing(self):
        table = pa.table({"a": [1, 2], "b": ["x", "y"]})
        handle = self.native_table(table)
        a, b = self.column(handle, 0), self.column(handle, 1)

        def create(schema, columns, rows, context=None):
            exported = ArrowSchema()
            schema._export_to_c(c.addressof(exported))
            try:
                return self.rejected(lambda out: self.lib.ma_table_create(
                    context or self.context, c.byref(exported), (c.c_void_p * len(columns))(*columns),
                    len(columns), rows, out), EINVAL)
            finally:
                release(exported)

        create(table.schema, [a, b], 3)
        create(table.schema, [b, a], 2)
        create(table.schema, [a], 2)
        create(table.schema.with_metadata({b"k": b"v"}).set(0, pa.field("a", pa.int64(), metadata={b"x": b""})),
               [a, b], 2)
        foreign = self.native_table(table, self.new_context())
        create(table.schema, [a, self.column(foreign, 1)], 2)
        start, length = c.c_int64(-1), c.c_int64(-1)
        self.assertEqual(self.lib.ma_table_get_range(handle, 1, c.byref(start), c.byref(length), None, None), EINVAL)
        self.assertEqual((start.value, length.value), (-1, -1))
        valid = self.native_chunks(pa.chunked_array([[1]], pa.int64()))
        beyond = self.native_chunks(pa.chunked_array([[2]], pa.int64()))
        fixed_list = self.native_table(pa.table({"a": [1, 2], "b": pa.array([[1, 2], [3, 4]], pa.list_(pa.int64(), 2))}))
        self.rejected(lambda out: self.lib.ma_table_take(self.context, fixed_list, valid, GPU, out), ENOTSUP)
        self.rejected(lambda out: self.lib.ma_table_take(self.context, handle, beyond, CPU, out), EINVAL)
        self.rejected(lambda out: self.lib.ma_table_take(self.context, foreign, valid, CPU, out), EINVAL)
        self.rejected(lambda out: self.lib.ma_table_filter(self.context, handle, valid, DROP, CPU, out), EINVAL)


if __name__ == "__main__":
    unittest.main()
