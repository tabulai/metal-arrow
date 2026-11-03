"""PyArrow-oracle tests for schema-preserving native take/filter.

The native core never calls PyArrow: pyarrow.compute supplies independent
expected values, and PyArrow consumes exported results through the C interface.
MA_S1_ARROW_STORAGE=metal runs every case with CPU-readable shared Metal storage.
"""

import ctypes as c
import random
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from test_native_arrow import (ArrowSchema, NativeArrowCase, nested_fixture, pandas_fixture,
                               primitive_fixtures, release)


CPU, GPU, AUTO = 1, 2, 3
DROP, EMIT_NULL = 0, 1
EINVAL, ENOTSUP, EOVERFLOW, EOOM = 1, 2, 3, 4
INDEX_TYPES = (pa.int8(), pa.uint8(), pa.int16(), pa.uint16(),
               pa.int32(), pa.uint32(), pa.int64(), pa.uint64())
BEHAVIOR = {DROP: "drop", EMIT_NULL: "emit_null"}


def fixture_indices(length, dtype):
    if not length:
        return pa.array([None, None], type=dtype)
    return pa.array([length - 1, 0, None, length // 2, length // 2, 0, None, length - 1], type=dtype)


def fixture_mask(length):
    return pa.array([None if row % 5 == 2 else row % 3 != 1 for row in range(length)], type=pa.bool_())


def nested_type():
    return pa.list_(pa.field("item", pa.struct([
        pa.field("id", pa.int32(), nullable=False),
        pa.field("label", pa.large_string(), metadata={b"k": b"\x00v"}),
        pa.field("xy", pa.list_(pa.field("c", pa.float64(), nullable=False), 2)),
        pa.field("flag", pa.bool_()),
        pa.field("code", pa.dictionary(pa.int16(), pa.string())),
    ])))


def random_nested(rng, length):
    def item():
        if rng.random() < 0.15:
            return None
        return {
            "id": rng.randrange(-1000, 1000),
            "label": None if rng.random() < 0.2 else
            "".join(rng.choice("aé東\x00z") for _ in range(rng.randrange(5))),
            "xy": None if rng.random() < 0.2 else [rng.uniform(-1, 1), -0.0],
            "flag": None if rng.random() < 0.2 else rng.random() < 0.5,
            "code": None if rng.random() < 0.2 else rng.choice(["p", "q", "東"]),
        }
    rows = [None if rng.random() < 0.15 else [item() for _ in range(rng.randrange(4))]
            for _ in range(length + 5)]
    return pa.array(rows, type=nested_type()).slice(3, length)


def random_indices(rng, length, count, dtype=pa.int64()):
    values = []
    while len(values) < count:
        kind = rng.random()
        if kind < 0.2 or not length:
            values.append(None)
        elif kind < 0.35:  # ascending blocks coalesce into native runs
            start = rng.randrange(length)
            values.extend(range(start, min(length, start + rng.randrange(1, 20))))
        else:
            values.append(rng.randrange(length))
    return pa.array(values[:count], type=dtype)


def random_mask(rng, length):
    values = []
    while len(values) < length:  # runs cross whole bytes and partial words
        values.extend([rng.choice((True, False, None))] * rng.randrange(1, 40))
    return pa.array(values[:length], type=pa.bool_())


def split(rng, values):
    chunks, start = [], 0
    while start < len(values):
        size = rng.choice((0, 1, 3, 8, 17, 64))
        chunks.append(values[start:start + size])
        start += size
    chunks.extend([] for _ in range(rng.randrange(2)))
    return chunks


class NativeSelectionCase(NativeArrowCase):
    """Selection bindings and chunk helpers shared by S1 selection/table suites."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p = c.POINTER
        take = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_int, p(c.c_void_p)]
        select = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint32, c.c_int, p(c.c_void_p)]
        for name, arguments in (("ma_column_take", take), ("ma_chunked_take", take),
                                ("ma_column_filter", select), ("ma_chunked_filter", select)):
            function = getattr(cls.lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        cls.lib.ma_chunked_combine.argtypes = [c.c_void_p, c.c_void_p, c.c_int, p(c.c_void_p)]
        cls.lib.ma_chunked_combine.restype = c.c_int

    def setUp(self):
        super().setUp()
        # Shared Metal storage rounds every buffer to a VM page; keep the
        # randomized nested cases inside one budget on either storage kind.
        self.context = self.new_context(1 << 30)

    def take(self, values, indices, execution=CPU):
        result = c.c_void_p()
        self.ok(self.lib.ma_column_take(self.context, values, indices, execution, c.byref(result)))
        self.columns.append(result.value)
        return result.value

    def filter(self, values, selection, mode=DROP, execution=CPU):
        result = c.c_void_p()
        self.ok(self.lib.ma_column_filter(self.context, values, selection, mode, execution,
                                          c.byref(result)))
        self.columns.append(result.value)
        return result.value

    def chunked_take(self, values, indices):
        result = c.c_void_p()
        self.ok(self.lib.ma_chunked_take(self.context, values, indices, CPU, c.byref(result)))
        self.collections.append(result.value)
        return result.value

    def chunked_filter(self, values, selection, mode=DROP):
        result = c.c_void_p()
        self.ok(self.lib.ma_chunked_filter(self.context, values, selection, mode, AUTO,
                                           c.byref(result)))
        self.collections.append(result.value)
        return result.value

    def import_chunked(self, value, field):
        return self.create_chunks([self.import_value(chunk, field) for chunk in value.chunks], field)

    def exported_chunks(self, handle):
        return [self.export_array(self.get_chunk(handle, index))
                for index in range(self.chunk_info(handle).num_chunks)]

    def collection_field(self, handle):
        schema = ArrowSchema()
        self.ok(self.lib.ma_chunked_export_schema(handle, c.byref(schema)))
        try:
            return pa.Field._import_from_c(c.addressof(schema))
        finally:
            release(schema)

    def rejected(self, call, expected, reserves=False):
        """Check status, untouched output and unchanged accounting; return the diagnostic.

        Unless reserves is set, the peak is unchanged too: the call failed before
        reserving any scratch or output, not after rolling an allocation back.
        """
        before = self.memory()
        output = c.c_void_p(17)
        status = call(c.byref(output))
        message = self.diagnostic()  # memory_info below replaces the latest context status
        self.assertEqual(status, expected, message)
        self.assertEqual(output.value, 17)
        after = self.memory()
        self.assertEqual((after.owned, after.reserved, after.allocation_count),
                         (before.owned, before.reserved, before.allocation_count))
        if not reserves:
            self.assertEqual(after.peak, before.peak, message)
        return message

    def assert_selected(self, handle, expected, field):
        actual, actual_field = self.export_array(handle)
        self.assertTrue(actual.equals(expected), (expected, actual))
        self.assertTrue(actual_field.equals(field, check_metadata=True), (field, actual_field))
        self.assertEqual(actual.offset, 0)
        info = self.info(handle)
        self.assertEqual((info.length, info.null_count, info.offset), (len(expected), expected.null_count, 0))
        return actual


class NativeSelectionTests(NativeSelectionCase):
    def layouts(self):
        batch = nested_fixture()
        return primitive_fixtures() + [batch.column(0), batch.column(1), random_nested(random.Random(7), 9)]

    def test_take_matches_pyarrow_for_every_imported_layout_and_index_type(self):
        for number, source in enumerate(self.layouts()):
            dtype = INDEX_TYPES[number % len(INDEX_TYPES)]
            with self.subTest(dtype=str(source.type), indices=str(dtype)):
                field = pa.field("列", source.type, metadata={b"a\x00b": b"value\xff", b"empty": b""})
                indices = fixture_indices(len(source), dtype)
                handle = self.take(self.import_value(source, field), self.import_value(indices))
                actual = self.assert_selected(handle, pc.take(source, indices), field)
                if pa.types.is_dictionary(source.type):
                    self.assertTrue(actual.dictionary.equals(source.dictionary))
                    self.assertTrue(actual.type.ordered)

    def test_filter_matches_pyarrow_for_every_layout_and_null_selection(self):
        for source in self.layouts():
            mask = fixture_mask(len(source))
            field = pa.field("值", source.type, metadata={b"m": b"\x00"})
            values, selection = self.import_value(source, field), self.import_value(mask)
            for mode, name in BEHAVIOR.items():
                with self.subTest(dtype=str(source.type), null_selection=name):
                    expected = pc.filter(source, mask, null_selection_behavior=name)
                    self.assert_selected(self.filter(values, selection, mode), expected, field)

    def test_randomized_nested_and_bitmap_selection_against_pyarrow(self):
        rng = random.Random(20261020)
        for trial in range(12):
            length = rng.choice((0, 1, 7, 8, 9, 63, 64, 65, 300))
            sources = [
                random_nested(rng, length),
                pa.array([rng.choice((True, False, None)) for _ in range(length + 13)]).slice(5, length),
                pa.array([None if rng.random() < 0.3 else rng.randrange(1 << 40) for _ in range(length)],
                         type=pa.int64()),
                pa.array([None if rng.random() < 0.3 else "x" * rng.randrange(9) for _ in range(length + 2)],
                         type=pa.string()).slice(2, length),
            ]
            indices = random_indices(rng, length, rng.randrange(2 * length + 3), rng.choice(INDEX_TYPES[4:]))
            mask = random_mask(rng, length + 3).slice(3, length)
            native_indices, native_mask = self.import_value(indices), self.import_value(mask)
            for source in sources:
                field = pa.field("v", source.type)
                values = self.import_value(source, field)
                with self.subTest(trial=trial, dtype=str(source.type), operation="take"):
                    self.assert_selected(self.take(values, native_indices), pc.take(source, indices), field)
                for mode, name in BEHAVIOR.items():
                    with self.subTest(trial=trial, dtype=str(source.type), operation=name):
                        expected = pc.filter(source, mask, null_selection_behavior=name)
                        self.assert_selected(self.filter(values, native_mask, mode), expected, field)

    def test_null_rows_with_nonempty_source_segments_become_empty(self):
        # Arrow lets a null list/string row keep a nonempty segment; PyArrow
        # builders never produce one, so construct those producers explicitly.
        lists = pa.ListArray.from_arrays(pa.array([0, 2, 5, 6, 8], pa.int32()), pa.array(range(8)),
                                         mask=pa.array([False, True, False, True]))
        strings = pa.StringArray.from_buffers(
            4, pa.py_buffer(bytes(pa.array([0, 1, 4, 6, 9], pa.int32()).buffers()[1])),
            pa.py_buffer(b"aBBBccDDD"), pa.py_buffer(bytes([0b0101])))
        indices = pa.array([1, 0, None, 3, 2, 2], type=pa.int64())
        mask = pa.array([True, True, None, True])
        for source in (lists, strings):
            values = self.import_value(source)
            outputs = {"take": (self.take(values, self.import_value(indices)), pc.take(source, indices)),
                       "filter": (self.filter(values, self.import_value(mask), EMIT_NULL),
                                  pc.filter(source, mask, null_selection_behavior="emit_null"))}
            for operation, (handle, expected) in outputs.items():
                with self.subTest(dtype=str(source.type), operation=operation):
                    actual, _ = self.export_array(handle)
                    self.assertTrue(actual.equals(expected))
                    offsets = np.frombuffer(actual.buffers()[1], np.int32)[:len(actual) + 1].tolist()
                    lengths = [offsets[row + 1] - offsets[row] for row in range(len(actual))]
                    valid = actual.is_valid().to_pylist()
                    self.assertTrue(all(length == 0 for length, ok in zip(lengths, valid) if not ok), lengths)
                    stored = len(actual.values) if pa.types.is_list(actual.type) else actual.buffers()[2].size
                    self.assertEqual(offsets[-1], sum(lengths))
                    self.assertEqual(stored, sum(lengths))

    def test_pandas_batch_selection_preserves_index_categories_timezone_and_metadata(self):
        frame, batch = pandas_fixture()
        values = self.import_value(batch)
        indices = pa.array([3, 1, 0, 3], type=pa.int32())
        taken = self.export_batch(self.take(values, self.import_value(indices)))
        self.assertTrue(taken.equals(batch.take(indices)))
        self.assertTrue(taken.schema.equals(batch.schema, check_metadata=True))
        pd.testing.assert_frame_equal(taken.to_pandas(), frame.iloc[[3, 1, 0, 3]])
        mask = pa.array([True, None, False, True])
        filtered = self.export_batch(self.filter(values, self.import_value(mask)))
        self.assertTrue(filtered.equals(batch.filter(mask)))
        self.assertTrue(filtered.schema.equals(batch.schema, check_metadata=True))
        pd.testing.assert_frame_equal(filtered.to_pandas(), frame.iloc[[0, 3]])
        # A batch root is a non-nullable struct, so a take cannot add null rows.
        # PyArrow's table take would instead push nulls into each child column.
        null_index = self.import_value(pa.array([0, None]))
        self.rejected(lambda out: self.lib.ma_column_take(self.context, values, null_index, CPU, out), EINVAL)

    def test_geoarrow_selection_preserves_extension_child_and_schema_metadata(self):
        batch = nested_fixture()
        values = self.import_value(batch)
        indices = pa.array([2, 0, 0, 3], type=pa.uint16())
        taken = self.export_batch(self.take(values, self.import_value(indices)))
        self.assertTrue(taken.equals(batch.take(indices)))
        self.assertTrue(taken.schema.equals(batch.schema, check_metadata=True))
        geometry = batch.schema.field("geometry")
        column = self.import_value(batch.column(0), geometry)
        mask = pa.array([None, True, False, True])
        expected = pc.filter(batch.column(0), mask, null_selection_behavior="emit_null")
        self.assert_selected(self.filter(column, self.import_value(mask), EMIT_NULL), expected, geometry)

    def test_non_nullable_root_rejects_introduced_nulls_but_keeps_source_nulls(self):
        field = pa.field("strict", pa.int64(), nullable=False, metadata={b"k": b"v"})
        # Import preserves, rather than validates, a producer's nullability flag.
        values = self.import_value(pa.array([10, None, 30]), field)
        null_index = self.import_value(pa.array([0, None], type=pa.int64()))
        message = self.rejected(
            lambda out: self.lib.ma_column_take(self.context, values, null_index, CPU, out), EINVAL)
        self.assertIn("non-nullable", message)
        mask = self.import_value(pa.array([True, None, True]))
        self.rejected(lambda out: self.lib.ma_column_filter(self.context, values, mask, EMIT_NULL, CPU, out),
                      EINVAL)
        self.assert_selected(self.filter(values, mask, DROP), pa.array([10, 30]), field)
        source_null = self.take(values, self.import_value(pa.array([1, 2])))
        self.assert_selected(source_null, pa.array([None, 30], type=pa.int64()), field)

        chunks = self.import_chunked(pa.chunked_array([[10], [None, 30]], type=pa.int64()), field)
        index_chunks = self.import_chunked(pa.chunked_array([[0], [2, None]], type=pa.int64()),
                                           pa.field("i", pa.int64()))
        self.rejected(lambda out: self.lib.ma_chunked_take(self.context, chunks, index_chunks, CPU, out), EINVAL)
        mask_chunks = self.import_chunked(pa.chunked_array([[True, None], [True]]), pa.field("m", pa.bool_()))
        self.rejected(lambda out: self.lib.ma_chunked_filter(self.context, chunks, mask_chunks, EMIT_NULL,
                                                             CPU, out), EINVAL)

    def test_chunked_take_follows_index_chunks_across_empty_value_chunks(self):
        field = pa.field("s", pa.large_string(), metadata={b"k": b"v"})
        source = pa.chunked_array([["a", None], [], ["東京", ""], ["z"]], type=pa.large_string())
        index_field = pa.field("i", pa.uint32())
        indices = pa.chunked_array([[4, 0, None], [], [3, 3, 2, 1]], type=pa.uint32())
        values = self.import_chunked(source, field)
        result = self.chunked_take(values, self.import_chunked(indices, index_field))
        self.assertEqual(self.chunk_offsets(result), [0, 3, 3, 7])
        combined = source.combine_chunks()
        for (actual, actual_field), expected in zip(self.exported_chunks(result), indices.chunks):
            self.assertTrue(actual.equals(pc.take(combined, expected)))
            self.assertTrue(actual_field.equals(field, check_metadata=True))
        none = self.chunked_take(values, self.create_chunks([], index_field))
        self.assertEqual(self.chunk_info(none).num_chunks, 0)
        self.assertTrue(self.collection_field(none).equals(field, check_metadata=True))

        # Slices of one nested array share their dictionaries byte for byte.
        nested = random_nested(random.Random(11), 40)
        pieces = pa.chunked_array([nested.slice(0, 13), nested.slice(13, 0), nested.slice(13, 27)])
        nested_field = pa.field("nested", nested.type, metadata={b"geo": b"none"})
        index_values = random_indices(random.Random(12), 40, 60)
        result = self.chunked_take(self.import_chunked(pieces, nested_field),
                                   self.import_chunked(pa.chunked_array([index_values]),
                                                       pa.field("i", index_values.type)))
        (actual, _), = self.exported_chunks(result)
        self.assertTrue(actual.equals(pc.take(nested, index_values)))

    def test_chunked_filter_keeps_value_chunks_with_independent_selection_chunks(self):
        field = pa.field("x", pa.int64(), metadata={b"chunked": b"yes"})
        mask_field = pa.field("m", pa.bool_())
        source = pa.chunked_array([[1, 2, 3], [4, 5], [], [6]], type=pa.int64())
        mask = pa.chunked_array([[True, False], [True, True, None], [True]])
        values = self.import_chunked(source, field)
        native_mask = self.import_chunked(mask, mask_field)
        expected = {DROP: [[1, 3], [4], [], [6]], EMIT_NULL: [[1, 3], [4, None], [], [6]]}
        for mode, name in BEHAVIOR.items():
            with self.subTest(null_selection=name):
                result = self.chunked_filter(values, native_mask, mode)
                chunks = self.exported_chunks(result)
                self.assertEqual([array.to_pylist() for array, _ in chunks], expected[mode])
                self.assertTrue(all(chunk_field.equals(field, check_metadata=True) for _, chunk_field in chunks))
                # PyArrow 20 chunks by aligned pieces instead; logical rows agree.
                oracle = pc.filter(source, mask, null_selection_behavior=name)
                self.assertEqual(sum(expected[mode], []), oracle.to_pylist())

    def test_randomized_chunked_selection_with_independent_boundaries(self):
        rng = random.Random(3021)
        field = pa.field("x", pa.int64(), metadata={b"trial": b"chunked"})
        for trial in range(16):
            length = rng.randrange(200)
            data = [None if rng.random() < 0.25 else rng.randrange(-50, 50) for _ in range(length)]
            source = pa.chunked_array(split(rng, data), type=pa.int64())
            mask_rows = random_mask(rng, length)
            mask = pa.chunked_array(split(rng, mask_rows.to_pylist()), type=pa.bool_())
            index_rows = random_indices(rng, length, rng.randrange(150))
            indices = pa.chunked_array(split(rng, index_rows.to_pylist()), type=pa.int64())
            values = self.import_chunked(source, field)
            with self.subTest(trial=trial, operation="take"):
                result = self.chunked_take(values, self.import_chunked(indices, pa.field("i", pa.int64())))
                self.assertEqual(self.chunk_info(result).num_chunks, indices.num_chunks)
                combined = pa.array(data, type=pa.int64())
                for (actual, _), expected in zip(self.exported_chunks(result), indices.chunks):
                    self.assertTrue(actual.equals(pc.take(combined, expected)))
            native_mask = self.import_chunked(mask, pa.field("m", pa.bool_()))
            for mode, name in BEHAVIOR.items():
                with self.subTest(trial=trial, operation=name):
                    result = self.chunked_filter(values, native_mask, mode)
                    chunks = self.exported_chunks(result)
                    self.assertEqual(len(chunks), source.num_chunks)
                    start = 0
                    for (actual, _), chunk in zip(chunks, source.chunks):
                        expected = pc.filter(chunk, mask_rows.slice(start, len(chunk)), null_selection_behavior=name)
                        self.assertTrue(actual.equals(expected))
                        start += len(chunk)

    def test_chunked_dictionary_take_requires_identical_dictionaries(self):
        dictionary = pa.array(["é", "東京", "a"])
        field = pa.field("d", pa.dictionary(pa.int8(), pa.string(), ordered=True), metadata={b"k": b"v"})
        index_field = pa.field("i", pa.int64())

        def encoded(indices, values):
            return pa.DictionaryArray.from_arrays(pa.array(indices, pa.int8()), values, ordered=True)

        shared = pa.chunked_array([encoded([0, 2], dictionary), encoded([1, None], dictionary)])
        result = self.chunked_take(self.import_chunked(shared, field),
                                   self.import_chunked(pa.chunked_array([[3, 0, 2, 1]], pa.int64()), index_field))
        (actual, actual_field), = self.exported_chunks(result)
        self.assertEqual(actual.to_pylist(), [None, "é", "東京", "a"])
        self.assertTrue(actual.dictionary.equals(dictionary))
        self.assertTrue(actual_field.equals(field, check_metadata=True))

        distinct = pa.chunked_array([encoded([0, 2], dictionary), encoded([0], pa.array(["z"]))])
        values = self.import_chunked(distinct, field)
        mixed = self.import_chunked(pa.chunked_array([[2, 0]], pa.int64()), index_field)
        message = self.rejected(lambda out: self.lib.ma_chunked_take(self.context, values, mixed, CPU, out),
                                ENOTSUP, reserves=True)
        self.assertIn("dictionar", message)
        separate = self.chunked_take(values, self.import_chunked(pa.chunked_array([[1, 0], [2]], pa.int64()),
                                                                 index_field))
        self.assertEqual([array.dictionary.to_pylist() for array, _ in self.exported_chunks(separate)],
                         [["é", "東京", "a"], ["z"]])
        mask = self.import_chunked(pa.chunked_array([[False, True, True]]), pa.field("m", pa.bool_()))
        filtered = self.exported_chunks(self.chunked_filter(values, mask))
        self.assertEqual([array.to_pylist() for array, _ in filtered], [["a"], ["z"]])
        self.assertEqual([array.dictionary.to_pylist() for array, _ in filtered], [["é", "東京", "a"], ["z"]])

    def test_outputs_share_dictionaries_charge_scratch_and_outlive_inputs(self):
        source = pa.array(["alpha", None, "東京", "", "omega"] * 20)
        values = self.import_value(source)
        indices = pa.array(list(range(99, -1, -3)), type=pa.int32())
        native_indices = self.import_value(indices)
        before = self.memory()
        handle = self.take(values, native_indices)
        after, info = self.memory(), self.info(handle)
        self.assertEqual(after.owned - before.owned, info.owned_capacity_bytes)
        self.assertEqual(after.reserved, 0)
        # Peak includes the 34 int32 indices widened to 64-bit picks, held alongside the output reservation.
        self.assertGreater(after.peak, before.total + info.owned_capacity_bytes)
        self.assertGreater(info.copied_bytes, 0)

        encoded = source.dictionary_encode()
        dictionary_column = self.import_value(encoded)
        before = self.memory()
        decoded = self.take(dictionary_column, native_indices)
        added, decoded_info = self.memory().owned - before.owned, self.info(decoded)
        self.assertLess(added, decoded_info.owned_capacity_bytes)
        input_dictionary = self.export_array(dictionary_column)[0].dictionary
        output = self.export_array(decoded)[0]
        self.assertEqual(output.dictionary.buffers()[2].address, input_dictionary.buffers()[2].address)
        self.assertTrue(output.equals(pc.take(encoded, indices)))

        array, schema = self.export_raw(handle)
        for column in (values, native_indices, handle, dictionary_column, decoded):
            self.drop_column(column)
        self.drop_context(self.context)
        try:
            field = pa.Field._import_from_c(c.addressof(schema))
            exported = pa.Array._import_from_c(c.addressof(array), field.type)
            exported.validate(full=True)
            self.assertTrue(exported.equals(pc.take(source, indices)))
        finally:
            release(array)
            release(schema)

    def test_budget_exhaustion_and_offset_limits_publish_nothing(self):
        case_context = self.context
        source = pa.array(range(4096), type=pa.int64())
        # 64-bit indices are read in place without scratch, so output admission fails.
        indices = pa.array(range(4096), type=pa.int64())
        probe = self.new_context()
        self.import_value(source, context=probe)
        self.import_value(indices, context=probe)
        inputs = self.memory(probe).total
        limited = self.new_context(inputs + 4096)
        values = self.import_value(source, context=limited)
        native_indices = self.import_value(indices, context=limited)
        self.context = limited
        self.rejected(lambda out: self.lib.ma_column_take(limited, values, native_indices, CPU, out), EOOM,
                      reserves=True)

        self.context = case_context
        repeat = self.import_value(pa.array([0] * 2049, type=pa.int64()))
        text = "x" * (1 << 20)
        narrow = self.import_value(pa.array([text]))
        self.rejected(lambda out: self.lib.ma_column_take(self.context, narrow, repeat, CPU, out), EOVERFLOW,
                      reserves=True)
        wide = self.import_value(pa.array([text], type=pa.large_string()))
        self.rejected(lambda out: self.lib.ma_column_take(self.context, wide, repeat, CPU, out), EOOM,
                      reserves=True)
        # list<null> has no child buffers: 64-bit list offsets can address 2^31 rows.
        nulls = pa.nulls(1 << 20)
        narrow_list = self.import_value(pa.ListArray.from_arrays(pa.array([0, 1 << 20], pa.int32()), nulls))
        self.rejected(lambda out: self.lib.ma_column_take(self.context, narrow_list, repeat, CPU, out),
                      EOVERFLOW, reserves=True)
        wide_list = self.import_value(pa.LargeListArray.from_arrays(pa.array([0, 1 << 20], pa.int64()), nulls))
        result, _ = self.export_array(self.take(wide_list, repeat))
        self.assertEqual((len(result), result.offsets[-1].as_py()), (2049, 2049 << 20))
        self.assertEqual(result.values.null_count, 2049 << 20)

    def test_invalid_arguments_publish_nothing(self):
        values = self.import_value(pa.array([1, 2, 3], pa.int64()))
        valid = self.import_value(pa.array([0, 2], pa.int64()))
        take_cases = {
            "execution": (valid, 0, EINVAL),
            "range": (self.import_value(pa.array([0, 3], pa.uint8())), CPU, EINVAL),
            "negative": (self.import_value(pa.array([-1], pa.int16())), CPU, EINVAL),
            "float": (self.import_value(pa.array([0.0])), CPU, EINVAL),
            "dictionary": (self.import_value(pa.array([0]).dictionary_encode()), CPU, EINVAL),
            "boolean": (self.import_value(pa.array([True])), AUTO, EINVAL),
        }
        if self.storage_kind == 1:  # CPU storage has no GPU route; Metal storage runs one
            take_cases["gpu"] = (valid, GPU, ENOTSUP)
        for name, (indices, execution, status) in take_cases.items():
            with self.subTest(operation="take", case=name):
                self.rejected(lambda out: self.lib.ma_column_take(self.context, values, indices, execution, out),
                              status)
        mask = self.import_value(pa.array([True, False, True]))
        filter_cases = {
            "behavior": (mask, 7, CPU, EINVAL),
            "length": (self.import_value(pa.array([True, False])), DROP, CPU, EINVAL),
            "integer": (values, DROP, CPU, EINVAL),
        }
        if self.storage_kind == 1:
            filter_cases["gpu"] = (mask, DROP, GPU, ENOTSUP)
        for name, (selection, mode, execution, status) in filter_cases.items():
            with self.subTest(operation="filter", case=name):
                self.rejected(lambda out: self.lib.ma_column_filter(self.context, values, selection, mode,
                                                                    execution, out), status)
        foreign = self.import_value(pa.array([0]), context=self.new_context())
        self.assertIn("another context", self.rejected(
            lambda out: self.lib.ma_column_take(self.context, values, foreign, CPU, out), EINVAL))

        chunks = self.import_chunked(pa.chunked_array([[1, 2], [3]], pa.int64()), pa.field("x", pa.int64()))
        no_float_chunks = self.create_chunks([], pa.field("f", pa.float64()))
        short_mask = self.import_chunked(pa.chunked_array([[True], [False]]), pa.field("m", pa.bool_()))
        index_chunks = self.import_chunked(pa.chunked_array([[0]], pa.int64()), pa.field("i", pa.int64()))
        self.rejected(lambda out: self.lib.ma_chunked_take(self.context, chunks, no_float_chunks, CPU, out),
                      EINVAL)
        if self.storage_kind == 1:
            self.rejected(lambda out: self.lib.ma_chunked_take(self.context, chunks, index_chunks, GPU, out),
                          ENOTSUP)
        self.rejected(lambda out: self.lib.ma_chunked_filter(self.context, chunks, short_mask, DROP, CPU, out),
                      EINVAL)
        out_of_range = self.import_chunked(pa.chunked_array([[0], [], [3]], pa.int64()), pa.field("i", pa.int64()))
        self.rejected(lambda out: self.lib.ma_chunked_take(self.context, chunks, out_of_range, CPU, out), EINVAL)


if __name__ == "__main__":
    unittest.main()
