"""Forced-GPU column, chunk and table routes against PyArrow 20.

Runs on Metal storage whatever MA_S1_ARROW_STORAGE says, with contexts that
poison unwritten output. Every GPU result is compared with PyArrow and with the
native CPU route. A core without Metal skips these tests;
tests/s1/test_native_gpu.py asserts its refusals.
"""
import ctypes as c
from decimal import Decimal
import math
import random
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from test_native_arrow import Options
from test_native_selection import CPU, DROP, EINVAL, EMIT_NULL, ENOTSUP, GPU, split
from test_native_sort import AT_END, AT_START, ORDERS, PLACEMENTS, SortKey, sortable_fixtures
from test_native_table import NativeTableCase

POISON_UNWRITTEN = 1
BEHAVIOR = {DROP: "drop", EMIT_NULL: "emit_null"}
INDEX_TYPES = (pa.int8(), pa.uint8(), pa.int16(), pa.uint16(), pa.int32(), pa.uint32(), pa.int64(), pa.uint64())


def selectable_fixtures(rng, length):
    """Every layout with a GPU selection route; floats avoid NaN so PyArrow equality applies."""
    def some(make):
        return [None if rng.random() < 0.2 else make() for _ in range(length)]
    integers = [pa.array(some(lambda: rng.randrange(-100, 100)), dtype) for dtype in (pa.int8(), pa.int16(), pa.int32(), pa.int64())]
    integers += [pa.array(some(lambda: rng.randrange(0, 200)), dtype) for dtype in (pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64())]
    nested = pa.StructArray.from_arrays(
        [pa.array(some(lambda: rng.randrange(9)), pa.int32()), pa.array(some(lambda: rng.random() < 0.5), pa.bool_()),
         pa.StructArray.from_arrays([pa.array(some(lambda: rng.random()), pa.float64())], ["d"])],
        ["a", "b", "c"], mask=pa.array([rng.random() < 0.2 for _ in range(length)], pa.bool_()))
    return integers + [
        pa.array(np.array([rng.random() for _ in range(length)], np.float16)),
        pa.array(some(lambda: rng.random() - 0.5), pa.float32()),
        pa.array(some(lambda: rng.choice((-0.0, 0.0, 1.5, -math.inf, math.inf, 5e-324))), pa.float64()),
        pa.array(some(lambda: rng.random() < 0.5), pa.bool_()),
        pa.array(some(lambda: rng.randrange(-5, 5)), pa.date32()),
        pa.array(some(lambda: rng.randrange(1 << 40)), pa.timestamp("ns", tz="Asia/Tokyo")),
        pa.array(some(lambda: rng.randrange(-9, 9)), pa.duration("ms")),
        pa.array(some(lambda: Decimal(rng.randrange(-10 ** 6, 10 ** 6)) / 100), pa.decimal128(12, 2)),
        pa.array(some(lambda: rng.randrange(-10 ** 30, 10 ** 30)), pa.decimal256(40, 0)),
        pa.array(some(lambda: bytes(rng.randrange(256) for _ in range(5))), pa.binary(5)),
        pa.array(some(lambda: b""), pa.binary(0)),
        pa.nulls(length),
        nested,
        pa.array(some(lambda: rng.choice(("x", "y", "東京", ""))), pa.string()).dictionary_encode(),
        pa.DictionaryArray.from_arrays(pa.array(some(lambda: rng.randrange(4)), pa.int32()), pa.array([7, None, -1, 7])),
        pa.array(some(lambda: rng.choice(("", "a", "東京", "x" * 73))), pa.string()),
        pa.array(some(lambda: rng.choice(("", "large_utf8", "🚀" * 19))), pa.large_string()),
        pa.array(some(lambda: bytes(rng.randrange(256) for _ in range(rng.choice((0, 3, 68))))), pa.binary()),
        pa.array(some(lambda: bytes(rng.randrange(256) for _ in range(rng.choice((0, 5, 71))))), pa.large_binary()),
        pa.array(["" for _ in range(length)], pa.string()),
        pa.array([None] * length, pa.string()),
        pa.array(some(lambda: [None if rng.random() < 0.2 else rng.randrange(-50, 50)
                               for _ in range(rng.randrange(0, 4))]), pa.list_(pa.int64())),
        pa.array(some(lambda: [None if rng.random() < 0.2 else rng.choice(("", "s", "é"))
                               for _ in range(rng.randrange(0, 4))]), pa.large_list(pa.string())),
        pa.array(some(lambda: [[rng.randrange(9) for _ in range(rng.randrange(0, 3))]
                               for _ in range(rng.randrange(0, 3))]), pa.list_(pa.list_(pa.int16()))),
    ] + garbage_under_nulls(rng, length) + [
        # A dictionary under a struct; chunk slices import their own copies of it.
        pa.StructArray.from_arrays([pa.array(some(lambda: rng.choice(("p", "q", "r"))), pa.string()).dictionary_encode(),
                                    pa.array(some(lambda: rng.randrange(9)), pa.int16())],
                                   ["d", "x"], mask=pa.array([rng.random() < 0.2 for _ in range(length)], pa.bool_())),
        pa.StructArray.from_arrays([pa.array(some(lambda: rng.choice(("", "u", "v"))), pa.string()),
                                    pa.array(some(lambda: [rng.randrange(9) for _ in range(rng.randrange(0, 3))]),
                                             pa.list_(pa.int32()))],
                                   ["s", "l"], mask=pa.array([rng.random() < 0.2 for _ in range(length)], pa.bool_())),
    ]


def garbage_under_nulls(rng, length):
    """Set payload bits/spans under null slots, which outputs must zero or skip."""
    valid_list = [rng.random() >= 0.25 for _ in range(length)]
    valid = pa.array(valid_list, pa.bool_()).buffers()[1]
    ones = pa.array([True] * length, pa.bool_()).buffers()[1]
    result = [
        pa.Array.from_buffers(pa.bool_(), length, [valid, ones]),
        pa.Array.from_buffers(pa.int32(), length, [valid, pa.py_buffer(np.full(length, -7, np.int32).tobytes())]),
    ]
    if length:
        offsets = pa.array(list(range(0, 2 * length + 1, 2)), pa.int32())
        result.append(pa.StringArray.from_buffers(length, offsets.buffers()[1], pa.py_buffer(b"xy" * length),
                                                  null_bitmap=valid))
        mask = pa.array([not flag for flag in valid_list], pa.bool_())
        result.append(pa.ListArray.from_arrays(offsets, pa.array(list(range(2 * length)), pa.int32()), mask=mask))
    return result


class NativeGPUColumnTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        signatures = {
            "ma_column_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
            "ma_chunked_sort_indices": [v, v, c.c_uint32, c.c_uint32, c.c_int, p(v)],
            "ma_table_sort_indices": [v, v, p(SortKey), c.c_int64, c.c_uint32, c.c_int, p(v)],
            "ma_column_invert_permutation": [v, v, c.c_int, p(v)],
            "ma_chunked_invert_permutation": [v, v, c.c_int, p(v)],
            "ma_buffer_zeros": [v, c.c_uint64, p(v)],
        }
        for name, arguments in signatures.items():
            function = getattr(cls.lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        options, context, probe = Options(c.sizeof(Options), 1, 2, 0, 1 << 20, 0), c.c_void_p(), c.c_void_p()
        assert cls.lib.ma_context_create(c.byref(options), c.byref(context)) == 0
        cls.metal = cls.lib.ma_buffer_zeros(context, 8, c.byref(probe)) == 0
        cls.lib.ma_buffer_release.argtypes, cls.lib.ma_buffer_release.restype = [v], None
        cls.lib.ma_buffer_release(probe.value)
        cls.lib.ma_context_release(context)

    def setUp(self):
        if not self.metal:
            self.skipTest("core built without Metal; test_native_gpu.py covers its refusals")
        super().setUp()
        self.storage_kind = 2
        self.context = self.new_context(1 << 31)

    def new_context(self, budget=64 << 20):
        options = Options(c.sizeof(Options), 1, self.storage_kind, POISON_UNWRITTEN, budget, 0)
        result = c.c_void_p()
        self.assertEqual(self.lib.ma_context_create(c.byref(options), c.byref(result)), 0)
        self.contexts.append(result.value)
        return result.value

    def run_both(self, name, *arguments, kind="column"):
        """Calls a routed function on the CPU and forced on the GPU; returns both handles."""
        handles = []
        for execution in (CPU, GPU):
            result = c.c_void_p()
            self.ok(getattr(self.lib, name)(self.context, *arguments, execution, c.byref(result)))
            {"column": self.columns, "chunked": self.collections, "table": self.tables}[kind].append(result.value)
            handles.append(result.value)
        return handles

    def same_column(self, cpu, gpu, expected=None):
        cpu_array, cpu_field = self.export_array(cpu)
        gpu_array, gpu_field = self.export_array(gpu)
        self.assertEqual((gpu_field, gpu_array.null_count), (cpu_field, cpu_array.null_count))
        self.assertTrue(gpu_array.equals(cpu_array), (gpu_array, cpu_array))
        # Byte-identical payloads, null slots included, and the same retained
        # dictionary objects (exports share the native buffers).
        payload = lambda array: [None if buffer is None else buffer.to_pybytes() for buffer in array.buffers()]  # noqa: E731
        self.assertEqual(payload(gpu_array), payload(cpu_array))
        if pa.types.is_dictionary(cpu_array.type):
            addresses = lambda array: [None if buffer is None else buffer.address  # noqa: E731
                                       for buffer in array.dictionary.buffers()]
            self.assertEqual(addresses(gpu_array), addresses(cpu_array))
        if expected is not None:
            self.assertTrue(gpu_array.equals(expected), (gpu_array, expected))
        fields = [name for name, _ in type(self.info(gpu))._fields_[2:]]  # accounting matches
        self.assertEqual([getattr(self.info(gpu), name) for name in fields],
                         [getattr(self.info(cpu), name) for name in fields])

    def same_chunks(self, cpu, gpu):
        """Collections compared chunk by chunk with same_column."""
        self.assertEqual(self.chunk_offsets(gpu), self.chunk_offsets(cpu))
        for index in range(self.chunk_info(cpu).num_chunks):
            self.same_column(self.get_chunk(cpu, index), self.get_chunk(gpu, index))

    def table_column(self, handle, index):
        result = c.c_void_p()
        self.ok(self.lib.ma_table_get_column(handle, index, c.byref(result)))
        self.collections.append(result.value)
        return result.value

    def combined(self, handle):
        return pa.chunked_array([array for array, _ in self.exported_chunks(handle)],
                                self.collection_field(handle).type).combine_chunks()

    def test_take_matches_pyarrow_for_every_gpu_layout_and_index_type(self):
        rng = random.Random(101)
        for length in (1, 33, 700):
            for values in selectable_fixtures(rng, length):
                handle = self.import_value(values)
                for dtype in INDEX_TYPES:
                    bound = min(length, 100)
                    indices = pa.array([None if rng.random() < 0.15 else rng.randrange(bound)
                                        for _ in range(rng.randrange(1, 200))], dtype)
                    with self.subTest(length=length, dtype=str(values.type), index=str(dtype)):
                        cpu, gpu = self.run_both("ma_column_take", handle, self.import_value(indices))
                        self.same_column(cpu, gpu, pc.take(values, indices))

    def test_filter_matches_pyarrow_for_every_gpu_layout(self):
        rng = random.Random(202)
        for length in (1, 33, 1500):
            for values in selectable_fixtures(rng, length):
                handle = self.import_value(values)
                mask = pa.array([None if rng.random() < 0.2 else rng.random() < 0.5 for _ in range(length)], pa.bool_())
                for mode in (DROP, EMIT_NULL):
                    with self.subTest(length=length, dtype=str(values.type), mode=mode):
                        cpu, gpu = self.run_both("ma_column_filter", handle, self.import_value(mask), mode)
                        expected = pc.filter(values, mask, null_selection_behavior=BEHAVIOR[mode])
                        self.same_column(cpu, gpu, expected)

    def test_chunked_selection_and_combine_match_pyarrow(self):
        rng = random.Random(303)
        for trial in range(10):
            length = rng.choice((0, 5, 400, 3000))
            for values in selectable_fixtures(rng, length)[::3]:
                chunked = pa.chunked_array([values.slice(start, stop - start) for start, stop in _cuts(rng, length)],
                                           values.type)
                field = pa.field("v", values.type)
                handle = self.import_chunked(chunked, field)
                indices = pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.randrange(max(length, 1))
                                                           for _ in range(rng.randrange(0, 300))] if length else
                                                     [None] * 5), pa.int64())
                mask = pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.random() < 0.5
                                                        for _ in range(length)]), pa.bool_())
                with self.subTest(trial=trial, dtype=str(values.type)):
                    cpu, gpu = self.run_both("ma_chunked_take", handle, self.import_chunked(indices, pa.field("i", pa.int64())),
                                             kind="chunked")
                    self.assertEqual(self.chunk_info(gpu).num_chunks, indices.num_chunks)
                    self.same_chunks(cpu, gpu)
                    self.assertTrue(self.combined(gpu).equals(pc.take(chunked, indices).combine_chunks()))
                    for mode in (DROP, EMIT_NULL):
                        cpu, gpu = self.run_both("ma_chunked_filter", handle, self.import_chunked(mask, pa.field("m", pa.bool_())),
                                                 mode, kind="chunked")
                        expected = pc.filter(chunked, mask, null_selection_behavior=BEHAVIOR[mode]).combine_chunks()
                        self.assertEqual(self.chunk_info(gpu).num_chunks, chunked.num_chunks)
                        self.same_chunks(cpu, gpu)
                        self.assertTrue(self.combined(gpu).equals(expected))
                    cpu, gpu = self.run_both("ma_chunked_combine", handle)
                    self.same_column(cpu, gpu, chunked.combine_chunks())

    def test_table_selection_matches_pyarrow(self):
        rng = random.Random(404)
        for length in (0, 50, 2500):
            columns = selectable_fixtures(rng, length)[::2]
            table = pa.table({f"c{index}": pa.chunked_array([column.slice(start, stop - start) for start, stop in
                                                             _cuts(rng, length)], column.type)
                              for index, column in enumerate(columns)})
            handle = self.native_table(table)
            indices = pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.randrange(max(length, 1))
                                                       for _ in range(300)] if length else [None] * 3), pa.int64())
            mask = pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.random() < 0.5
                                                    for _ in range(length)]), pa.bool_())
            with self.subTest(length=length):
                for name, extra, expected in (
                        ("ma_table_take", (self.import_chunked(indices, pa.field("i", pa.int64())),), table.take(indices)),
                        ("ma_table_filter", (self.import_chunked(mask, pa.field("m", pa.bool_())), DROP),
                         table.filter(mask, null_selection_behavior="drop")),
                        ("ma_table_combine", (), table.combine_chunks())):
                    cpu, gpu = self.run_both(name, handle, *extra, kind="table")
                    for index in range(table.num_columns):
                        self.same_chunks(self.table_column(cpu, index), self.table_column(gpu, index))
                    gpu_table, _ = self.read_stream(gpu)
                    self.assertTrue(gpu_table.equals(expected), name)

    def test_sort_indices_match_pyarrow(self):
        gpu_sortable = [value for value in sortable_fixtures()
                        if not (pa.types.is_string(value.type) or pa.types.is_large_string(value.type) or
                                pa.types.is_binary(value.type) or pa.types.is_large_binary(value.type) or
                                pa.types.is_fixed_size_binary(value.type))]
        rng = random.Random(505)
        for value in gpu_sortable:
            handle = self.import_value(value)
            chunked = pa.chunked_array([value.slice(start, stop - start) for start, stop in _cuts(rng, len(value))],
                                       value.type)
            collection = self.import_chunked(chunked, pa.field("k", value.type))
            for order in ORDERS:
                for placement in PLACEMENTS:
                    with self.subTest(dtype=str(value.type), order=order, placement=placement):
                        expected = pc.array_sort_indices(value, order=ORDERS[order], null_placement=PLACEMENTS[placement])
                        for name, source in (("ma_column_sort_indices", handle), ("ma_chunked_sort_indices", collection)):
                            cpu, gpu = self.run_both(name, source, order, placement)
                            self.same_column(cpu, gpu, expected)
        # Large random keys with ties, and multi-key tables.
        values = pa.array([None if rng.random() < 0.05 else rng.randrange(50) for _ in range(100000)], pa.int64())
        reals = pa.array([None if rng.random() < 0.05 else rng.choice((math.nan, -0.0, 0.0, 1.5, -2.5))
                          for _ in range(100000)], pa.float64())
        flags = pa.array([rng.random() < 0.5 for _ in range(100000)], pa.bool_())
        table = pa.table({"a": values, "b": reals, "c": flags})
        handle = self.native_table(table)
        for keys in ([("a", 0)], [("b", 1), ("a", 0)], [("c", 0), ("b", 0), ("a", 1)]):
            for placement in (AT_END, AT_START):
                native = (SortKey * len(keys))(*[SortKey(table.column_names.index(name), order, 0) for name, order in keys])
                with self.subTest(keys=keys, placement=placement):
                    cpu, gpu = self.run_both("ma_table_sort_indices", handle, native, len(keys), placement)
                    expected = pc.sort_indices(table, sort_keys=[(name, ORDERS[order]) for name, order in keys],
                                               null_placement=PLACEMENTS[placement])
                    self.same_column(cpu, gpu, expected)
        # Narrow multi-key tables packed into a single 64-bit word on GPU.
        n_rows = 25000
        narrow_table = pa.table({
            "i32": pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.randrange(-8, 8)
                                                    for _ in range(n_rows)]), pa.int32()),
            "f32": pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else
                                                    rng.choice((math.nan, -0.0, 0.0, 1.5, -2.5, -math.inf, math.inf))
                                                    for _ in range(n_rows)]), pa.float32()),
            "i16": pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.randrange(-5, 5)
                                                    for _ in range(n_rows)]), pa.int16()),
            "u8": pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.randrange(0, 6)
                                                   for _ in range(n_rows)]), pa.uint8()),
            "flag": pa.chunked_array(_cut_list(rng, [None if rng.random() < 0.1 else rng.random() < 0.5
                                                     for _ in range(n_rows)]), pa.bool_()),
        })
        narrow_handle = self.native_table(narrow_table)
        for keys in ([("i32", 0), ("i16", 1), ("flag", 0)],
                     [("f32", 1), ("u8", 0), ("i16", 1)],
                     [("u8", 0), ("i16", 0), ("flag", 1), ("i32", 1)]):
            for placement in (AT_END, AT_START):
                native = (SortKey * len(keys))(*[SortKey(narrow_table.column_names.index(name), order, 0)
                                                 for name, order in keys])
                with self.subTest(narrow_keys=keys, placement=placement):
                    cpu, gpu = self.run_both("ma_table_sort_indices", narrow_handle, native, len(keys), placement)
                    expected = pc.sort_indices(narrow_table, sort_keys=[(name, ORDERS[order]) for name, order in keys],
                                               null_placement=PLACEMENTS[placement])
                    self.same_column(cpu, gpu, expected)

    def test_dictionary_sort_across_differing_dictionaries(self):
        """Each chunk's codes rank through its own dictionary; equal values tie across chunks."""
        rng = random.Random(707)
        dictionaries = [pa.array(["b", "a", None, "d"]), pa.array(["d", "c", "a"]), pa.array(["a", None])]
        chunks = [pa.DictionaryArray.from_arrays(pa.array([None if rng.random() < 0.1 else rng.randrange(len(values))
                                                            for _ in range(size)], pa.int8()), values)
                  for values, size in zip(dictionaries * 2, (40, 0, 75, 3, 60, 22))]
        column = pa.chunked_array(chunks)
        decoded = pa.chunked_array([chunk.cast(pa.string()) for chunk in chunks])
        handle = self.import_chunked(column, pa.field("k", column.type))
        ties = pa.chunked_array([pa.array([rng.randrange(3) for _ in range(len(column))], pa.int32())])
        table = self.native_table(pa.table({"k": column, "t": ties}))
        expected_table = pa.table({"k": decoded, "t": ties})
        for order in ORDERS:
            for placement in PLACEMENTS:
                with self.subTest(order=order, placement=placement):
                    expected = pc.sort_indices(decoded, sort_keys=[("", ORDERS[order])],
                                               null_placement=PLACEMENTS[placement])
                    cpu, gpu = self.run_both("ma_chunked_sort_indices", handle, order, placement)
                    self.same_column(cpu, gpu, expected.combine_chunks() if isinstance(expected, pa.ChunkedArray) else expected)
                    keys = [("t", order), ("k", 1 - order)]
                    native = (SortKey * 2)(*[SortKey(["k", "t"].index(name), direction, 0) for name, direction in keys])
                    cpu, gpu = self.run_both("ma_table_sort_indices", table, native, 2, placement)
                    self.same_column(cpu, gpu, pc.sort_indices(expected_table, sort_keys=[(name, ORDERS[direction])
                                                                                         for name, direction in keys],
                                                               null_placement=PLACEMENTS[placement]))

    def test_outputs_beyond_one_threadgroup_of_bit_words(self):
        """Validity and Boolean outputs over 8192 rows span several threadgroups."""
        rng = random.Random(808)
        length = 20000
        flags = pa.array([None if rng.random() < 0.2 else rng.random() < 0.5 for _ in range(length)], pa.bool_())
        numbers = pa.array([None if rng.random() < 0.2 else rng.randrange(100) for _ in range(length)], pa.int64())
        mask = pa.array([None if rng.random() < 0.1 else rng.random() < 0.9 for _ in range(length)], pa.bool_())
        indices = pa.array([None if rng.random() < 0.1 else rng.randrange(length) for _ in range(length)], pa.int32())
        for values in (flags, numbers):
            chunked = pa.chunked_array([values.slice(start, stop - start) for start, stop in _cuts(rng, length)], values.type)
            handle = self.import_chunked(chunked, pa.field("v", values.type))
            single = self.import_value(values)
            with self.subTest(dtype=str(values.type)):
                cpu, gpu = self.run_both("ma_chunked_combine", handle)
                self.same_column(cpu, gpu, values)
                for mode in (DROP, EMIT_NULL):
                    cpu, gpu = self.run_both("ma_column_filter", single, self.import_value(mask), mode)
                    self.same_column(cpu, gpu, pc.filter(values, mask, null_selection_behavior=BEHAVIOR[mode]))
                cpu, gpu = self.run_both("ma_column_take", single, self.import_value(indices))
                self.same_column(cpu, gpu, pc.take(values, indices))

    def test_inversion_matches_pyarrow(self):
        rng = random.Random(606)
        for dtype in INDEX_TYPES:
            length = rng.randrange(1, 120) if dtype.bit_width == 8 else rng.randrange(1, 5000)
            positions = list(range(length))
            rng.shuffle(positions)
            values = [None if rng.random() < 0.15 else position for position in positions]
            indices = pa.array(values, dtype)
            expected = [None] * length
            for row, position in enumerate(values):
                if position is not None:
                    expected[position] = row
            with self.subTest(dtype=str(dtype)):
                cpu, gpu = self.run_both("ma_column_invert_permutation", self.import_value(indices))
                pyarrow = (pc.inverse_permutation(indices) if pa.types.is_signed_integer(dtype)  # no unsigned kernel
                           else pa.array(expected, dtype))
                self.same_column(cpu, gpu, pyarrow)
                self.assertEqual(self.export_array(gpu)[0].to_pylist(), expected)
                chunked = pa.chunked_array(split(rng, values), dtype)
                cpu, gpu = self.run_both("ma_chunked_invert_permutation", self.import_chunked(chunked, pa.field("p", dtype)))
                self.same_column(cpu, gpu, pa.array(expected, dtype))

    def test_failures_match_the_cpu_diagnostics(self):
        """Both routes fail with one message: the first failing row in CPU scan order."""
        values = self.import_value(pa.array([1, 2, 3], pa.int64()))
        strict = self.import_value(pa.array([1, 2, 3], pa.int64()), pa.field("v", pa.int64(), nullable=False))
        mask = self.import_value(pa.array([True, None, False]))
        chunked = self.import_chunked(pa.chunked_array([[1, 2], [3]], pa.int64()), pa.field("v", pa.int64()))
        words = pa.array(["a", "b"]).dictionary_encode()
        mixed = self.import_chunked(pa.chunked_array([words, pa.array(["a", "c"]).dictionary_encode()]),
                                    pa.field("d", words.type))
        outer = lambda dictionary: pa.StructArray.from_arrays([dictionary], ["d"])  # noqa: E731
        nested_type = outer(words).type
        nested = self.import_chunked(pa.chunked_array([outer(words), outer(pa.array(["a", "c"]).dictionary_encode())],
                                                      nested_type), pa.field("s", nested_type))
        list_dict_a = pa.ListArray.from_arrays([0, 2], words)
        list_dict_b = pa.ListArray.from_arrays([0, 0, 2], pa.array(["a", "c"]).dictionary_encode())
        mixed_list = self.import_chunked(pa.chunked_array([list_dict_a, list_dict_b], list_dict_a.type),
                                         pa.field("ld", list_dict_a.type))

        def take(source, rows, dtype=pa.int8()):
            indices = self.import_value(pa.array(rows, dtype))
            return lambda execution, out: self.lib.ma_column_take(self.context, source, indices, execution, out)

        def chunked_take(source, chunks):
            indices = self.import_chunked(pa.chunked_array(chunks, pa.int64()), pa.field("i", pa.int64()))
            return lambda execution, out: self.lib.ma_chunked_take(self.context, source, indices, execution, out)

        def invert(rows):
            indices = self.import_value(pa.array(rows, pa.int8()))
            return lambda execution, out: self.lib.ma_column_invert_permutation(self.context, indices, execution, out)

        cases = [
            (take(values, [0, -1, 7]), EINVAL, "take index is negative"),
            (take(values, [0, 7, -1]), EINVAL, "take index is outside the logical values range"),
            (take(values, [None, 3], pa.uint8()), EINVAL, "take index is outside the logical values range"),
            (take(strict, [1, None, -1]), EINVAL, "null take index would add a null to a non-nullable root field"),
            (take(strict, [-1, None]), EINVAL, "take index is negative"),
            (chunked_take(chunked, [[0, 3], [-1]]), EINVAL, "take index is outside the logical values range"),
            (chunked_take(chunked, [[0], [-1, 3]]), EINVAL, "take index is negative"),
            (chunked_take(mixed, [[0, 3]]), ENOTSUP,
             "selected rows use different dictionaries; unify them explicitly first"),
            (chunked_take(nested, [[1, 2]]), ENOTSUP,
             "selected rows use different dictionaries; unify them explicitly first"),
            (chunked_take(mixed_list, [[0, 2]]), ENOTSUP,
             "selected rows use different dictionaries; unify them explicitly first"),
            (lambda execution, out: self.lib.ma_chunked_combine(self.context, mixed, execution, out), ENOTSUP,
             "selected rows use different dictionaries; unify them explicitly first"),
            (lambda execution, out: self.lib.ma_chunked_combine(self.context, mixed_list, execution, out), ENOTSUP,
             "selected rows use different dictionaries; unify them explicitly first"),
            (lambda execution, out: self.lib.ma_column_filter(self.context, strict, mask, EMIT_NULL, execution, out),
             EINVAL, None),
            (invert([0, 0, 5]), EINVAL, "permutation repeats an index"),
            (invert([5, 0, 0]), EINVAL, "permutation index is outside the logical rows"),
            (invert([1, -1, 1]), EINVAL, "permutation index is negative"),
            (invert([0, None, 0, -1]), EINVAL, "permutation repeats an index"),
        ]
        for index, (call, status, message) in enumerate(cases):
            with self.subTest(case=index):
                cpu = self.rejected(lambda out: call(CPU, out), status, reserves=True)
                gpu = self.rejected(lambda out: call(GPU, out), status, reserves=True)
                self.assertEqual(gpu, cpu)
                if message is not None:
                    self.assertEqual(gpu, message)
        # Rows that draw on only one of the dictionaries succeed on both routes.
        cpu, gpu = self.run_both("ma_chunked_take", mixed,
                                 self.import_chunked(pa.chunked_array([[0, 1], [3, 2]], pa.int64()),
                                                     pa.field("i", pa.int64())), kind="chunked")
        self.same_chunks(cpu, gpu)
        cpu, gpu = self.run_both("ma_chunked_take", mixed_list,
                                 self.import_chunked(pa.chunked_array([[0, 1]], pa.int64()),
                                                     pa.field("i", pa.int64())), kind="chunked")
        self.same_chunks(cpu, gpu)

    def test_routes_without_gpu_layouts_refuse(self):
        words = self.import_value(pa.array(["a", None, "b"]))
        pairs = self.import_value(pa.array([b"ab", None], pa.binary(2)))  # fixed-size binary keys are byte keys
        fixed_lists = self.import_value(pa.array([[1, 2], None, [3, 4]], pa.list_(pa.int64(), 2)))
        nested_fixed = self.import_value(
            pa.StructArray.from_arrays([pa.array([[1, 2], None, [3, 4]], pa.list_(pa.int64(), 2))], ["fl"]))
        order = self.import_value(pa.array([2, 0], pa.int64()))
        cases = (
            (lambda out: self.lib.ma_column_take(self.context, fixed_lists, order, GPU, out),
             "GPU selection supports fixed-width, binary, Boolean, null, list and struct columns"),
            (lambda out: self.lib.ma_column_take(self.context, nested_fixed, order, GPU, out),
             "GPU selection supports fixed-width, binary, Boolean, null, list and struct columns"),
            (lambda out: self.lib.ma_column_sort_indices(self.context, words, 0, 0, GPU, out),
             "GPU sort supports numeric, temporal, decimal, Boolean, dictionary and null keys"),
            (lambda out: self.lib.ma_column_sort_indices(self.context, pairs, 0, 0, GPU, out),
             "GPU sort supports numeric, temporal, decimal, Boolean, dictionary and null keys"),
        )
        for call, message in cases:
            self.assertEqual(self.rejected(call, ENOTSUP), message)
        bad = self.import_value(pa.array([0, 5], pa.int64()))
        values = self.import_value(pa.array([1, 2, 3], pa.int64()))
        self.assertEqual(self.rejected(lambda out: self.lib.ma_column_take(self.context, values, bad, GPU, out), EINVAL,
                                       reserves=True), "take index is outside the logical values range")


def _cuts(rng, length):
    """Random [start, stop) chunk bounds over length rows, empty chunks included."""
    edges = sorted([0, length] + [rng.randrange(length + 1) for _ in range(rng.randrange(0, 4))])
    return list(zip(edges, edges[1:]))


def _cut_list(rng, values):
    return [values[start:stop] for start, stop in _cuts(rng, len(values))]


if __name__ == "__main__":
    unittest.main()
