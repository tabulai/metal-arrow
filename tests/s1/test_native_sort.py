"""PyArrow-oracle tests for native stable sort_indices and permutation inversion.

The native core never calls PyArrow: pyarrow.compute, pandas and NumPy supply
independent expected permutations. MA_S1_ARROW_STORAGE=metal runs every case
with CPU-readable shared Metal storage.
"""

import ctypes as c
from decimal import Decimal
import math
import random
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from test_native_arrow import release
from test_native_cpu import View
from test_native_selection import AUTO, CPU, EINVAL, ENOTSUP, EOVERFLOW, GPU, split
from test_native_table import NativeTableCase, rechunk

ASCENDING, DESCENDING = 0, 1
AT_END, AT_START = 0, 1
ORDERS = {ASCENDING: "ascending", DESCENDING: "descending"}
PLACEMENTS = {AT_END: "at_end", AT_START: "at_start"}
INTEGERS = (pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64())
NAN = float("nan")


class SortKey(c.Structure):
    _fields_ = [("column", c.c_int64), ("order", c.c_uint32), ("reserved", c.c_uint32)]


class SortPairsResult(c.Structure):
    _fields_ = [("keys", c.c_void_p), ("values", c.c_void_p), ("length", c.c_uint64)]


def sortable_fixtures():
    tz = "Asia/Tokyo"
    fixtures = [
        pa.array([1.0, None, NAN, -0.0, 0.0, -math.inf, math.inf, NAN, 5e-324, -5e-324, 0.0, None, 2.5]),
        pa.array([1.5, None, NAN, -0.0, 0.0, -1.0, NAN], pa.float32()),
        pa.array(["b", "a\x00", "a", "ab", "", "é", "z", None, "a\x00b", "a"]),
        pa.array(["b", "a\x00", "a", None, "", "東京"], pa.large_string()),
        pa.array([b"\xff", b"\x00", b"", None, b"\x00\x00", b"\x00"], pa.binary()),
        pa.array([b"\xff", b"\x00", b"", None], pa.large_binary()),
        pa.array([b"ab", b"aa", None, b"\xffa", b"ab"], pa.binary(2)),
        pa.array([True, None, False, True, False]),
        pa.nulls(4),
        pa.array([Decimal("1.5"), Decimal("-2.25"), None, Decimal("-2.25"), Decimal("0")], pa.decimal128(10, 2)),
        pa.array([1, -5, 3, None, -(10 ** 38), 10 ** 38], pa.decimal256(40, 0)),
        pa.array([0, -1, None, 2, 0], pa.date32()),
        pa.array([0, -86400000, None, 86400000], pa.date64()),
        pa.array([3, 1, None, 1], pa.time32("s")),
        pa.array([3, 1, None, 2], pa.time64("ns")),
        pa.array([5, -(1 << 62), None, 5, 0], pa.timestamp("ns", tz=tz)),
        pa.array([5, -3, None, 5], pa.duration("ms")),
        pa.DictionaryArray.from_arrays(pa.array([0, 2, None, 1, 3, 0, 3], pa.int8()),
                                       pa.array(["b", None, "a", "b"])),
        pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 3, 4, 5, None, 0, 4, 3], pa.uint16()),
                                       pa.array([NAN, 1.0, None, -0.0, 0.0, 5.0])),
    ]
    for dtype in INTEGERS:
        info = np.iinfo(dtype.to_pandas_dtype())
        fixtures.append(pa.array([int(info.max), int(info.min), None, 0, 1, int(info.min), 0], dtype))
    return fixtures


class NativeSortTests(NativeTableCase):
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
            "ma_cpu_sort_pairs": [v, p(View), p(View), c.c_uint32, c.c_int, p(SortPairsResult)],
            "ma_cpu_invert_permutation": [v, p(View), c.c_int, p(v)],
            "ma_buffer_copy_from_host": [v, v, c.c_uint64, p(v)],
            "ma_buffer_data": [v, p(v), p(c.c_uint64)],
        }
        for name, arguments in signatures.items():
            function = getattr(cls.lib, name)
            function.argtypes, function.restype = arguments, c.c_int
        cls.lib.ma_buffer_release.argtypes, cls.lib.ma_buffer_release.restype = [v], None

    def setUp(self):
        super().setUp()
        self.buffers = []

    def tearDown(self):
        for handle in self.buffers:
            self.lib.ma_buffer_release(handle)
        super().tearDown()

    def output(self, name, *arguments):
        result = c.c_void_p()
        self.ok(getattr(self.lib, name)(self.context, *arguments, c.byref(result)))
        self.columns.append(result.value)
        return result.value

    def sorted_indices(self, name, handle, order, placement, execution=CPU):
        array, field = self.export_array(self.output(name, handle, order, placement, execution))
        self.assertEqual((field.type, field.nullable, field.name), (pa.uint64(), False, ""))
        return array

    def table_indices(self, table, keys, placement):
        native = (SortKey * len(keys))(*[SortKey(column, order, 0) for column, order in keys])
        array, _ = self.export_array(self.output("ma_table_sort_indices", table, native, len(keys), placement, CPU))
        return array

    def host_buffer(self, data):
        data = bytes(data)
        source = c.create_string_buffer(data, len(data) or 1)
        result = c.c_void_p()
        self.ok(self.lib.ma_buffer_copy_from_host(self.context, source, len(data), c.byref(result)))
        self.buffers.append(result.value)
        return result.value

    def buffer_bytes(self, handle):
        self.buffers.append(handle)
        data, size = c.c_void_p(), c.c_uint64()
        self.ok(self.lib.ma_buffer_data(handle, c.byref(data), c.byref(size)))
        return c.string_at(data, size.value) if size.value else b""

    def test_column_sort_matches_pyarrow_for_every_sortable_type(self):
        for source in sortable_fixtures():
            for value in (source, source.slice(1)):
                handle = self.import_value(value)
                for order, placement in ((o, p) for o in ORDERS for p in PLACEMENTS):
                    with self.subTest(dtype=str(value.type), offset=value.offset, order=order, placement=placement):
                        expected = pc.array_sort_indices(value, order=ORDERS[order], null_placement=PLACEMENTS[placement])
                        actual = self.sorted_indices("ma_column_sort_indices", handle, order, placement)
                        self.assertTrue(actual.equals(expected), (actual, expected))

    def test_randomized_stability_against_pyarrow(self):
        rng = random.Random(20261021)
        for trial in range(24):
            length = rng.choice((0, 1, 2, 7, 64, 257, 2000))
            maker = trial % 4
            if maker == 0:
                values = pa.array([None if rng.random() < 0.2 else rng.randrange(-4, 4) for _ in range(length)], pa.int8())
            elif maker == 1:
                values = pa.array([None if rng.random() < 0.1 else rng.choice((NAN, -0.0, 0.0, 1.5, -1.5, math.inf))
                                   for _ in range(length)])
            elif maker == 2:
                values = pa.array([None if rng.random() < 0.1 else rng.choice(("", "a", "a\x00", "ab", "é", "b"))
                                   for _ in range(length)], pa.large_string())
            else:
                values = pa.array([None if rng.random() < 0.1 else rng.choice(("x", "東", "a"))
                                   for _ in range(length)]).dictionary_encode()
            handle = self.import_value(values)
            for order, placement in ((o, p) for o in ORDERS for p in PLACEMENTS):
                with self.subTest(trial=trial, dtype=str(values.type), order=order, placement=placement):
                    expected = pc.array_sort_indices(values, order=ORDERS[order], null_placement=PLACEMENTS[placement])
                    self.assertTrue(self.sorted_indices("ma_column_sort_indices", handle, order, placement).equals(expected))

    def test_chunked_sort_matches_pyarrow_and_dictionaries_rank_across_chunks(self):
        rng = random.Random(77)
        for trial in range(12):
            length = rng.randrange(150)
            data = [None if rng.random() < 0.2 else rng.choice((NAN, -0.0, 0.0, 2.0, -3.0)) for _ in range(length)]
            source = pa.chunked_array(split(rng, data), pa.float64())
            handle = self.import_chunked(source, pa.field("x", pa.float64()))
            for order, placement in ((o, p) for o in ORDERS for p in PLACEMENTS):
                with self.subTest(trial=trial, order=order, placement=placement):
                    expected = pc.sort_indices(source, sort_keys=[("", ORDERS[order])], null_placement=PLACEMENTS[placement])
                    actual = self.sorted_indices("ma_chunked_sort_indices", handle, order, placement, AUTO)
                    self.assertTrue(actual.equals(expected))
        # PyArrow 20 cannot sort chunked dictionaries. Arrow's single-array rule
        # (values ranked ascending, NaN above every value) is the reference.
        chunks = [pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, None, 3], pa.int16()), pa.array([2.0, NAN, None, -0.0])),
                  pa.DictionaryArray.from_arrays(pa.array([2, 1, 0, 0], pa.int16()), pa.array([0.0, 2.0, 1.0]))]
        source = pa.chunked_array(chunks)
        decoded = source.cast(pa.float64()).to_pylist()
        handle = self.import_chunked(source, pa.field("d", source.type))
        for order, placement in ((o, p) for o in ORDERS for p in PLACEMENTS):
            def key(row):
                value = decoded[row]
                if value is None:
                    return (0 if placement == AT_START else 2, 0, 0)
                nan_rank = 1 if math.isnan(value) else 0
                magnitude = 0.0 if math.isnan(value) else value
                if order == DESCENDING:
                    nan_rank, magnitude = -nan_rank, -magnitude
                return (1, nan_rank, magnitude)
            expected = sorted(range(len(decoded)), key=key)
            actual = self.sorted_indices("ma_chunked_sort_indices", handle, order, placement)
            self.assertEqual(actual.to_pylist(), expected, (order, placement))

    def test_table_sort_matches_pyarrow_for_multi_key_and_independent_chunks(self):
        rng = random.Random(4242)
        for trial in range(12):
            length = rng.randrange(1, 160)
            schema = pa.schema([pa.field("i", pa.int64()), pa.field("s", pa.large_string()), pa.field("b", pa.bool_()),
                                pa.field("f", pa.float64()), pa.field("t", pa.timestamp("us", tz="UTC"))],
                               metadata={b"table": b"sort"})
            columns = [
                pa.array([None if rng.random() < 0.2 else rng.randrange(-3, 3) for _ in range(length)], pa.int64()),
                pa.array([None if rng.random() < 0.2 else rng.choice(("", "a", "ab", "b")) for _ in range(length)],
                         pa.large_string()),
                pa.array([rng.choice((True, False, None)) for _ in range(length)]),
                pa.array([None if rng.random() < 0.2 else rng.choice((NAN, -0.0, 0.0, 1.0)) for _ in range(length)]),
                pa.array([None if rng.random() < 0.2 else rng.randrange(-2, 2) for _ in range(length)],
                         pa.timestamp("us", tz="UTC")),
            ]
            table = pa.Table.from_arrays([rechunk(rng, pa.chunked_array([column])) for column in columns], schema=schema)
            handle = self.native_table(table)
            for placement in PLACEMENTS:
                keys = [(rng.randrange(5), rng.choice((ASCENDING, DESCENDING))) for _ in range(rng.randrange(1, 4))]
                with self.subTest(trial=trial, keys=keys, placement=placement):
                    expected = pc.sort_indices(table, sort_keys=[(schema[column].name, ORDERS[order]) for column, order in keys],
                                               null_placement=PLACEMENTS[placement])
                    self.assertTrue(self.table_indices(handle, keys, placement).equals(expected))
        # PyArrow 20 rejects dictionary keys in tables; without NaN the rule is the decoded order.
        codes = pa.array(["b", None, "a", "b", "c", "a"]).dictionary_encode()
        table = pa.table({"code": codes, "n": [1, 2, 3, 0, 5, 6]})
        handle = self.native_table(table)
        decoded = table.set_column(0, "code", table.column("code").cast(pa.string()))
        expected = pc.sort_indices(decoded, sort_keys=[("code", "descending"), ("n", "ascending")], null_placement="at_start")
        self.assertTrue(self.table_indices(handle, [(0, DESCENDING), (1, ASCENDING)], AT_START).equals(expected))

    def test_sorted_take_reproduces_pandas_stable_sort_values(self):
        rng = random.Random(8)
        groups = [None if rng.random() < 0.15 else rng.choice(("東京", "b", "a", "", "ab")) for _ in range(300)]
        frame = pd.DataFrame({"group": pd.array(groups, dtype=pd.ArrowDtype(pa.large_string())),
                              "value": np.arange(300, dtype=np.int64)},
                             index=pd.Index([f"r{row}" for row in range(300)], name="row"))
        source = pa.Table.from_pandas(frame, preserve_index=True)
        table = pa.Table.from_arrays([rechunk(rng, column) for column in source.columns], schema=source.schema)
        handle = self.native_table(table)
        group = table.schema.get_field_index("group")
        for ascending, na_position in ((True, "last"), (False, "first")):
            with self.subTest(ascending=ascending, na_position=na_position):
                indices = self.table_indices(handle, [(group, ASCENDING if ascending else DESCENDING)],
                                             AT_END if na_position == "last" else AT_START)
                selection = self.import_chunked(pa.chunked_array([indices]), pa.field("i", pa.uint64()))
                ordered, _ = self.read_stream(self.table_call("ma_table_take", handle, selection, CPU))
                expected = frame.sort_values("group", ascending=ascending, kind="stable", na_position=na_position)
                pd.testing.assert_frame_equal(ordered.to_pandas(), expected)

    def test_invert_permutation_matches_pyarrow_and_rejects_duplicates(self):
        rng = random.Random(15)
        for dtype in INTEGERS:
            length = rng.randrange(1, 120)
            positions = list(range(length))
            rng.shuffle(positions)
            values = [None if rng.random() < 0.15 else position for position in positions]
            indices = pa.array(values, dtype)
            expected = [None] * length
            for row, position in enumerate(values):
                if position is not None:
                    expected[position] = row
            with self.subTest(dtype=str(dtype)):
                array, field = self.export_array(self.output("ma_column_invert_permutation", self.import_value(indices), CPU))
                self.assertEqual((array.to_pylist(), field.type, field.nullable), (expected, dtype, True))
                if pa.types.is_signed_integer(dtype):  # PyArrow 20 has no unsigned kernel
                    self.assertTrue(array.equals(pc.inverse_permutation(indices)))
                chunked = pa.chunked_array(split(rng, values), dtype)
                array, _ = self.export_array(self.output("ma_chunked_invert_permutation",
                                                         self.import_chunked(chunked, pa.field("p", dtype)), CPU))
                self.assertEqual(array.to_pylist(), expected)
        # Sort and inversion compose: inverse(sort_indices) gives each row's rank.
        values = pa.array([rng.randrange(5) for _ in range(50)], pa.int32())
        order = self.sorted_indices("ma_column_sort_indices", self.import_value(values), ASCENDING, AT_END)
        inverse, _ = self.export_array(self.output("ma_column_invert_permutation", self.import_value(order), CPU))
        self.assertEqual(pc.take(order, inverse).to_pylist(), list(range(50)))
        duplicate = self.import_value(pa.array([1, 1], pa.int64()))
        self.rejected(lambda out: self.lib.ma_column_invert_permutation(self.context, duplicate, CPU, out), EINVAL,
                      reserves=True)
        self.assertEqual(pc.inverse_permutation(pa.array([1, 1])).to_pylist(), [None, 1])  # PyArrow: last wins
        for bad in (pa.array([0, 2], pa.int64()), pa.array([-1, 0], pa.int16())):
            handle = self.import_value(bad)
            self.rejected(lambda out: self.lib.ma_column_invert_permutation(self.context, handle, CPU, out), EINVAL,
                          reserves=True)
        narrow = self.import_value(pa.array([0] + [None] * 199, pa.int8()))
        self.rejected(lambda out: self.lib.ma_column_invert_permutation(self.context, narrow, CPU, out), EOVERFLOW)

    def test_raw_sort_pairs_and_inversion_against_numpy(self):
        rng = np.random.default_rng(5)
        for dtype, bits in ((np.uint32, 32), (np.uint32, 12), (np.uint64, 64), (np.uint64, 40)):
            length = 1000
            keys = rng.integers(0, 1 << min(bits, 20), length, dtype=np.uint64).astype(dtype)
            if bits > 20:
                keys |= dtype(1) << dtype(bits - 1)  # a constant top bit: that digit pass is skipped
            payload = rng.integers(0, 256, (length, 16), dtype=np.uint8)
            width = np.dtype(dtype).itemsize
            key_view = View(c.sizeof(View), 1, self.host_buffer(keys.tobytes()), None, 0, 0, length, width, 0)
            value_view = View(c.sizeof(View), 1, self.host_buffer(payload.tobytes()), None, 0, 0, length, 16, 0)
            expected = np.argsort(keys, kind="stable")
            with self.subTest(dtype=dtype.__name__, bits=bits):
                moved, positions = SortPairsResult(), SortPairsResult()
                self.ok(self.lib.ma_cpu_sort_pairs(self.context, c.byref(key_view), c.byref(value_view), bits, CPU,
                                                   c.byref(moved)))
                self.ok(self.lib.ma_cpu_sort_pairs(self.context, c.byref(key_view), None, bits, AUTO, c.byref(positions)))
                self.assertEqual(np.frombuffer(self.buffer_bytes(moved.keys), dtype).tolist(), keys[expected].tolist())
                self.assertEqual(self.buffer_bytes(moved.values), payload[expected].tobytes())
                self.buffer_bytes(positions.keys)
                permutation = np.frombuffer(self.buffer_bytes(positions.values), np.uint64)
                self.assertEqual(permutation.tolist(), expected.tolist())
                inverse = c.c_void_p()
                view = View(c.sizeof(View), 1, positions.values, None, 0, 0, length, 8, 0)
                self.ok(self.lib.ma_cpu_invert_permutation(self.context, c.byref(view), CPU, c.byref(inverse)))
                self.assertEqual(np.frombuffer(self.buffer_bytes(inverse.value), np.uint64).tolist(),
                                 np.argsort(expected, kind="stable").tolist())
                if 20 < bits < width * 8:  # the constant top bit lies above bits - 1
                    before, rejected = self.memory(), SortPairsResult()
                    self.assertEqual(self.lib.ma_cpu_sort_pairs(self.context, c.byref(key_view), None, bits - 1, CPU,
                                                                c.byref(rejected)), EINVAL)
                    after = self.memory()
                    self.assertFalse(rejected.keys)
                    self.assertEqual((after.owned, after.reserved, after.peak), (before.owned, before.reserved, before.peak))
        repeated = View(c.sizeof(View), 1, self.host_buffer(np.array([2, 0, 2], np.uint32).tobytes()), None, 0, 0, 3, 4, 0)
        self.rejected(lambda out: self.lib.ma_cpu_invert_permutation(self.context, c.byref(repeated), CPU, out), EINVAL,
                      reserves=True)

    def test_unsupported_and_invalid_requests_publish_nothing(self):
        unsupported = [pa.array([[1], None]), pa.array([{"x": 1}]), pa.array(np.array([1, 2], np.float16)),
                       pa.array([(1, 2, 3)], pa.month_day_nano_interval()),
                       pa.array([b"\x01" * 16], pa.uuid())]
        for value in unsupported:
            handle = self.import_value(value)
            with self.subTest(dtype=str(value.type)):
                self.rejected(lambda out: self.lib.ma_column_sort_indices(self.context, handle, 0, 0, CPU, out), ENOTSUP)
        numbers = self.import_value(pa.array([3, 1, 2]))
        cases = [(2, 0, CPU, EINVAL), (0, 2, CPU, EINVAL), (0, 0, 0, EINVAL)]
        if self.storage_kind == 1:  # CPU storage has no GPU route; Metal storage runs one
            cases.append((0, 0, GPU, ENOTSUP))
        for order, placement, execution, status in cases:
            self.rejected(lambda out: self.lib.ma_column_sort_indices(self.context, numbers, order, placement,
                                                                      execution, out), status)
        reals = self.import_value(pa.array([0.0]))
        self.rejected(lambda out: self.lib.ma_column_invert_permutation(self.context, reals, CPU, out), EINVAL)
        foreign = self.import_value(pa.array([1]), context=self.new_context())
        self.assertIn("another context", self.rejected(
            lambda out: self.lib.ma_column_sort_indices(self.context, foreign, 0, 0, CPU, out), EINVAL))
        table = self.native_table(pa.table({"a": [2, 1]}))
        for keys in ([], [SortKey(1, 0, 0)], [SortKey(0, 2, 0)], [SortKey(0, 0, 1)]):
            native = (SortKey * max(len(keys), 1))(*keys)
            self.rejected(lambda out: self.lib.ma_table_sort_indices(self.context, table, native, len(keys), 0, CPU, out),
                          EINVAL)

    def test_sort_scratch_is_charged_and_indices_outlive_inputs(self):
        rng = random.Random(3)
        source = pa.array([rng.choice(("b", "a", None)) for _ in range(500)])
        context = self.new_context(1 << 30)
        handle = self.import_value(source, context=context)
        before = self.memory(context)
        result = c.c_void_p()
        self.ok(self.lib.ma_column_sort_indices(context, handle, ASCENDING, AT_END, CPU, c.byref(result)), context)
        after, info = self.memory(context), self.info(result.value)
        self.assertEqual(after.owned - before.owned, info.owned_capacity_bytes)
        self.assertGreater(after.peak, before.total + info.owned_capacity_bytes)
        self.assertEqual(after.reserved, 0)
        array, schema = self.export_raw(result.value)
        self.lib.ma_column_release(result.value)
        self.drop_column(handle)
        self.drop_context(context)
        try:
            field = pa.Field._import_from_c(c.addressof(schema))
            indices = pa.Array._import_from_c(c.addressof(array), field.type)
            self.assertTrue(indices.equals(pc.array_sort_indices(source)))
        finally:
            release(array)
            release(schema)

    def test_gpu_msd_large_sorts_match_pyarrow(self):
        if self.storage_kind != 2:
            self.skipTest("requires Metal storage (MA_S1_ARROW_STORAGE=metal)")
        rng = np.random.default_rng(20261208)
        n = 262144
        i32 = rng.integers(-1 << 31, 1 << 31, size=n, dtype=np.int32)
        i64 = rng.integers(-1 << 62, 1 << 62, size=n, dtype=np.int64)
        u64 = rng.integers(0, np.iinfo(np.uint64).max, size=n, dtype=np.uint64)
        f32 = rng.standard_normal(n).astype(np.float32)
        f64 = rng.standard_normal(n).astype(np.float64)
        # Inject signed zeros, NaNs, infinities, and 10% NULLs for f64_null10 constant skip.
        f64[::1000] = -0.0
        f64[1::1000] = 0.0
        f64[2::1000] = np.nan
        f64[3::1000] = -np.inf
        f64[4::1000] = np.inf
        null_mask = (np.arange(n) % 10) == 0
        f64_null10 = pa.array(f64, mask=null_mask)
        # Inject duplicate runs for stability verification.
        i64[1::31] = i64[0::31][: len(i64[1::31])]
        for arr in (pa.array(i32), pa.array(i64), pa.array(u64), pa.array(f32), f64_null10):
            handle = self.import_value(arr)
            for order in (ASCENDING, DESCENDING):
                for placement in (AT_END, AT_START):
                    if arr is not f64_null10 and placement == AT_START:
                        continue
                    expected = pc.array_sort_indices(arr, order=ORDERS[order], null_placement=PLACEMENTS[placement])
                    actual = self.sorted_indices("ma_column_sort_indices", handle, order, placement, GPU)
                    self.assertTrue(actual.equals(expected))
        # Multi-key table sort exercising S5a concurrent batch1 + barrier + MSD stability.
        k0 = ((rng.integers(0, 64, size=n, dtype=np.uint64) * 4) << 56) | (
            rng.integers(0, 1024, size=n, dtype=np.uint64) << 16
        )
        tbl = pa.table({"k0": pa.array(k0), "k1": f64_null10, "k2": pa.array(i32)})
        handle = self.native_table(tbl)
        keys = [SortKey(0, ASCENDING, 0), SortKey(1, DESCENDING, 0), SortKey(2, ASCENDING, 0)]
        native = (SortKey * len(keys))(*keys)
        actual, _ = self.export_array(
            self.output("ma_table_sort_indices", handle, native, len(keys), AT_END, GPU)
        )
        expected = pc.sort_indices(
            tbl,
            sort_keys=[("k0", "ascending"), ("k1", "descending"), ("k2", "ascending")],
            null_placement="at_end",
        )
        self.assertTrue(actual.equals(expected))


if __name__ == "__main__":
    unittest.main()
