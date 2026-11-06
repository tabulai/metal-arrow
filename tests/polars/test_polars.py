"""Differential tests for the explicit Polars adapter.

    PYTHONPATH=python python3 -B -m unittest discover -s tests/polars -v
"""
import copy
import gc
import importlib.util
from itertools import cycle
import mmap
import operator
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pyarrow as pa

if importlib.util.find_spec("polars") is not None:
    import polars as pl
    from polars.testing import assert_frame_equal, assert_series_equal

    import metal_arrow.polars as mp
    from metal_arrow import _residency
    from metal_arrow._context import get_context


@unittest.skipUnless(importlib.util.find_spec("polars"), "optional Polars dependency is not installed")
class PolarsSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        cls.routes = ["cpu"] + (["gpu"] if cls.context.metal else [])

    def tearDown(self):
        _residency.clear()

    def equal(self, actual, expected):
        if isinstance(expected, pl.Series):
            assert_series_equal(actual, expected, check_exact=True)
        else:
            assert_frame_equal(actual, expected, check_exact=True)

    def test_numeric_types_and_independent_chunks(self):
        dtypes = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16,
                  pl.UInt32, pl.UInt64, pl.Float32, pl.Float64)
        indices = pl.concat([pl.Series("i", [4, None], dtype=pl.Int16),
                             pl.Series("i", [-1, 0, 2], dtype=pl.Int16)], rechunk=False)
        mask = pl.concat([pl.Series("m", [True, None, False], dtype=pl.Boolean),
                          pl.Series("m", [True, False], dtype=pl.Boolean)], rechunk=False)
        for dtype in dtypes:
            s = pl.concat([pl.Series("values", [1, None, 3], dtype=dtype),
                           pl.Series("values", [4, 5], dtype=dtype)], rechunk=False)
            for route in self.routes:
                with self.subTest(dtype=dtype, route=route):
                    self.equal(mp.take(s, indices, execution=route), s.gather(indices))
                    self.equal(mp.filter(s, mask, execution=route), s.filter(mask))

    def test_dataframe_mixed_types_nulls_and_names(self):
        df = pl.DataFrame({"unsigned": pl.Series([0, None, 255, 14], dtype=pl.UInt8),
                           "float": pl.Series([float("nan"), -0.0, None, float("inf")], dtype=pl.Float64),
                           "signed": pl.Series([-3, 2, None, 1], dtype=pl.Int16)})
        indices = pl.Series([3, -4, None, 1, 1], dtype=pl.Int64)
        mask = pl.Series([True, None, False, True])
        for route in self.routes:
            self.equal(mp.take(df, indices, execution=route), df[indices])
            self.equal(mp.filter(df, mask, execution=route), df.filter(mask))

    def test_slices_and_index_dtypes(self):
        s = pl.concat([pl.Series("x", range(8)), pl.Series("x", range(8, 16))],
                      rechunk=False).slice(3, 10)
        for dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                      pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64):
            indices = pl.Series("index", [9, None, 0, 3], dtype=dtype)
            for route in self.routes:
                with self.subTest(dtype=dtype, route=route):
                    self.equal(mp.take(s, indices, execution=route), s.gather(indices))

    def test_dataframe_with_independently_chunked_columns(self):
        a = pl.concat([pl.Series("a", [1, None]), pl.Series("a", [3, 4, 5])], rechunk=False)
        b = pl.concat([pl.Series("b", [1.0, 2.0, 3.0]), pl.Series("b", [None, 5.0])], rechunk=False)
        df = pl.DataFrame([a, b])
        self.assertEqual([len(x) for x in df["a"].get_chunks()], [2, 3])
        self.assertEqual([len(x) for x in df["b"].get_chunks()], [3, 2])
        indices = pl.Series([4, 2, None, 0])
        mask = pl.Series([None, True, False, True, True])
        for route in self.routes:
            self.equal(mp.take(df, indices, execution=route), df[indices])
            self.equal(mp.filter(df, mask, execution=route), df.filter(mask))

    def test_empty_nullable_and_scalar_selection(self):
        for s in (pl.Series("x", [], dtype=pl.Int64), pl.Series("x", [1, None, 3])):
            selections = ([], [None], [0] if len(s) else [])
            for indices in selections:
                expected = s.gather(pl.Series(indices, dtype=pl.Int64))
                for route in self.routes:
                    self.equal(mp.take(s, indices, execution=route), expected)
            masks = [[True], [False], [None], [False] * len(s), [None] * len(s)]
            for mask in masks:
                expected = s.filter(pl.Series(mask, dtype=pl.Boolean))
                for route in self.routes:
                    self.equal(mp.filter(s, mask, execution=route), expected)

    def test_randomized_series_and_dataframe(self):
        rng = np.random.default_rng(20261105)
        for n in (1, 17, 513, 4097):
            data = rng.integers(-100, 100, n).tolist()
            for i in range(0, n, 7):
                data[i] = None
            s = pl.Series("numbers", data, dtype=pl.Int64)
            df = pl.DataFrame([s, s.cast(pl.Float32).alias("floats")])
            idx = rng.integers(-n, n, n * 2).tolist()
            idx[0] = None
            mask = rng.choice([True, False, None], n).tolist()
            for values in (s, df):
                expected_take = values.gather(idx) if isinstance(values, pl.Series) else values[idx]
                expected_filter = values.filter(pl.Series(mask, dtype=pl.Boolean))
                for route in self.routes:
                    with self.subTest(n=n, type=type(values).__name__, route=route):
                        self.equal(mp.take(values, idx, execution=route), expected_take)
                        self.equal(mp.filter(values, mask, execution=route), expected_filter)

    def test_invalid_input_and_bounds(self):
        s = pl.Series("x", [1, 2, 3])
        for indices in ([3], [-4], pl.Series([2**64 - 1], dtype=pl.UInt64)):
            with self.subTest(indices=indices):
                with self.assertRaises(pl.exceptions.OutOfBoundsError):
                    mp.take(s, indices)
        with self.assertRaises(pl.exceptions.ShapeError):
            mp.filter(s, [True, False])
        for call in (lambda: mp.take(s, [1.5]), lambda: mp.take(s, [True]),
                     lambda: mp.filter(s, [1, 0, 1]),
                     lambda: mp.take(pl.Series("s", ["x"]), [0]),
                     lambda: mp.filter(pl.DataFrame({"x": ["a"]}), [True]),
                     lambda: mp.take(s, [0], execution="invalid")):
            with self.assertRaises((TypeError, ValueError)):
                call()

    def test_export_lifetime_and_gpu_dispatch(self):
        s = pl.Series("x", range(1024), dtype=pl.Int64)
        for route in self.routes:
            before = self.context.counters()["gpu_operations"]
            actual = mp.take(s, [5, None, -1, 0], execution=route)
            filtered = mp.filter(s, pl.Series("m", [x % 2 == 0 for x in range(len(s))]), execution=route)
            after = self.context.counters()["gpu_operations"]
            if route == "gpu":
                self.assertGreaterEqual(after - before, 2)
            _residency.clear()
            gc.collect()
            self.equal(actual, s.gather([5, None, -1, 0]))
            self.equal(filtered, s.filter(pl.Series([x % 2 == 0 for x in range(len(s))])))

    def test_mutable_numpy_backing_is_snapshotted_each_call(self):
        for route in self.routes:
            data = np.arange(8, dtype=np.int64)
            s = pl.Series("x", data)
            indices = [0, 1, 2]
            mask = [True, True, True, False, False, False, False, False]
            self.equal(mp.take(s, indices, execution=route), s.gather(indices))
            self.equal(mp.filter(s, mask, execution=route), s.filter(pl.Series(mask)))
            frame = pl.DataFrame([s, s.cast(pl.Float64).alias("y")])
            self.equal(mp.take(frame, indices, execution=route), frame[indices])
            data[1] = 99
            self.assertEqual(s[1], 99)  # the fixture actually shares its backing buffer
            self.assertEqual(frame["x"][1], 99)
            self.equal(mp.take(s, indices, execution=route), s.gather(indices))
            self.equal(mp.filter(s, mask, execution=route), s.filter(pl.Series(mask)))
            self.equal(mp.take(frame, indices, execution=route), frame[indices])
            self.equal(mp.filter(frame, mask, execution=route), frame.filter(pl.Series(mask)))

    def test_mutable_selectors_and_default_execution(self):
        values = pl.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
        indexes = np.array([0, 1], dtype=np.int64)
        flags = bytearray([0b001])
        indices = pl.Series(indexes)
        mask = pl.from_arrow(pa.Array.from_buffers(pa.bool_(), 3, [None, pa.py_buffer(flags)]))
        self.equal(mp.take(values, indices), values[indices])
        self.equal(mp.filter(values, mask), values.filter(mask))
        indexes[0] = 2
        flags[0] = 0b100
        self.assertEqual(indices.to_list(), [2, 1])
        self.assertEqual(mask.to_list(), [False, False, True])
        self.equal(mp.take(values, indices), values[indices])
        self.equal(mp.filter(values, mask), values.filter(mask))
        if not self.context.metal:
            from metal_arrow import NativeError
            with self.assertRaises(NativeError):
                mp.take(values, indices, execution="gpu")

    def test_integer_predicate_dtypes_operators_and_extrema(self):
        comparisons = {"==": operator.eq, "!=": operator.ne, "<": operator.lt,
                       "<=": operator.le, ">": operator.gt, ">=": operator.ge}
        for dtype, width in ((pl.Int8, 8), (pl.UInt8, 8), (pl.Int16, 16), (pl.UInt16, 16),
                             (pl.Int32, 32), (pl.UInt32, 32), (pl.Int64, 64), (pl.UInt64, 64)):
            if dtype.is_signed_integer():
                low, mid, high = -(1 << (width - 1)), -1, (1 << (width - 1)) - 1
            else:
                low, mid, high = 0, 1 << (width - 1), (1 << width) - 1
            s = pl.Series("amount", [mid, low, None, high, mid, low + 1, high - 1], dtype=dtype)
            # Cover padded predicate slots and the extreme thresholds for which
            # no larger or smaller key can be represented. Preserve duplicates.
            small = [(">", high), ("<", low), (">=", high), ("<=", low),
                     ("!=", mid), ("==", high - 1), (">=", high), (">=", low)]
            exprs = [comparisons[op](pl.col("amount"), pl.lit(value, dtype=dtype))
                     .sum().alias(f"p{i}") for i, (op, value) in enumerate(small)]
            oracle = s.to_frame().select(exprs).row(0)
            for route in self.routes:
                for op, compare in comparisons.items():
                    for scalar in (low, mid, high):
                        with self.subTest(dtype=dtype, route=route, op=op, scalar=scalar):
                            expected = s.filter(compare(s, scalar))
                            self.equal(mp.filter_where(s, None, op, scalar, execution=route), expected)
                            self.assertEqual(mp.count_where(s, None, op, scalar, execution=route), len(expected))
                # Extrema exercise inclusive boundaries and unsigned scalars
                # beyond INT64_MAX. Preserve the caller's order and duplicates.
                specs = [(op, value) for value in (high, low, mid, high - 1, mid)
                         for op in comparisons]
                expected = tuple(comparisons[op](s, value).sum() for op, value in specs)
                with mp.prepare_count_where(s, None, execution=route) as key:
                    self.assertEqual(key.count_where_many(iter(specs)), expected)
                    for count in range(2, 9):
                        with self.subTest(dtype=dtype, route=route, predicates=count):
                            self.assertEqual(key.count_where_many(small[:count]), oracle[:count])

    def test_filter_where_nulls_empty_and_independent_chunks(self):
        key = pl.concat([pl.Series("key", [4, 0, None, -1]), pl.Series("key", [5, 1, None])], rechunk=False)
        payload = pl.concat([pl.Series("pay", [0., None, 8., 9., None]),
                             pl.Series("pay", [0., float("nan")])], rechunk=False)
        two = pl.DataFrame([payload, key]).slice(1, 6)
        five = two.with_columns(key2=pl.col("key"), pay2=pl.col("pay"), pay3=pl.col("pay"))
        all_null = pl.DataFrame({"key": pl.Series([None] * 33, dtype=pl.Int8)})
        for df in (two, five, two.clear(), all_null):
            for route in self.routes:
                for scalar in (-100, 0, 100):
                    with self.subTest(rows=len(df), width=df.width, route=route, scalar=scalar):
                        self.equal(mp.filter_where(df, "key", ">", np.int16(scalar), execution=route),
                                   df.filter(pl.col("key") > scalar))

    def test_filter_where_snapshots_and_dispatch(self):
        data = np.arange(1025, dtype=np.int64)
        s = pl.Series("amount", data)
        df = pl.DataFrame([s.cast(pl.Float32).alias("payload"), s])
        for route in [*self.routes, None, "auto"]:
            with self.subTest(route=route):
                before = self.context.counters()
                actual = mp.filter_where(df, "amount", ">=", 41, execution=route)
                after = self.context.counters()
                expected = df.filter(pl.col("amount") >= 41)
                if route == "gpu" or (route is None and self.context.metal):
                    self.assertGreater(after["gpu_dispatches"], before["gpu_dispatches"])
                    self.assertEqual(after["gpu_command_buffers"] - before["gpu_command_buffers"], 2)
                if route == "cpu":
                    self.assertEqual(after["gpu_dispatches"], before["gpu_dispatches"])
                data[1] = 100 if data[1] == 1 else 1
                self.equal(mp.filter_where(s, "amount", "<", 3, execution=route), s.filter(s < 3))
                gc.collect()
                self.equal(actual, expected)
        if not self.context.metal:
            from metal_arrow import NativeError
            with self.assertRaises(NativeError):
                mp.filter_where(df, "amount", ">", 0, execution="gpu")

    def test_filter_where_word_tile_and_scan_boundaries(self):
        rng = np.random.default_rng(20261106)
        n = 32775
        key = pl.from_arrow(pa.array(rng.integers(-8, 8, n, dtype=np.int16),
                                     mask=rng.random(n) < .15)).rename("key")
        payload = pl.from_arrow(pa.array(rng.standard_normal(n),
                                         mask=rng.random(n) < .2)).rename("x")
        frame = pl.DataFrame([payload, key, key.cast(pl.Int64).alias("y"), payload.cast(pl.Float32).alias("z")])
        for length in (31, 32, 33, 8191, 8192, 8193, 32767, 32768, 32769):
            df = frame.slice(3, length)
            expected = df.filter(pl.col("key") == 3)
            for route in self.routes:
                with self.subTest(length=length, route=route):
                    self.equal(mp.filter_where(df, "key", "==", 3, execution=route), expected)

    def test_integer_predicate_validation(self):
        s = pl.Series("k", [0, 1], dtype=pl.UInt8)
        df = s.to_frame()
        for method in (mp.filter_where, mp.count_where):
            for bad in (1.5, True, np.bool_(False), None, "1", pl.lit(1)):
                with self.subTest(method=method.__name__, value=bad), self.assertRaises(TypeError):
                    method(s, None, ">", bad)
            for bad in (-1, 256, 1 << 90):
                with self.assertRaises(OverflowError):
                    method(s, None, "==", bad)
            for bad in (-129, 128):
                with self.assertRaises(OverflowError):
                    method(s.cast(pl.Int8), None, "==", bad)
            for bad in ("contains", "gt", None):
                with self.assertRaises(ValueError):
                    method(s, None, bad, 0)
            with self.assertRaises(TypeError):
                method(s.cast(pl.Float64), None, ">", 0)
            with self.assertRaises(TypeError):
                method(df, None, ">", 0)
            for values in (s, df):
                with self.assertRaises(pl.exceptions.ColumnNotFoundError):
                    method(values, "absent", ">", 0)

    def test_count_where_chunked_slices_empty_and_dispatch(self):
        rng = np.random.default_rng(20261106)
        n = 65540
        source = pl.from_arrow(pa.array(rng.integers(-4, 4, n, dtype=np.int16),
                                        mask=rng.random(n) < .25)).rename("k")
        key = pl.concat([source.slice(5, 31), source.slice(27, 33), source.slice(3, 8193),
                         source.slice(1, 32769)], rechunk=False)
        self.assertGreater(key.n_chunks(), 1)
        keys = (key, key.head(0), pl.Series("k", [None] * 35, dtype=pl.Int16))
        for s in keys:
            expected = len(s.filter(s != np.int16(-2)))
            for route in [*self.routes, None, "auto"]:
                with self.subTest(rows=len(s), route=route):
                    before = self.context.counters()
                    count = mp.count_where(s, "k", "!=", np.int16(-2), execution=route)
                    after = self.context.counters()
                    self.assertIs(type(count), int)
                    self.assertEqual(count, expected)
                    gpu = route == "gpu" or (route is None and self.context.metal)
                    dispatches = int(gpu and len(s) > 0)
                    self.assertEqual(after["gpu_dispatches"] - before["gpu_dispatches"], dispatches)
                    self.assertEqual(after["gpu_command_buffers"] - before["gpu_command_buffers"], dispatches)
        if not self.context.metal:
            from metal_arrow import NativeError
            with self.assertRaises(NativeError):
                mp.count_where(key, None, "==", 0, execution="gpu")

    def test_count_where_only_snapshots_key_and_observes_mutation(self):
        data = np.arange(5, dtype=np.int64)
        frame = pl.DataFrame({"text": ["a", None, "c", "d", ""], "key": data,
                              "nested": [[1], None, [], [3, 4], [0]]})
        with self.assertRaises(TypeError):
            mp.filter_where(frame, "key", ">", 2)  # materializing filters still require numeric payloads
        for route in self.routes:
            for value in (100, 0):
                data[0] = value
                self.assertEqual(frame["key"][0], value)
                expected = frame.filter(pl.col("key") > 2).height
                with (patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as imports,
                      patch.object(self.context, "export_chunked", wraps=self.context.export_chunked) as exports):
                    self.assertEqual(mp.count_where(frame, "key", ">", 2, execution=route), expected)
                imports.assert_called_once()
                self.assertEqual(imports.call_args.args[0].type, pa.int64())
                exports.assert_not_called()

    def test_prepared_count_snapshots_only_key_once(self):
        for route in self.routes:
            values = np.arange(6, dtype=np.int64)
            validity = bytearray([0b111110])
            arrow = pa.Array.from_buffers(pa.int64(), 6, [pa.py_buffer(validity), pa.py_buffer(values)])
            frame = pl.DataFrame({"payload": ["a", None, "", "b", "c", None], "key": pl.from_arrow(arrow)})
            with (patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as imports,
                  patch.object(self.context, "export_chunked", wraps=self.context.export_chunked) as exports):
                with mp.prepare_count_where(frame, "key", execution=route) as prepared:
                    imports.assert_called_once()
                    self.assertEqual(imports.call_args.args[0].type, pa.int64())
                    self.assertEqual(prepared.count_where(">", 2), 3)
                    values[:] = -1
                    validity[0] = 0b011111
                    self.assertEqual(frame["key"].to_list(), [-1] * 5 + [None])
                    self.assertEqual(prepared.count_where(">", 2), 3)
                    self.assertEqual(prepared.count_where("==", np.int64(0)), 0)
                    self.assertEqual(prepared.count_where_many([("==", np.int64(0)), (">", 2)]), (0, 3))
                imports.assert_called_once()
                exports.assert_not_called()
            with mp.prepare_count_where(frame, "key", execution=route) as fresh:
                self.assertEqual(fresh.count_where(">", 2), 0)

    @staticmethod
    def _immutable_arrow_key():
        # Both logical spans have a full page of bytes-owned padding on either
        # side, regardless of how CPython aligned the enclosing allocation.
        page = mmap.PAGESIZE
        owner = bytes(range(256)) * (4 * page // 256)
        raw = pa.py_buffer(owner)
        values, validity = raw.slice(page, 256 * 4), raw.slice(2 * page, 32)
        return owner, pa.Array.from_buffers(pa.int32(), 256, [validity, values])

    def test_zero_copy_prepared_buffers_and_lifetime(self):
        from metal_arrow import NativeError
        owner, arrow = self._immutable_arrow_key()
        s = pl.from_arrow(arrow).rename("k")
        key = pl.concat([s.slice(8, 88), s.slice(16, 96)], rechunk=False)
        frame = pl.DataFrame({"k": key, "text": ["unused"] * len(key)})
        expected = ((key >= 0).sum(), (key < 0).sum(), (key == 0).sum())
        if not self.context.metal:
            with self.assertRaises(NativeError):
                mp.prepare_count_where(frame, "k", execution="gpu", import_mode="zero_copy", immutable_owner=owner)
            return
        with mp.prepare_count_where(frame, "k", execution="gpu", import_mode="zero_copy", immutable_owner=owner) as prepared:
            self.assertEqual(prepared.copied_bytes, 0)
            self.assertEqual(prepared.zero_copy_bytes, 4 * len(key) + len(key) // 8)
            # Check original logical values AND bitmap addresses independent of the
            # import counters. The exported buffers retain the same backing owner.
            with self.context.lock:
                exported = self.context.export_chunked(prepared._handle, pa.int32())
            for original, chunk in zip(pa.chunked_array(key).chunks, exported.chunks, strict=True):
                bitmap, values = original.buffers()
                out_bitmap, out_values = chunk.buffers()
                self.assertEqual(values.address + 4 * original.offset, out_values.address + 4 * chunk.offset)
                self.assertEqual(bitmap.address + original.offset // 8, out_bitmap.address + chunk.offset // 8)
            del original, chunk, bitmap, values, out_bitmap, out_values
            saved = key.to_list()
            del frame, key, s, arrow, owner
            gc.collect()
            self.assertEqual(prepared.count_where_many([(">=", 0), ("<", 0), ("==", 0)]), expected)
        self.assertEqual(exported.to_pylist(), saved)

    def test_zero_copy_checks_validity_and_rejects_readonly_aliases(self):
        from metal_arrow import NativeError
        owner, arrow = self._immutable_arrow_key()
        valid = bytearray(arrow.buffers()[0].to_pybytes())
        aliased = pa.Array.from_buffers(pa.int32(), len(arrow),
                                        [pa.py_buffer(memoryview(valid).toreadonly()), arrow.buffers()[1]])
        key = pl.from_arrow(aliased)
        expected = key.drop_nulls().len()
        if self.context.metal:
            with self.assertRaises(NativeError):
                mp.prepare_count_where(key, None, execution="gpu", import_mode="zero_copy", immutable_owner=owner)
            with self.assertRaises(ValueError):
                mp.prepare_count_where(key, None, execution="gpu", import_mode="zero_copy")
        with self.assertRaises(TypeError):
            mp.prepare_count_where(key, None, import_mode="auto", immutable_owner=memoryview(valid).toreadonly())
        with mp.prepare_count_where(key, None, import_mode="auto", immutable_owner=owner) as prepared:
            self.assertEqual(prepared.zero_copy_bytes, 0)
            self.assertEqual(prepared.copied_bytes, 4 * len(key) + len(valid))
            valid[:] = bytes(len(valid))
            self.assertEqual(prepared.count_where(">=", -(1 << 31)), expected)
        # A read-only NumPy view can still have a writable alias.
        original = np.arange(32, dtype=np.int32)
        view = original.view()
        view.flags.writeable = False
        s = pl.Series(view)
        with mp.prepare_count_where(s, None, import_mode="auto") as prepared:
            self.assertEqual(prepared.zero_copy_bytes, 0)
            original[:] = -1
            self.assertEqual(prepared.count_where(">=", 0), len(s))

    def test_zero_copy_slices_small_owners_and_empty(self):
        from metal_arrow import NativeError
        owner, arrow = self._immutable_arrow_key()
        s = pl.from_arrow(arrow)
        small = bytes(range(32))
        short = pl.from_arrow(pa.Array.from_buffers(pa.uint8(), 32, [None, pa.py_buffer(small)]))
        # A bit-shifted bitmap or nonzero unused tail bits need repacking. A 32-byte allocation
        # cannot attest to the full VM page Metal wraps, even for zero offset.
        for key, witness in ((s.slice(3, 128), owner), (s.head(65), owner),
                             (short, small), (s, bytes(bytearray(owner)))):
            if self.context.metal:
                with self.assertRaises(NativeError):
                    mp.prepare_count_where(key, None, execution="gpu", import_mode="zero_copy", immutable_owner=witness)
            with mp.prepare_count_where(key, None, import_mode="auto", immutable_owner=witness) as prepared:
                self.assertEqual(prepared.zero_copy_bytes, 0)
                self.assertGreater(prepared.copied_bytes, 0)
                self.assertEqual(prepared.count_where(">", 0), (key > 0).sum())
        if self.context.metal:
            with mp.prepare_count_where(s.head(0), None, execution="gpu", import_mode="zero_copy", immutable_owner=owner) as prepared:
                self.assertEqual((prepared.copied_bytes, prepared.zero_copy_bytes), (0, 0))
                self.assertEqual(prepared.count_where_many([("==", 0), ("!=", 0)]), (0, 0))

    def test_auto_import_accounts_for_each_chunk(self):
        from metal_arrow import NativeError
        owner, arrow = self._immutable_arrow_key()
        # Separate immutable allocations can witness bitmap and values.
        bitmap_owner = bytes(bytearray(owner))
        bitmap = pa.py_buffer(bitmap_owner).slice(2 * mmap.PAGESIZE, 32)
        witnessed = pl.from_arrow(pa.Array.from_buffers(pa.int32(), 256, [bitmap, arrow.buffers()[1]]))
        mutable = np.arange(64, dtype=np.int32)
        key = pl.concat([witnessed, pl.Series(mutable)], rechunk=False)
        expected = (key >= 0).sum()
        if self.context.metal:
            with self.assertRaises(NativeError):
                mp.prepare_count_where(key, None, execution="gpu", import_mode="zero_copy",
                                       immutable_owner=(owner, bitmap_owner))
        with mp.prepare_count_where(key, None, import_mode="auto", immutable_owner=(owner, bitmap_owner)) as prepared:
            self.assertEqual(prepared.zero_copy_bytes, 1056 if self.context.metal else 0)
            self.assertEqual(prepared.copied_bytes, 256 if self.context.metal else 1312)
            mutable[:] = -1
            self.assertEqual(prepared.count_where(">=", 0), expected)

    def test_zero_copy_adjacent_ipc_buffers_can_be_prepared_repeatedly(self):
        if not self.context.metal:
            return
        # The bitmap ends and the values start inside the same VM page, as
        # with adjacent buffers in IPC. The values also extend past that page.
        page = mmap.PAGESIZE
        owner = bytes(range(256)) * (6 * page // 256)
        backing = pa.py_buffer(owner)
        start = page + (-backing.address % page)
        rows = page // 2
        bitmap_size, values_size = rows // 8, rows * 4
        bitmap = backing.slice(start, bitmap_size)
        values = backing.slice(start + bitmap_size, values_size)
        source = pl.from_arrow(pa.Array.from_buffers(pa.int32(), rows, [bitmap, values]))
        expected = ((source > 0).sum(), (source <= 0).sum())
        for _ in range(3):
            with mp.prepare_count_where(source, None, execution="gpu", import_mode="zero_copy",
                                        immutable_owner=owner) as key:
                self.assertEqual(key.count_where_many([(">", 0), ("<=", 0)]), expected)
                self.assertEqual((key.copied_bytes, key.zero_copy_bytes), (0, bitmap_size + values_size))

    def test_prepared_count_chunked_integer_limits_and_empty(self):
        high = (1 << 64) - 1
        key = pl.concat([pl.Series("k", [1, None, high, 0, 1], dtype=pl.UInt64).slice(1, 3),
                         pl.Series("k", [None, high - 1, high, 0], dtype=pl.UInt64)], rechunk=False)
        self.assertGreater(key.n_chunks(), 1)
        comparisons = [("==", operator.eq, high), ("!=", operator.ne, 0), ("<", operator.lt, 1),
                       ("<=", operator.le, high), (">", operator.gt, 1 << 63), (">=", operator.ge, 0)]
        for s in (key, key.head(0), pl.Series("k", [None] * 33, dtype=pl.UInt64)):
            expected = [len(s.filter(compare(s, value))) for _, compare, value in comparisons]
            for route in [*self.routes, None, "auto"]:
                with self.subTest(length=len(s), route=route):
                    before = self.context.counters()
                    with mp.prepare_count_where(s, None, execution=route) as prepared:
                        actual = [prepared.count_where(op, value) for op, _, value in comparisons]
                    self.assertEqual(actual, expected)
                    self.assertTrue(all(type(x) is int for x in actual))
                    gpu = route == "gpu" or (route is None and self.context.metal)
                    dispatches = len(comparisons) if gpu and len(s) else 0
                    after = self.context.counters()
                    for counter in ("gpu_dispatches", "gpu_command_buffers"):
                        self.assertEqual(after[counter] - before[counter], dispatches)

    def test_prepared_count_validation_and_close(self):
        s = pl.Series("key", [-128, None, 127], dtype=pl.Int8)
        with patch.object(self.context.lib, "ma_chunked_release",
                          wraps=self.context.lib.ma_chunked_release) as releases:
            with self.assertRaisesRegex(ValueError, "user error"):
                with mp.prepare_count_where(s, "key", execution="cpu") as prepared:
                    for op, value, error in [("gt", 3, ValueError), (">", True, TypeError),
                                             ("<", -129, OverflowError), (">=", 128, OverflowError)]:
                        with self.assertRaises(error):
                            prepared.count_where(op, value)
                    self.assertEqual(prepared.count_where("<=", -128), 1)
                    raise ValueError("user error")
            releases.assert_called_once()
            prepared.close()
            with self.assertRaises(RuntimeError):
                prepared.count_where("==", 0)
            releases.assert_called_once()
        for values, column, error in [(s.cast(pl.Float32), None, TypeError),
                                      (s.to_frame().lazy(), "key", TypeError),
                                      (s, "missing", pl.exceptions.ColumnNotFoundError),
                                      (s.to_frame(), None, TypeError)]:
            with self.assertRaises(error):
                mp.prepare_count_where(values, column)
        with self.assertRaises(ValueError):
            mp.prepare_count_where(s, None, execution="bad mode")
        if not self.context.metal:
            from metal_arrow import NativeError
            with patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as imports:
                with self.assertRaises(NativeError):
                    mp.prepare_count_where(s, None, execution="gpu")
                imports.assert_not_called()

    def test_prepared_count_many_chunks_dispatch_and_order(self):
        rng = np.random.default_rng(20261106)
        data = rng.integers(-257, 257, size=8300, dtype=np.int32)
        source = pl.from_arrow(pa.array(data, mask=rng.random(len(data)) < .33)).rename("k")
        key = pl.concat([source.slice(3, 31), source.slice(50, 8201), source.slice(12, 33)], rechunk=False)
        self.assertGreater(key.n_chunks(), 1)
        operators = {"==": operator.eq, ">=": operator.ge, "<": operator.lt,
                     "!=": operator.ne, ">": operator.gt, "<=": operator.le}
        thresholds = rng.permutation(np.arange(-512, 512)).tolist()
        specs = list(zip(cycle(operators), thresholds))
        for s in (key, key.head(0), pl.Series("k", [None] * 35, dtype=pl.Int32)):
            expected = tuple(operators[op](s, value).sum() for op, value in specs)
            for route in self.routes:
                with mp.prepare_count_where(s, None, execution=route) as prepared:
                    for count in (*range(10), 513, len(specs)):
                        with self.subTest(route=route, rows=len(s), predicates=count):
                            before = self.context.counters()
                            actual = prepared.count_where_many(specs[:count])
                            after = self.context.counters()
                            self.assertIs(type(actual), tuple)
                            self.assertEqual(actual, expected[:count])
                            self.assertTrue(all(type(n) is int for n in actual))
                            dispatches = int(bool(count and len(s) and route == "gpu"))
                            for counter in ("gpu_dispatches", "gpu_command_buffers"):
                                self.assertEqual(after[counter] - before[counter], dispatches)

    def test_prepared_count_many_validates_before_dispatch(self):
        s = pl.Series("k", [1, None, -3], dtype=pl.Int8)
        for route in self.routes:
            with mp.prepare_count_where(s, None, execution=route) as prepared:
                before = self.context.counters()
                for bad, error in [((">", 128), OverflowError), (("==", True), TypeError),
                                   (("~", 1), ValueError), ((1,), (ValueError, TypeError))]:
                    with self.assertRaises(error):
                        prepared.count_where_many([("==", 1), bad])
                with self.assertRaises(ValueError):
                    prepared.count_where_many([("==", 1)] * 1025)
                after = self.context.counters()
                self.assertEqual(after["gpu_dispatches"], before["gpu_dispatches"])
                self.assertEqual(prepared.count_where_many([("==", 1)]), (1,))
            with self.assertRaises(RuntimeError):
                prepared.count_where_many([])

    def test_prepared_small_counts_tile_and_chunk_tails(self):
        # Mix chunks on either side of SIMD-group and threadgroup boundaries.
        lengths = (255, 256, 257, 2047, 2048, 2049)
        data = np.arange(sum(lengths), dtype=np.int64) - 1024
        full = pl.Series("k", data)
        parts = []
        start = 0
        for i, length in enumerate(lengths):
            values = data[start:start + length]
            mask = None if i % 2 else values % 7 == 0
            parts.append(pl.from_arrow(pa.array(values, mask=mask)).rename("k"))
            start += length
        ragged = pl.concat(parts, rechunk=False)
        self.assertEqual([len(chunk) for chunk in ragged.get_chunks()], list(lengths))
        comparisons = [(">=", operator.ge, -1), ("!=", operator.ne, 3999), ("==", operator.eq, -512),
                       ("<=", operator.le, -2), (">", operator.gt, 100), ("<", operator.lt, -500),
                       ("==", operator.eq, -512), ("<", operator.lt, -513)]
        specs = [(op, value) for op, _, value in comparisons]
        exprs = [compare(pl.col("k"), value).sum().alias(f"p{i}")
                 for i, (_, compare, value) in enumerate(comparisons)]
        for key in (full, ragged):
            expected = key.to_frame().select(exprs).row(0)
            for route in self.routes:
                with mp.prepare_count_where(key, None, execution=route) as prepared:
                    for count in range(2, 9):
                        with self.subTest(chunks=key.n_chunks(), route=route, predicates=count):
                            self.assertEqual(prepared.count_where_many(specs[:count]), expected[:count])

    def test_prepared_count_handle_ownership(self):
        values = np.arange(6, 10, dtype=np.int32)
        source = weakref.ref(values)
        s = pl.Series("key", values)
        with patch.object(self.context.lib, "ma_chunked_release",
                          wraps=self.context.lib.ma_chunked_release) as releases:
            prepared = mp.prepare_count_where(s, None, execution="cpu")
            del s, values
            gc.collect()
            self.assertIsNone(source())
            for clone in (copy.copy, copy.deepcopy):
                with self.assertRaises(TypeError):
                    clone(prepared)
            self.assertEqual(prepared.count_where("==", 7), 1)
            releases.assert_not_called()
            del prepared
            gc.collect()
            releases.assert_called_once()

    def test_filter_count_scalar_nulls_and_empty(self):
        # Null payloads still count when a valid mask bit selects them.
        for s in (pl.Series("x", [], dtype=pl.String), pl.Series("x", [None], dtype=pl.String),
                  pl.Series("x", [None, "x", None])):
            for values in (s, s.to_frame()):
                masks = ([True], [False], [None], [False] * len(s), [True] * len(s), [None] * len(s))
                for mask in masks:
                    expected = len(values.filter(pl.Series(mask, dtype=pl.Boolean)))
                    for route in self.routes:
                        with self.subTest(size=len(values), mask=mask, route=route):
                            actual = mp.filter_count(values, mask, execution=route)
                            self.assertIs(type(actual), int)
                            self.assertEqual(actual, expected)
        self.assertEqual(mp.filter_count(pl.DataFrame(), []), 0)

    def test_filter_count_chunked_slices_and_dispatch(self):
        rng = np.random.default_rng(20261106)
        size = 32777
        source = pl.from_arrow(pa.array(rng.random(size) < 0.35, mask=rng.random(size) < 0.23))
        mask = pl.concat([source.slice(3, 7), source.slice(13, 32), source.slice(2, 8193),
                          source.slice(5, 32769)], rechunk=False)
        self.assertGreater(mask.n_chunks(), 1)
        values = pl.Series("values", range(len(mask)), dtype=pl.Int32)
        expected = len(values.filter(mask))
        for route in [*self.routes, None, "auto"]:
            before = self.context.counters()
            result = mp.filter_count(values, mask, execution=route)
            after = self.context.counters()
            self.assertEqual(result, expected)
            if route == "gpu" or (route is None and self.context.metal):
                self.assertEqual(after["gpu_command_buffers"] - before["gpu_command_buffers"], 1)
                self.assertGreater(after["gpu_dispatches"], before["gpu_dispatches"])
            else:
                self.assertEqual(after["gpu_dispatches"], before["gpu_dispatches"])

    def test_filter_count_only_imports_mask_and_reads_fresh_bits(self):
        values = pl.DataFrame({"text": ["a", None, "c", "d"], "list": [[1], [], [2], None]})
        flags = bytearray([0b0101])
        mask = pl.from_arrow(pa.Array.from_buffers(pa.bool_(), 4, [None, pa.py_buffer(flags)]))
        for route in self.routes:
            for byte in (0b0101, 0b1110):
                flags[0] = byte
                # Polars caches bitmap counts on this Series. Build its reference
                # selection from the current bits after each foreign mutation.
                expected = values.filter(pl.Series(mask.to_list(), dtype=pl.Boolean)).height
                self.assertEqual(expected, byte.bit_count())
                with patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as snapshot:
                    self.assertEqual(mp.filter_count(values, mask, execution=route), expected)
                snapshot.assert_called_once()
                self.assertEqual(snapshot.call_args.args[0].type, pa.bool_())

    def test_filter_count_validation(self):
        values = pl.DataFrame({"x": [1, 2, 3]})
        for wrong in ([], [False, True], [True] * 4):
            with self.assertRaises(pl.exceptions.ShapeError):
                mp.filter_count(values, wrong)
        for wrong in ([1, 0, 0], [0.0], ["true"]):
            with self.assertRaises(TypeError):
                mp.filter_count(values, wrong)
        with self.assertRaises(TypeError):
            mp.filter_count(values.lazy(), [True])
        with self.assertRaises(ValueError):
            mp.filter_count(values, [False], execution="unknown")
        if not self.context.metal:
            from metal_arrow import NativeError
            with self.assertRaises(NativeError):
                mp.filter_count(values, [True], execution="gpu")


if __name__ == "__main__":
    unittest.main()
