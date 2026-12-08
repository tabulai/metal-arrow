"""PyArrow, pandas and NumPy oracle tests for native factorization and dictionary encoding.

The native core never calls these libraries. PyArrow's dictionary_encode and
dictionary_decode pin the bitwise (Arrow hashing) contract; pd.factorize and
groupby pin the numeric (pandas numpy) contract; np.unique pins graph IDs.
MA_S1_ARROW_STORAGE=metal runs every case with CPU-readable shared Metal storage.
"""

import ctypes as c
from decimal import Decimal
import math
import os
import random
import struct
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from test_native_selection import CPU, EINVAL, ENOTSUP, GPU, split
from test_native_table import NativeTableCase, rechunk

FIRST, SORTED = 0, 1
MASK, SENTINEL, ENCODE = 0, 1, 2
BITWISE, NUMERIC = 0, 1
NAN = float("nan")
NAN_PAYLOAD = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000123))[0]


class Options(c.Structure):
    _fields_ = [("struct_size", c.c_uint32), ("abi_version", c.c_uint32), ("order", c.c_uint32),
                ("null_policy", c.c_uint32), ("float_equivalence", c.c_uint32), ("flags", c.c_uint32),
                ("reserved", c.c_uint64 * 2)]


class Result(c.Structure):
    _fields_ = [("codes", c.c_void_p), ("uniques", c.c_void_p), ("representatives", c.c_void_p),
                ("num_uniques", c.c_int64)]


def options(order=FIRST, nulls=MASK, equivalence=BITWISE):
    return Options(c.sizeof(Options), 1, order, nulls, equivalence, 0)


def exact(array):
    """Values with floats as bit patterns: Arrow equality cannot see NaN payloads or -0."""
    if pa.types.is_dictionary(array.type):
        return exact(array.indices), exact(array.dictionary)
    if pa.types.is_floating(array.type):
        width = array.type.bit_width // 8
        bits = np.frombuffer(array.buffers()[1], dtype=f"<u{width}")[array.offset:array.offset + len(array)]
        return [int(value) if valid else None for value, valid in zip(bits, array.is_valid().to_pylist())]
    return array.to_pylist()


def encodable_fixtures():
    fixtures = [
        pa.array([0.0, -0.0, NAN, NAN_PAYLOAD, 1.0, None, -0.0, 1.0, math.inf, NAN]),
        pa.array([1.5, -0.0, 0.0, None, NAN, 1.5], pa.float32()),
        pa.array(["b", "a\x00", "a", "b", "", None, "é", "a\x00", ""]),
        pa.array(["b", None, "b", "東京", ""], pa.large_string()),
        pa.array([b"\xff", b"\x00", b"", None, b"\x00", b"\xff"], pa.binary()),
        pa.array([b"x", None, b"x"], pa.large_binary()),
        pa.array([b"ab", b"aa", None, b"ab"], pa.binary(2)),
        pa.array([True, None, False, True, False]),
        pa.nulls(3),
        pa.array([Decimal("1.5"), Decimal("-2.25"), None, Decimal("1.5")], pa.decimal128(10, 2)),
        pa.array([1, -5, None, 1, -(10 ** 38)], pa.decimal256(40, 0)),
        pa.array([0, -1, None, 0], pa.date32()),
        pa.array([0, 86400000, 0], pa.date64()),
        pa.array([3, 1, None, 3], pa.time32("s")),
        pa.array([3, 3, None], pa.time64("ns")),
        pa.array([5, -1, None, 5], pa.timestamp("ns", tz="Asia/Tokyo")),
        pa.array([5, -3, 5], pa.duration("ms")),
        pa.array([(1, 2, 3), None, (1, 2, 3), (0, 0, 0)], pa.month_day_nano_interval()),
    ]
    for dtype in (pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32(), pa.uint64()):
        info = np.iinfo(dtype.to_pandas_dtype())
        fixtures.append(pa.array([int(info.max), None, int(info.min), int(info.max), 0, None], dtype))
    return fixtures


def first_rows(indices, count):
    """First row of each code in [0, count) from integer indices with nulls."""
    rows = [None] * count
    for row, code in enumerate(indices):
        if code is not None and rows[code] is None:
            rows[code] = row
    return rows


def normalized(values):
    """pandas uniques/codes for comparison: every missing marker as None, floats by repr."""
    result = []
    for value in values:
        if value is None or value is pd.NA or value is pd.NaT or (isinstance(value, (float, np.floating)) and math.isnan(value)):
            result.append(None)
        elif isinstance(value, (float, np.floating)):
            result.append(repr(float(value)))
        elif isinstance(value, (np.integer, np.bool_)):
            result.append(value.item())
        else:
            result.append(value)
    return result


class NativeEncodeTests(NativeTableCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        p, v = c.POINTER, c.c_void_p
        signatures = {
            "ma_column_factorize": [v, v, p(Options), c.c_int, p(Result)],
            "ma_chunked_factorize": [v, v, p(Options), c.c_int, p(Result)],
            "ma_table_factorize": [v, v, p(c.c_int64), c.c_int64, p(Options), c.c_int, p(Result)],
            "ma_column_dictionary_encode": [v, v, p(Options), c.c_int, p(v)],
            "ma_chunked_dictionary_encode": [v, v, p(Options), c.c_int, p(v)],
            "ma_table_dictionary_encode": [v, v, p(c.c_int64), c.c_int64, p(Options), c.c_int, p(v)],
            "ma_column_dictionary_decode": [v, v, c.c_int, p(v)],
            "ma_chunked_dictionary_decode": [v, v, c.c_int, p(v)],
            "ma_table_dictionary_decode": [v, v, p(c.c_int64), c.c_int64, c.c_int, p(v)],
        }
        for name, arguments in signatures.items():
            function = getattr(cls.lib, name)
            function.argtypes, function.restype = arguments, c.c_int

    def factorize(self, handle, settings, chunked=False):
        result = Result()
        name = "ma_chunked_factorize" if chunked else "ma_column_factorize"
        self.ok(getattr(self.lib, name)(self.context, handle, c.byref(settings) if settings else None, CPU,
                                        c.byref(result)))
        self.columns.extend([result.codes, result.uniques, result.representatives])
        codes, field = self.export_array(result.codes)
        self.assertEqual((field.type, field.nullable), (pa.int64(), settings is None or settings.null_policy == MASK))
        return (codes, self.export_array(result.uniques)[0], self.export_array(result.representatives)[0],
                result.num_uniques)

    def table_factorize(self, table, columns, settings):
        result = Result()
        native = (c.c_int64 * len(columns))(*columns)
        self.ok(self.lib.ma_table_factorize(self.context, table, native, len(columns), c.byref(settings), CPU,
                                            c.byref(result)))
        self.columns.extend([result.codes, result.representatives])
        self.tables.append(result.uniques)
        return (self.export_array(result.codes)[0], self.read_stream(result.uniques)[0],
                self.export_array(result.representatives)[0])

    def encode(self, handle, settings=None, chunked=False):
        result = c.c_void_p()
        name = "ma_chunked_dictionary_encode" if chunked else "ma_column_dictionary_encode"
        self.ok(getattr(self.lib, name)(self.context, handle, c.byref(settings) if settings else None, CPU,
                                        c.byref(result)))
        (self.collections if chunked else self.columns).append(result.value)
        return result.value

    def decode(self, handle, chunked=False):
        result = c.c_void_p()
        name = "ma_chunked_dictionary_decode" if chunked else "ma_column_dictionary_decode"
        self.ok(getattr(self.lib, name)(self.context, handle, CPU, c.byref(result)))
        (self.collections if chunked else self.columns).append(result.value)
        return result.value

    def test_encode_matches_pyarrow_for_every_encodable_type(self):
        for source in encodable_fixtures():
            for value in (source, source.slice(1)):
                field = pa.field("列", value.type, metadata={b"k": b"\x00v"})
                handle = self.import_value(value, field)
                for name, policy in (("mask", MASK), ("encode", ENCODE)):
                    with self.subTest(dtype=str(value.type), offset=value.offset, nulls=name):
                        expected = pc.dictionary_encode(value, null_encoding=name)
                        actual, actual_field = self.export_array(self.encode(handle, options(nulls=policy)))
                        self.assertEqual(exact(actual), exact(expected))
                        self.assertEqual(actual_field.type, expected.type)
                        self.assertEqual((actual_field.name, actual_field.metadata), (field.name, field.metadata))

    def test_chunked_encode_shares_one_dictionary_and_keeps_empty_chunks(self):
        rng = random.Random(31)
        for trial in range(10):
            values = [rng.choice(("x", "東", "", None, "x\x00")) for _ in range(rng.randrange(60))]
            source = pa.chunked_array(split(rng, values), pa.string())
            handle = self.import_chunked(source, pa.field("s", pa.string()))
            for name, policy in (("mask", MASK), ("encode", ENCODE)):
                with self.subTest(trial=trial, nulls=name):
                    expected = pc.dictionary_encode(source, null_encoding=name)
                    chunks = self.exported_chunks(self.encode(handle, options(nulls=policy), chunked=True))
                    self.assertEqual([len(array) for array, _ in chunks], [len(chunk) for chunk in source.chunks])
                    # PyArrow 20 drops empty chunks; the nonempty ones agree.
                    self.assertEqual([exact(array.indices) for array, _ in chunks if len(array)],
                                     [exact(chunk.indices) for chunk in expected.chunks])
                    dictionary = pc.dictionary_encode(pa.array(values, pa.string()), null_encoding=name).dictionary
                    self.assertTrue(all(array.dictionary.equals(dictionary) for array, _ in chunks))
                    self.assertEqual(len({array.dictionary.buffers()[1].address for array, _ in chunks}), 1)

    def test_decode_matches_pyarrow_and_keeps_field_and_extension_metadata(self):
        for source in encodable_fixtures():
            encoded = pc.dictionary_encode(source)
            field = pa.field("f", encoded.type, nullable=False, metadata={b"k": b"v"})
            with self.subTest(dtype=str(source.type)):
                actual, actual_field = self.export_array(self.decode(self.import_value(encoded, field)))
                self.assertEqual(exact(actual), exact(pc.dictionary_decode(encoded)))
                self.assertEqual((actual_field.name, actual_field.nullable, actual_field.metadata, actual_field.type),
                                 ("f", False, {b"k": b"v"}, source.type))
        chunks = pa.chunked_array([pa.DictionaryArray.from_arrays(pa.array([1, None, 0], pa.int8()), pa.array(["a", "b"])),
                                   pa.DictionaryArray.from_arrays(pa.array([], pa.int8()), pa.array(["z"])),
                                   pa.DictionaryArray.from_arrays(pa.array([0, 0], pa.int8()), pa.array(["z"]))])
        decoded = self.exported_chunks(self.decode(self.import_chunked(chunks, pa.field("d", chunks.type)), chunked=True))
        self.assertEqual([array.to_pylist() for array, _ in decoded], [["b", None, "a"], [], ["z", "z"]])
        ids = pa.array([b"\x01" * 16, b"\x02" * 16], pa.uuid())
        values = pa.DictionaryArray.from_arrays(pa.array([1, 0, 1], pa.int32()), ids)
        field = pa.field("g", values.type, metadata={b"origin": b"field"})
        actual, actual_field = self.export_array(self.decode(self.import_value(values, field)))
        self.assertEqual((actual_field.type, actual_field.metadata), (pa.uuid(), {b"origin": b"field"}))
        self.assertEqual(actual.storage.to_pylist(), [b"\x02" * 16, b"\x01" * 16, b"\x02" * 16])

    def test_bitwise_factorization_matches_pyarrow_hashing(self):
        for source in encodable_fixtures():
            if pa.types.is_null(source.type):
                continue  # dictionary_encode's one-entry null dictionary is an encode-only quirk
            handle = self.import_value(source)
            for policy in (MASK, SENTINEL, ENCODE):
                encoded = pc.dictionary_encode(source, null_encoding="encode" if policy == ENCODE else "mask")
                indices, dictionary = encoded.indices.to_pylist(), encoded.dictionary
                orders = {FIRST: list(range(len(dictionary)))}
                if not pa.types.is_interval(source.type):
                    orders[SORTED] = pc.array_sort_indices(dictionary, null_placement="at_end").to_pylist()
                for order, sequence in orders.items():
                    with self.subTest(dtype=str(source.type), nulls=policy, order=order):
                        position = {code: index for index, code in enumerate(sequence)}
                        missing = -1 if policy == SENTINEL else None
                        expected_codes = [missing if code is None else position[code] for code in indices]
                        codes, uniques, representatives, count = self.factorize(handle, options(order, policy))
                        self.assertEqual(codes.to_pylist(), expected_codes)
                        self.assertEqual(exact(uniques), exact(dictionary.take(pa.array(sequence, pa.int64()))))
                        rows = first_rows(indices, len(dictionary))
                        self.assertEqual(representatives.to_pylist(), [rows[code] for code in sequence])
                        self.assertEqual(count, len(dictionary))

    def test_numeric_factorization_matches_pandas(self):
        datetimes = pd.Series(pd.to_datetime(["2024-01-02", None, "2024-01-01", "2024-01-02"]))
        cases = [
            np.array([0.0, -0.0, NAN, NAN_PAYLOAD, 1.0, NAN, -0.0, 1.0, -math.inf]),
            np.array([2 ** 63 + 5, 1, 2 ** 63 + 5, 0], np.uint64),
            np.array([-(2 ** 62), 2 ** 53 + 1, 2 ** 53, 2 ** 53 + 1], np.int64),
            np.array([True, False, True]),
            np.array(["b", None, "é", "a", "b", "z", None], dtype=object),
            datetimes,
        ]
        for values in cases:
            source = pa.array(values)
            handle = self.import_value(source)
            for sort in (False, True):
                for sentinel in (True, False):
                    with self.subTest(dtype=str(source.type), sort=sort, sentinel=sentinel):
                        codes, uniques = pd.factorize(values, sort=sort, use_na_sentinel=sentinel)
                        settings = options(SORTED if sort else FIRST, SENTINEL if sentinel else ENCODE, NUMERIC)
                        actual_codes, actual_uniques, _, _ = self.factorize(handle, settings)
                        self.assertEqual(actual_codes.to_pylist(), codes.tolist())
                        expected = normalized(list(uniques))
                        actual = normalized(actual_uniques.to_pylist())
                        if pa.types.is_timestamp(source.type):
                            expected = [None if value is None else pd.Timestamp(value) for value in expected]
                            actual = [None if value is None else pd.Timestamp(value) for value in actual]
                        self.assertEqual(actual, expected)

    def test_graph_endpoint_ids_match_numpy_unique(self):
        rng = random.Random(64)
        cases = [
            (np.array([2 ** 62, 5, 2 ** 53 + 1, 5], np.int64), np.array([2 ** 53, 2 ** 62, 7, 5], np.int64)),
            (np.array([2 ** 64 - 1, 3], np.uint64), np.array([3, 2 ** 63], np.uint64)),
            (np.array(["b", "a\x00", "東京"], dtype=object), np.array(["a", "", "b"], dtype=object)),
        ]
        for src, dst in cases:
            with self.subTest(dtype=str(src.dtype)):
                uniques, inverse = np.unique(np.concatenate([src, dst]), return_inverse=True)
                kind = pa.string() if src.dtype == object else pa.from_numpy_dtype(src.dtype)
                field = pa.field("id", kind)
                handles = [self.import_value(pa.array(chunk, kind), field)
                           for chunk in split(rng, list(src)) + split(rng, list(dst))]
                joint = self.create_chunks(handles, field)
                codes, actual_uniques, _, _ = self.factorize(joint, options(SORTED), chunked=True)
                self.assertEqual(codes.to_pylist(), inverse.tolist())
                self.assertEqual(actual_uniques.to_pylist(), uniques.tolist())
                # pandas 3.0.5 object factorize truncates strings at NUL ("a\x00" == "a"),
                # so first-occurrence codes come from a plain dictionary instead.
                seen = {}
                expected = [seen.setdefault(value, len(seen)) for value in np.concatenate([src, dst]).tolist()]
                first, _, _, _ = self.factorize(joint, options(FIRST), chunked=True)
                self.assertEqual(first.to_pylist(), expected)

    def test_table_factorization_matches_pandas_groupby(self):
        rng = random.Random(12)
        frame = pd.DataFrame({
            "a": [rng.choice((1.0, 0.0, -0.0, NAN, 2.5)) for _ in range(80)],
            "b": pd.array([rng.choice(("x", "y", None)) for _ in range(80)], dtype=object),
            "c": np.array([rng.randrange(3) for _ in range(80)], np.int64),
        })
        source = pa.Table.from_pandas(frame, preserve_index=False)
        table = pa.Table.from_arrays([rechunk(rng, column) for column in source.columns], schema=source.schema)
        handle = self.native_table(table)
        for keys in (["a", "b"], ["b", "c", "a"], ["c"]):
            columns = [table.schema.get_field_index(key) for key in keys]
            for sort in (False, True):
                for dropna in (True, False):
                    with self.subTest(keys=keys, sort=sort, dropna=dropna):
                        expected = frame.groupby(keys, sort=sort, dropna=dropna).ngroup()
                        settings = options(SORTED if sort else FIRST, MASK if dropna else ENCODE, NUMERIC)
                        codes, uniques, representatives = self.table_factorize(handle, columns, settings)
                        self.assertEqual(codes.to_pylist(),
                                         [None if math.isnan(code) else int(code) for code in expected.tolist()])
                        rows = representatives.to_pylist()
                        self.assertEqual(sorted(rows), [int(row) for row in frame.drop_duplicates(keys).index
                                                        if not dropna or frame.loc[row, keys].notna().all()])
                        self.assertEqual(uniques.schema.names, keys)
                        self.assertEqual(normalized(uniques.column(keys[0]).to_pylist()),
                                         normalized(table.column(keys[0]).take(pa.array(rows, pa.int64())).to_pylist()))

    def test_table_encode_decode_round_trip_through_pandas(self):
        frame = pd.DataFrame({"group": pd.array(["b", None, "a", "b", "東京"], dtype=pd.ArrowDtype(pa.large_string())),
                              "value": np.arange(5, dtype=np.int64)})
        rng = random.Random(2)
        source = pa.Table.from_pandas(frame, preserve_index=False)
        table = pa.Table.from_arrays([rechunk(rng, column) for column in source.columns], schema=source.schema)
        handle = self.native_table(table)
        group = (c.c_int64 * 1)(0)
        encoded = c.c_void_p()
        self.ok(self.lib.ma_table_dictionary_encode(self.context, handle, group, 1, None, CPU, c.byref(encoded)))
        self.tables.append(encoded.value)
        as_arrow, _ = self.read_stream(encoded.value)
        self.assertEqual(as_arrow.schema.field("group").type, pa.dictionary(pa.int32(), pa.large_string()))
        self.assertEqual(as_arrow.schema.metadata, table.schema.metadata)
        # The kept pandas metadata names the original Arrow dtype; without it the
        # dictionary converts to a Categorical in first-occurrence order.
        categorical = as_arrow.to_pandas(ignore_metadata=True)["group"]
        self.assertEqual(list(categorical.cat.categories), ["b", "a", "東京"])
        self.assertEqual(categorical.astype(object).where(categorical.notna(), None).tolist(), ["b", None, "a", "b", "東京"])
        decoded = c.c_void_p()
        self.ok(self.lib.ma_table_dictionary_decode(self.context, encoded.value, group, 1, CPU, c.byref(decoded)))
        self.tables.append(decoded.value)
        round_trip, _ = self.read_stream(decoded.value)
        self.assertTrue(round_trip.equals(table, check_metadata=True))
        pd.testing.assert_frame_equal(round_trip.to_pandas(), frame)

    def test_p1_first_occurrence_factorization_matches_pandas(self):
        rng = random.Random(1)
        groups = [None if rng.random() < 0.1 else rng.choice(("東京", "b", "a", "", "café")) for _ in range(500)]
        series = pd.Series(groups, dtype=pd.ArrowDtype(pa.large_string()))
        codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
        source = pa.chunked_array(split(rng, groups), pa.large_string())
        handle = self.import_chunked(source, pa.field("group", pa.large_string()))
        actual_codes, actual_uniques, _, count = self.factorize(handle, options(FIRST, SENTINEL), chunked=True)
        self.assertEqual(actual_codes.to_pylist(), codes.tolist())
        self.assertEqual(actual_uniques.to_pylist(), list(uniques))
        self.assertEqual(count, len(uniques))

    def test_invalid_and_unsupported_requests_publish_nothing(self):
        def rejected_factorize(handle, settings, status, function="ma_column_factorize", context=None):
            before = self.memory()
            result = Result(c.c_void_p(17), None, None, -5)
            actual = getattr(self.lib, function)(context or self.context, handle,
                                                 c.byref(settings) if settings else None, CPU, c.byref(result))
            after = self.memory()
            self.assertEqual(actual, status, self.diagnostic())
            self.assertEqual((result.codes, result.num_uniques), (17, -5))
            self.assertEqual((after.owned, after.reserved, after.peak), (before.owned, before.reserved, before.peak))

        values = self.import_value(pa.array([1.0, -0.0, 0.0]))
        for field, value in (("order", 2), ("null_policy", 3), ("float_equivalence", 2), ("flags", 1)):
            settings = options()
            setattr(settings, field, value)
            with self.subTest(field=field):
                rejected_factorize(values, settings, EINVAL)
        truncated = options()
        truncated.struct_size = 8
        rejected_factorize(values, truncated, EINVAL)
        wrong_version = options()
        wrong_version.abi_version = 9
        rejected_factorize(values, wrong_version, EINVAL)
        for value in (pa.array([[1], [1]]), pa.array([{"x": 1}]), pa.array(np.array([1, 1], np.float16)),
                      pa.array([b"\x01" * 16], pa.uuid()), pa.array(["a", "a"]).dictionary_encode()):
            with self.subTest(dtype=str(value.type)):
                rejected_factorize(self.import_value(value), options(), ENOTSUP)
        interval = self.import_value(pa.array([(1, 2, 3)], pa.month_day_nano_interval()))
        rejected_factorize(interval, options(SORTED), ENOTSUP)
        self.rejected(lambda out: self.lib.ma_column_dictionary_encode(self.context, values, c.byref(options(nulls=SENTINEL)),
                                                                       CPU, out), EINVAL)
        if os.environ.get("MA_S1_ARROW_STORAGE", "cpu") != "metal":
            self.rejected(lambda out: self.lib.ma_column_dictionary_encode(self.context, values, None, GPU, out), ENOTSUP)
        self.rejected(lambda out: self.lib.ma_column_dictionary_encode(self.context, interval, None, GPU, out), ENOTSUP)
        self.rejected(lambda out: self.lib.ma_column_dictionary_decode(self.context, values, CPU, out), EINVAL)
        dictionary = self.import_value(pa.array(["a"]).dictionary_encode())
        self.rejected(lambda out: self.lib.ma_column_dictionary_encode(self.context, dictionary,
                                                                       c.byref(options(SORTED)), CPU, out), ENOTSUP)
        foreign = self.import_value(pa.array([1]), context=self.new_context())
        rejected_factorize(foreign, None, EINVAL)
        table = self.native_table(pa.table({"a": [1, 1]}))
        for columns in ([], [1], [0, 0]):
            native = (c.c_int64 * max(len(columns), 1))(*columns)
            self.rejected(lambda out: self.lib.ma_table_dictionary_encode(self.context, table, native, len(columns),
                                                                          None, CPU, out), EINVAL)
        plain = (c.c_int64 * 1)(0)
        self.rejected(lambda out: self.lib.ma_table_dictionary_decode(self.context, table, plain, 1, CPU, out), EINVAL)

    def test_outputs_outlive_inputs_and_scratch_is_charged(self):
        rng = random.Random(4)
        source = pa.array([rng.choice(("b", "a", None, "c")) for _ in range(400)])
        context = self.new_context(1 << 30)
        handle = self.import_value(source, context=context)
        before = self.memory(context)
        result = Result()
        self.ok(self.lib.ma_column_factorize(context, handle, c.byref(options(SORTED, ENCODE)), CPU, c.byref(result)),
                context)
        after = self.memory(context)
        produced = sum(self.info(column).owned_capacity_bytes
                       for column in (result.codes, result.uniques, result.representatives))
        self.assertEqual(after.owned - before.owned, produced)
        self.assertGreater(after.peak, before.total + produced)
        self.assertEqual(after.reserved, 0)
        uniques, _ = self.export_array(result.uniques)
        for column in (result.codes, result.uniques, result.representatives):
            self.lib.ma_column_release(column)
        self.drop_column(handle)
        self.drop_context(context)
        self.assertEqual(uniques.to_pylist(), ["a", "b", "c", None])


if __name__ == "__main__":
    unittest.main()
