"""Differential tests for the explicit Polars unique-dimension join."""
import gc
from importlib.util import find_spec
import inspect
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    import metal_arrow.polars as mp
    from metal_arrow import NativeError, _ffi, _residency
    from metal_arrow._context import get_context

    _STOCK_NULLS = "nulls_equal" if "nulls_equal" in inspect.signature(pl.DataFrame.join).parameters else "join_nulls"


def stock(left, right, *, nulls_equal=False, **options):
    return left.join(right, on="id", how="left", **{_STOCK_NULLS: nulls_equal}, **options)


def frame(keys, payload_name):
    return pl.DataFrame([pl.Series("id", keys, dtype=pl.Int64),
                         pl.Series(payload_name, range(len(keys)), dtype=pl.Int64)])


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class PolarsRelationalJoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        cls.routes = ["cpu"] + (["gpu"] if cls.context.metal else [])

    def tearDown(self):
        _residency.clear()

    def test_sliced_independent_chunks_null_policy_and_native_dispatch(self):
        def chunks(name, first, second):
            return pl.concat([pl.Series(name, first, dtype=pl.Int64),
                              pl.Series(name, second, dtype=pl.Int64)], rechunk=False)

        low, high = -(1 << 63), (1 << 63) - 1
        left = pl.DataFrame([chunks("id", [99, high, None], [-5, low, high, 2]),
                             chunks("fact", [90, None, 2, 3, 4], [5, 6])]).slice(1)
        right = pl.DataFrame([chunks("id", [88, low], [2, None, high]),
                              chunks("region", [77, None, 10, 42], [0])]).slice(1)
        for nulls_equal in (False, True):
            expected = stock(left, right, nulls_equal=nulls_equal)
            self.assertEqual(expected["region"].to_list(), [0, 42 if nulls_equal else None, None, None, 0, 10])
            for route in self.routes:
                with self.subTest(route=route, nulls_equal=nulls_equal):
                    before = self.context.counters()["gpu_dispatches"]
                    with patch.object(pl.DataFrame, "join", side_effect=AssertionError("unexpected stock fallback")):
                        result = mp.join(left, right, "id", nulls_equal=nulls_equal, execution=route)
                    after = self.context.counters()["gpu_dispatches"]
                    self.assertEqual(after > before, route == "gpu")
                    assert_frame_equal(result, expected, check_exact=True)

    def test_repeated_ignored_nulls_in_dense_and_sparse_dimensions(self):
        low, high = -(1 << 63), (1 << 63) - 1
        for keys in ([0, 1, 2, 3], [low, high, 0, -3333333333]):
            # Valid keys occupy alternating rows. Null slots carry bit patterns
            # that would duplicate valid keys if the lookup included those words.
            words = np.repeat(np.asarray(keys, dtype=np.int64), 2)
            key = pa.Array.from_buffers(pa.int64(), len(words), [pa.py_buffer(b"\xaa"), pa.py_buffer(words)])
            right = pl.DataFrame([pl.from_arrow(key).rename("id"), pl.Series("region", range(8), dtype=pl.Int64)])
            left = frame([keys[2], None, keys[1], 44, keys[0], keys[3]], "fact")
            expected = stock(left, right)
            self.assertEqual(expected["region"].to_list(), [5, None, 3, None, 1, 7])
            for route in self.routes:
                with self.subTest(keys=keys, route=route):
                    with patch.object(pl.DataFrame, "join", side_effect=AssertionError("unexpected stock fallback")):
                        result = mp.join(left, right, "id", execution=route)
                    assert_frame_equal(result, expected, check_exact=True)

    def test_duplicate_dimension_preserves_multiplicity_or_rejects_forced_route(self):
        left = frame([7, None, 5, 7], "fact")
        for keys, nulls_equal in (([7, 5, 7], False), ([7, None, -(1 << 63), None, 7], False),
                                 ([None, 5, None], True)):
            right = frame(keys, "region")
            expected = stock(left, right, nulls_equal=nulls_equal)
            self.assertGreater(expected.height, left.height)
            for mode in (None, "auto"):
                with self.subTest(keys=keys, execution=mode):
                    result = mp.join(left, right, "id", nulls_equal=nulls_equal, execution=mode)
                    assert_frame_equal(result, expected, check_exact=True)
            for route in self.routes:
                with self.subTest(keys=keys, execution=route):
                    with self.assertRaises(NativeError) as error:
                        mp.join(left, right, "id", nulls_equal=nulls_equal, execution=route)
                    self.assertEqual(error.exception.status, _ffi.ENOTSUP)

    def test_many_to_one_validation_matches_installed_polars_even_for_empty_probe(self):
        # Older stock Polars rejects even one null build key under null-unequal m:1.
        # Non-null build duplicates must be validated even if nobody probes those keys.
        for left_keys in ([], [1, None, 1]):
            left = frame(left_keys, "fact")
            for right_keys in ([], [2, 1], [1, None], [None, 2, None], [42, 42],
                               [-(1 << 63), None, (1 << 63) - 1, None, -(1 << 63)]):
                right = frame(right_keys, "region")
                for nulls_equal in (False, True):
                    options = dict(validate="m:1", nulls_equal=nulls_equal)
                    try:
                        expected = stock(left, right, **options)
                    except pl.exceptions.ComputeError as error:
                        stock_error = str(error)
                    else:
                        stock_error = None
                    for route in self.routes:
                        with self.subTest(left=left_keys, right=right_keys, nulls_equal=nulls_equal, route=route):
                            if stock_error is None:
                                result = mp.join(left, right, "id", execution=route, **options)
                                assert_frame_equal(result, expected, check_exact=True)
                            else:
                                with self.assertRaises(pl.exceptions.ComputeError) as rejected:
                                    mp.join(left, right, "id", execution=route, **options)
                                self.assertEqual(str(rejected.exception), stock_error)

    def test_indexer_multiple_payloads_suffixes_and_key_only_dimension(self):
        left = frame([3, -8, 3, None, 42], "value")
        right = frame([42, None, 3], "value").with_columns(
            pl.Series("label", ["found", "null key", None]))
        for dimension in (right, right.select("id")):
            expected = stock(left, dimension, suffix="_dim")
            for route in self.routes:
                with self.subTest(columns=dimension.columns, route=route):
                    result = mp.join(left, dimension, "id", execution=route, suffix="_dim")
                    assert_frame_equal(result, expected, check_exact=True)
        collision = left.with_columns(pl.col("value").alias("value_dim"))
        with self.assertRaises(pl.exceptions.DuplicateError):
            stock(collision, right, suffix="_dim")
        with self.assertRaises(pl.exceptions.DuplicateError):
            mp.join(collision, right, "id", suffix="_dim")

    def test_mutating_dimension_refreshes_keys_values_and_validity(self):
        def mutable_column(name, words, valid):
            array = pa.Array.from_buffers(pa.int64(), len(words), [pa.py_buffer(valid), pa.py_buffer(words)])
            return pl.from_arrow(array).rename(name)

        left = frame([1, 2, 3, None], "fact")
        for route in self.routes:
            keys = np.array([1, 99, 3], dtype=np.int64)
            values = np.array([10, 20, 30], dtype=np.int64)
            key_valid, value_valid = bytearray([0b101]), bytearray([0b101])
            right = pl.DataFrame([mutable_column("id", keys, key_valid),
                                  mutable_column("region", values, value_valid)])
            with self.subTest(route=route):
                first = mp.join(left, right, "id", execution=route)
                self.assertEqual(first["region"].to_list(), [10, None, 30, None])

                keys[1] = 2
                values[1:] = [222, 444]
                key_valid[0] = value_valid[0] = 0b110
                self.assertEqual(right["id"].to_list(), [None, 2, 3])
                second = mp.join(left, right, "id", execution=route)
                assert_frame_equal(second, stock(left, right), check_exact=True)
                del right
                _residency.clear()
                gc.collect()
                self.assertEqual(first["region"].to_list(), [10, None, 30, None])
                self.assertEqual(second["region"].to_list(), [None, 222, 444, None])


if __name__ == "__main__":
    unittest.main()
