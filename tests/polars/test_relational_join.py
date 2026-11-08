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


def stock(left, right, *, how="left", nulls_equal=False, **options):
    if "maintain_order" in inspect.signature(pl.DataFrame.join).parameters:
        options["maintain_order"] = "left"
    return left.join(right, on="id", how=how, **{_STOCK_NULLS: nulls_equal}, **options)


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

    def test_new_modes_use_key_matches_not_payload_validity(self):
        left = frame([2, 1, 2, 3, None, 5], "fact")
        right = pl.DataFrame([pl.Series("id", [1, 2, None], dtype=pl.Int64),
                              pl.Series("region", [None, 20, None], dtype=pl.Int64)])
        for nulls_equal in (False, True):
            matched = [0, 1, 2, 4] if nulls_equal else [0, 1, 2]
            for how in ("inner", "semi", "anti"):
                expected = stock(left, right, how=how, nulls_equal=nulls_equal).sort("fact")
                self.assertEqual(expected["fact"].to_list(),
                                 [i for i in range(6) if i not in matched] if how == "anti" else matched)
                if how == "inner":
                    self.assertIsNone(expected.filter(pl.col("id") == 1)["region"][0])
                for route in self.routes:
                    with self.subTest(how=how, nulls_equal=nulls_equal, route=route):
                        before = self.context.counters()["gpu_dispatches"]
                        with patch.object(pl.DataFrame, "join", side_effect=AssertionError("unexpected stock fallback")):
                            result = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                        self.assertEqual(self.context.counters()["gpu_dispatches"] > before, route == "gpu")
                        assert_frame_equal(result, expected, check_exact=True)

    def test_new_modes_sparse_sliced_chunks_and_ignored_null_duplicates(self):
        low, high = -(1 << 63), (1 << 63) - 1
        for domain in ([0, 1, 2, 3], [low, high, 0, -3333333333]):
            words = np.repeat(np.asarray(domain, dtype=np.int64), 2)
            keys = pl.from_arrow(pa.Array.from_buffers(pa.int64(), len(words),
                                                       [pa.py_buffer(b"\xaa"), pa.py_buffer(words)])).rename("id")
            payload = pl.concat([pl.Series("region", [None, 1, 2], dtype=pl.Int64),
                                 pl.Series("region", [None, 4, 5, 6, 7], dtype=pl.Int64)], rechunk=False)
            right = pl.DataFrame([keys, payload])
            left = pl.concat([frame([99, domain[2], None], "fact"),
                              frame([domain[1], 44, domain[0], domain[3]], "fact")], rechunk=False).slice(1)
            left = left.with_columns(pl.Series("fact", range(left.height), dtype=pl.Int64))
            for how in ("inner", "semi", "anti"):
                expected = stock(left, right, how=how).sort("fact")
                for route in self.routes:
                    with self.subTest(domain=domain, how=how, route=route):
                        with patch.object(pl.DataFrame, "join", side_effect=AssertionError("unexpected stock fallback")):
                            result = mp.join(left, right, "id", how=how, execution=route)
                        assert_frame_equal(result, expected, check_exact=True)

    def test_membership_ignores_right_payloads_and_suffix_collisions(self):
        left = frame([3, None, 2, 3, 8], "value").with_columns(
            pl.Series("value_right", ["a", "b", None, "d", "e"]),
            pl.Series("nested", [[1], None, [], [2, 3], [4]], dtype=pl.List(pl.Int64)),
        )
        right = frame([2, 3, None], "value").with_columns(
            pl.Series("opaque", [object(), object(), object()], dtype=pl.Object),
        )
        original_columns = pl.DataFrame.get_columns

        def columns(frame):
            if frame is right:
                raise AssertionError("membership inspected right payload columns")
            return original_columns(frame)

        for how in ("semi", "anti"):
            for nulls_equal in (False, True):
                expected = stock(left, right, how=how, nulls_equal=nulls_equal)
                for route in self.routes:
                    with self.subTest(how=how, nulls_equal=nulls_equal, route=route):
                        with patch.object(pl.DataFrame, "get_columns", columns), patch.object(
                            pl.DataFrame, "join", side_effect=AssertionError("unexpected stock fallback")
                        ):
                            result = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                        self.assertEqual(result.schema, left.schema)
                        assert_frame_equal(result, expected, check_exact=True)

    def test_new_modes_empty_sides_and_key_only_inner(self):
        for left_keys, right_keys in (([], []), ([], [1, None]), ([1, None, 1], []),
                                      ([1, None, 1], [2]), ([None], [None])):
            left = frame(left_keys, "fact")
            for right in (frame(right_keys, "region"), frame(right_keys, "region").select("id")):
                for how in ("inner", "semi", "anti"):
                    for nulls_equal in (False, True):
                        expected = stock(left, right, how=how, nulls_equal=nulls_equal).sort("fact")
                        for route in self.routes:
                            with self.subTest(left=left_keys, right=right_keys, how=how,
                                              nulls_equal=nulls_equal, route=route):
                                with patch.object(pl.DataFrame, "join", side_effect=AssertionError("unexpected stock fallback")):
                                    result = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                                assert_frame_equal(result, expected, check_exact=True)

    def test_inner_duplicate_fallback_is_left_stable_and_forced_routes_reject(self):
        left = frame([7, None, 5, 7, 11], "fact").with_columns(
            pl.lit(1).alias("__metal_arrow_left_order"),
            pl.lit(2).alias("__metal_arrow_left_order_"),
        )
        for left in (left, left.head(0)):
            for right_keys, nulls_equal in (([7, 5, 7], False), ([None, 5, None], True),
                                           ([42, 42, 7], False)):
                right = frame(right_keys, "region").with_columns(pl.lit(3).alias("__metal_arrow_left_order__"))
                for how in ("inner",):
                    expected = stock(left, right, how=how, nulls_equal=nulls_equal).sort("fact", maintain_order=True)
                    for mode in (None, "auto"):
                        with self.subTest(keys=right_keys, how=how, execution=mode):
                            result = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=mode)
                            assert_frame_equal(result, expected, check_exact=True)
                    for route in self.routes:
                        with self.subTest(keys=right_keys, how=how, execution=route):
                            with patch.object(pl.DataFrame, "join", side_effect=AssertionError("forced stock fallback")):
                                with self.assertRaises(NativeError) as error:
                                    mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                            self.assertEqual(error.exception.status, _ffi.ENOTSUP)

        # The helper name can also collide with a *generated* suffixed output,
        # even when neither input contains that full name.
        left = frame([7, 5, 7], "fact").with_columns(pl.lit(10).alias("__metal_arrow_left"))
        right = frame([7, 7], "__metal_arrow_left")
        expected = stock(left, right, how="inner", suffix="_order").sort("fact", maintain_order=True)
        for mode in (None, "auto"):
            result = mp.join(left, right, "id", how="inner", suffix="_order", execution=mode)
            assert_frame_equal(result, expected, check_exact=True)

    def test_new_modes_many_to_one_validation_uses_actual_join_kind(self):
        for left_keys in ([], [1], [0, 1, 2, None, 0, -7, 999]):
            left = frame(left_keys, "fact")
            for right_keys in ([], [None], [0, 1, 2, None], [None, None], [42, 42], [1, 1, None]):
                right = frame(right_keys, "region")
                for how in ("inner", "semi", "anti"):
                    for nulls_equal in (False, True):
                        options = dict(how=how, validate="m:1", nulls_equal=nulls_equal)
                        try:
                            expected = stock(left, right, **options).sort("fact")
                        except pl.exceptions.ComputeError as error:
                            stock_error = str(error)
                        else:
                            stock_error = None
                        for route in self.routes:
                            with self.subTest(left=left_keys, right=right_keys, route=route, **options):
                                if stock_error is None:
                                    result = mp.join(left, right, "id", execution=route, **options)
                                    assert_frame_equal(result, expected, check_exact=True)
                                else:
                                    with self.assertRaises(pl.exceptions.ComputeError) as rejected:
                                        mp.join(left, right, "id", execution=route, **options)
                                    self.assertEqual(str(rejected.exception), stock_error)

    def test_inner_mixed_payloads_suffixes_and_error_precedence(self):
        left = frame([3, 1, 3, None, 42], "fact")
        right = frame([42, None, 3], "fact").with_columns(
            pl.Series("label", ["found", "null key", None]),
            pl.Series("nested", [[1], [], None], dtype=pl.List(pl.Int64)),
        )
        expected = stock(left, right, how="inner", nulls_equal=True, suffix="_dim").sort("fact")
        for route in self.routes:
            with self.subTest(route=route):
                result = mp.join(left, right, "id", how="inner", nulls_equal=True, suffix="_dim", execution=route)
                assert_frame_equal(result, expected, check_exact=True)
        collision = left.with_columns(pl.col("fact").alias("fact_dim"))
        for build in (right, pl.concat([right, right])):
            for validate in ("m:m", "m:1"):
                try:
                    stock(collision, build, how="inner", validate=validate, suffix="_dim")
                except (pl.exceptions.DuplicateError, pl.exceptions.ComputeError) as error:
                    expected_type, expected_error = type(error), str(error)
                else:
                    self.fail("stock unexpectedly accepted a suffix collision")
                with self.assertRaises(expected_type) as rejected:
                    mp.join(collision, build, "id", how="inner", validate=validate, suffix="_dim")
                self.assertEqual(str(rejected.exception), expected_error)

    def test_new_modes_mutation_and_retained_results(self):
        left = frame([1, 2, 3, None], "fact")
        for how in ("inner", "semi", "anti"):
            for route in self.routes:
                keys = np.array([1, 2, 3], dtype=np.int64)
                values = np.array([10, 20, 30], dtype=np.int64)
                validity = bytearray([0b101])
                key = pa.Array.from_buffers(pa.int64(), 3, [pa.py_buffer(validity), pa.py_buffer(keys)])
                right = pl.DataFrame([pl.from_arrow(key).rename("id"), pl.Series("region", values, dtype=pl.Int64)])
                with self.subTest(how=how, route=route):
                    expected_first = stock(left, right, how=how).sort("fact")
                    first = mp.join(left, right, "id", how=how, execution=route)
                    keys[2], values[1], validity[0] = 99, 222, 0b110
                    expected_second = stock(left, right, how=how).sort("fact")
                    second = mp.join(left, right, "id", how=how, execution=route)
                    del right
                    _residency.clear()
                    gc.collect()
                    assert_frame_equal(first, expected_first, check_exact=True)
                    assert_frame_equal(second, expected_second, check_exact=True)

    def test_duplicate_membership_is_native_and_preserves_left_multiplicity(self):
        from metal_arrow import _polars_join as joins
        low, high = -(1 << 63), (1 << 63) - 1
        cases = [([7, None, 5, 7, 9], [7, 5, 7]),
                 ([None, 1, None, 2], [None, None]),
                 ([], [7, 7]), ([1, None], []),
                 ([1, None, 1], [42, 42]),
                 ([high, low, high, None, 0], [low, high, low, None, None]),
                 (list(range(0, 550, 3)) + [None, 511, 0], list(range(512)) * 3)]
        for left_keys, right_keys in cases:
            left = frame(left_keys, "fact").with_columns(
                pl.Series("unused", ["x"] * len(left_keys), dtype=pl.String),
                pl.Series("unused_right", [[i] for i in range(len(left_keys))], dtype=pl.List(pl.Int64)),
            )
            right = pl.DataFrame([pl.Series("id", right_keys, dtype=pl.Int64),
                                  pl.Series("unused", [object() for _ in right_keys], dtype=pl.Object)])
            for nulls_equal in (False, True):
                for how in ("semi", "anti"):
                    expected = stock(left, right, how=how, nulls_equal=nulls_equal)
                    for route in self.routes:
                        with self.subTest(left=left_keys[:8], right=right_keys[:8], how=how,
                                          nulls_equal=nulls_equal, route=route):
                            before = self.context.counters()["gpu_dispatches"]
                            with patch.object(joins, "_lookup", side_effect=AssertionError("unique lookup used")), \
                                    patch.object(pl.DataFrame, "join", side_effect=AssertionError("stock fallback used")):
                                result = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                            assert_frame_equal(result, expected, check_exact=True)
                            if left.height and any(key is not None for key in right_keys):
                                self.assertEqual(self.context.counters()["gpu_dispatches"] > before, route == "gpu")

    def test_membership_boolean_mask_chunks_slices_and_null_policy(self):
        from metal_arrow import _polars_join as joins
        low, high = -(1 << 63), (1 << 63) - 1
        probe = pl.concat([pl.Series("id", [99, low, None, 7], dtype=pl.Int64),
                           pl.Series("id", [8, 7, high, None, 0, 9], dtype=pl.Int64)], rechunk=False).slice(1)
        build = pl.concat([pl.Series("id", [99, high, 7, high], dtype=pl.Int64),
                           pl.Series("id", [None, 7, None, low], dtype=pl.Int64)], rechunk=False).slice(1)
        for nulls_equal in (False, True):
            admitted = {value for value in build if value is not None or nulls_equal}
            expected = [value in admitted for value in probe]
            for route in self.routes:
                with self.subTest(nulls_equal=nulls_equal, route=route):
                    result = joins._membership(probe, build, nulls_equal, route)
                    self.assertEqual(result.dtype, pl.Boolean)
                    self.assertEqual(result.null_count(), 0)
                    self.assertEqual(result.to_list(), expected)
        native = self.context.lib.ma_chunked_membership_i64_with_options
        import ctypes as c
        self.assertEqual(native.argtypes, [c.c_void_p, c.c_void_p, c.c_void_p,
                                          c.POINTER(_ffi.LeftJoinOptions), c.c_int, c.POINTER(c.c_void_p)])
        self.assertIs(native.restype, c.c_int)

    def test_duplicate_membership_refreshes_values_validity_and_retains_output(self):
        left = frame([1, 2, 3, 4, None, 1], "fact")
        for how in ("semi", "anti"):
            for nulls_equal in (False, True):
                for route in self.routes:
                    words = np.array([1, 1, 2, 3, 4], dtype=np.int64)
                    validity = bytearray([0b01111])
                    array = pa.Array.from_buffers(pa.int64(), 5, [pa.py_buffer(validity), pa.py_buffer(words)])
                    right = pl.from_arrow(array).rename("id").to_frame()
                    with self.subTest(how=how, nulls_equal=nulls_equal, route=route):
                        self.assertEqual(right["id"].to_list(), [1, 1, 2, 3, None])
                        first_expected = stock(left, right, how=how, nulls_equal=nulls_equal)
                        first = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                        words[:2], validity[0] = 9, 0b11011
                        self.assertEqual(right["id"].to_list(), [9, 9, None, 3, 4])
                        second_expected = stock(left, right, how=how, nulls_equal=nulls_equal)
                        # Values 2 and 4 are unchanged; moving the sole null
                        # changes their membership independently of edited 1s.
                        self.assertEqual(1 in first_expected["fact"], how == "semi")
                        self.assertEqual(1 in second_expected["fact"], how == "anti")
                        self.assertEqual(3 in first_expected["fact"], how == "anti")
                        self.assertEqual(3 in second_expected["fact"], how == "semi")
                        second = mp.join(left, right, "id", how=how, nulls_equal=nulls_equal, execution=route)
                        del right, array
                        _residency.clear()
                        gc.collect()
                        assert_frame_equal(first, first_expected, check_exact=True)
                        assert_frame_equal(second, second_expected, check_exact=True)

    def test_missing_membership_export_is_explicit_and_other_join_modes_still_work(self):
        from metal_arrow import _polars_join as joins
        library = self.context.lib

        class OlderLibrary:
            def __getattr__(self, name):
                if name == "ma_chunked_membership_i64_with_options":
                    raise AttributeError(name)
                return getattr(library, name)

        left, right = frame([2, 1, 2], "fact"), frame([1, 2], "region")
        expected = {how: stock(left, right, how=how).sort("fact") for how in ("left", "inner")}
        with patch.object(self.context, "lib", OlderLibrary()):
            for how in ("semi", "anti"):
                for route in (None, "auto", *self.routes):
                    with self.subTest(how=how, route=route):
                        with patch.object(joins, "_lookup", side_effect=AssertionError("silent legacy lookup")), \
                                patch.object(pl.DataFrame, "join", side_effect=AssertionError("silent stock fallback")):
                            with self.assertRaises(NativeError) as error:
                                mp.join(left, right, "id", how=how, execution=route)
                        self.assertEqual(error.exception.status, _ffi.ENOTSUP)
                        self.assertIn("ma_chunked_membership_i64_with_options", str(error.exception))
            for how in ("left", "inner"):
                for route in self.routes:
                    with self.subTest(how=how, route=route):
                        result = mp.join(left, right, "id", how=how, execution=route)
                        assert_frame_equal(result, expected[how], check_exact=True)

    def test_membership_output_is_released_on_post_publication_interruption(self):
        import ctypes as c
        from metal_arrow import _polars_join as joins
        native = self.context.lib.ma_chunked_membership_i64_with_options
        left, right = frame([1, 2, None, 1], "fact"), frame([1, 1], "region")
        expected = stock(left, right, how="semi")

        def interrupted(*arguments):
            status = native(*arguments)
            self.assertEqual(status, _ffi.OK)
            published.append(c.cast(arguments[-1], c.POINTER(c.c_void_p)).contents.value)
            release_offsets.append(len(releases.call_args_list))
            # Model interruption after ctypes has published the actual native
            # out-slot. This is a cleanup test, not a real signal timing claim.
            raise KeyboardInterrupt

        for route in self.routes:
            with self.subTest(route=route):
                published, release_offsets = [], []
                with patch.object(joins, "_native", return_value=interrupted), \
                        patch.object(self.context, "release", wraps=self.context.release) as releases:
                    with self.assertRaises(KeyboardInterrupt):
                        mp.join(left, right, "id", how="semi", execution=route)
                cleanup = releases.call_args_list[release_offsets[0]:]
                columns = [call.args[1] for call in cleanup if call.args[0] == "column"]
                self.assertEqual(columns, published)
                self.assertEqual(len(published), 1)
                self.assertTrue(published[0])
                inputs = [call.args[1] for call in cleanup if call.args[0] == "chunked"]
                self.assertEqual(len(inputs), 2)
                self.assertTrue(all(inputs))
                assert_frame_equal(mp.join(left, right, "id", how="semi", execution=route), expected, check_exact=True)

    def test_membership_stream_bypasses_python_chunk_imports_and_counts_copies(self):
        import ctypes as c
        from metal_arrow import _polars_join as joins
        native = self.context.lib.ma_chunked_import_stream_with_copy_count
        left = pl.concat([frame([99, 1, None], "fact"), frame([2, 1, 3], "fact")], rechunk=False).slice(1)
        right = pl.concat([frame([99, 1, None], "region"), frame([1, 3, None], "region")], rechunk=False).slice(1)
        self.assertGreater(left["id"].n_chunks(), 1)
        for route in (None, "auto", *self.routes):
            for how in ("semi", "anti"):
                expected = stock(left, right, how=how, nulls_equal=True)
                copied = []

                def counted(*args):
                    status = native(*args)
                    if status == _ffi.OK:
                        copied.append(c.cast(args[-1], c.POINTER(c.c_uint64)).contents.value)
                    return status

                before = dict(_residency.stats)
                with self.subTest(route=route, how=how), \
                        patch.object(self.context.lib, "ma_chunked_import_stream_with_copy_count", side_effect=counted), \
                        patch.object(self.context, "import_chunked", side_effect=AssertionError("Python chunk import")), \
                        patch.object(joins.pa, "chunked_array", side_effect=AssertionError("PyArrow key conversion")):
                    result = mp.join(left, right, "id", how=how, nulls_equal=True, execution=route)
                assert_frame_equal(result, expected, check_exact=True)
                self.assertEqual(len(copied), 2)
                self.assertTrue(all(copied))
                self.assertEqual(_residency.stats["imported_bytes"] - before["imported_bytes"], sum(copied))
                self.assertEqual(_residency.stats["unregistered_imports"] - before["unregistered_imports"], 2)
        self.assertEqual(native.argtypes, [c.c_void_p, c.POINTER(_ffi.ArrowArrayStream),
                                          c.POINTER(_ffi.ArrowImportOptions), c.POINTER(c.c_void_p),
                                          c.POINTER(c.c_uint64)])

    def test_membership_stream_optional_export_and_protocol_fallback(self):
        from contextlib import ExitStack
        from metal_arrow import _polars_join as joins
        library = self.context.lib

        class OlderLibrary:
            def __getattr__(self, name):
                if name == "ma_chunked_import_stream_with_copy_count":
                    raise AttributeError(name)
                return getattr(library, name)

        left, right = frame([1, None, 2, 1], "fact"), frame([1, None, 1], "region")
        for route in (None, "auto", *self.routes):
            expected = stock(left, right, how="semi", nulls_equal=True)
            with self.subTest(route=route), patch.object(self.context, "lib", OlderLibrary()), \
                    patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as imported:
                result = mp.join(left, right, "id", how="semi", nulls_equal=True, execution=route)
            assert_frame_equal(result, expected, check_exact=True)
            self.assertEqual(imported.call_count, 2)

        class ProtocolLess:
            def __iter__(self):
                return iter([pa.array([1, None], pa.int64()), pa.array([3], pa.int64())])

        with self.context.lock, ExitStack() as resources, \
                patch.object(self.context, "import_chunked", wraps=self.context.import_chunked) as imported:
            handle = joins._acquire_key_stream(self.context, resources, ProtocolLess())
            self.assertEqual(self.context.export_chunked(handle).to_pylist(), [1, None, 3])
            self.assertEqual(imported.call_count, 1)

    def test_membership_stream_releases_first_and_second_published_inputs_on_interrupt(self):
        import ctypes as c
        from metal_arrow import _polars_join as joins
        native = self.context.lib.ma_chunked_import_stream_with_copy_count
        left, right = frame([1, 2, None, 1], "fact"), frame([1, 1, None], "region")
        expected = stock(left, right, how="semi")
        for stop_after in (1, 2):
            for route in self.routes:
                published = []

                def interrupted(*args):
                    status = native(*args)
                    self.assertEqual(status, _ffi.OK)
                    published.append(c.cast(args[-2], c.POINTER(c.c_void_p)).contents.value)
                    if len(published) == stop_after:
                        raise KeyboardInterrupt
                    return status

                with self.subTest(stop_after=stop_after, route=route), \
                        patch.object(self.context.lib, "ma_chunked_import_stream_with_copy_count", side_effect=interrupted), \
                        patch.object(self.context, "release", wraps=self.context.release) as releases, \
                        patch.object(joins, "_native", return_value=lambda *args: self.fail("membership dispatched")):
                    with self.assertRaises(KeyboardInterrupt):
                        mp.join(left, right, "id", how="semi", execution=route)
                actual = [call.args[1] for call in releases.call_args_list
                          if call.args[0] == "chunked" and call.args[1]]
                self.assertEqual(actual, list(reversed(published)))
                self.assertEqual(len(published), stop_after)
                assert_frame_equal(mp.join(left, right, "id", how="semi", execution=route), expected, check_exact=True)

    def test_membership_stream_error_and_accounting_failure_release_inputs(self):
        import ctypes as c
        from metal_arrow import _polars_join as joins
        native = self.context.lib.ma_chunked_import_stream_with_copy_count
        left, right = frame([1, 2, None], "fact"), frame([1, 1], "region")
        published = []
        calls = []

        def fail_second(*args):
            calls.append(1)
            if len(calls) == 2:
                return _ffi.EINVAL
            status = native(*args)
            self.assertEqual(status, _ffi.OK)
            published.append(c.cast(args[-2], c.POINTER(c.c_void_p)).contents.value)
            return status

        with patch.object(self.context.lib, "ma_chunked_import_stream_with_copy_count", side_effect=fail_second), \
                patch.object(self.context, "release", wraps=self.context.release) as releases, \
                patch.object(joins, "_native", return_value=lambda *args: self.fail("membership dispatched")):
            with self.assertRaises(NativeError) as error:
                mp.join(left, right, "id", how="semi", execution="cpu")
        self.assertEqual(error.exception.status, _ffi.EINVAL)
        self.assertEqual([call.args[1] for call in releases.call_args_list
                          if call.args[0] == "chunked" and call.args[1]], published)
        with patch.object(_residency, "record_import", side_effect=KeyboardInterrupt), \
                patch.object(self.context, "release", wraps=self.context.release) as releases:
            with self.assertRaises(KeyboardInterrupt):
                mp.join(left, right, "id", how="semi", execution="cpu")
        self.assertEqual(sum(call.args[0] == "chunked" and bool(call.args[1])
                             for call in releases.call_args_list), 1)
        assert_frame_equal(mp.join(left, right, "id", how="semi", execution="cpu"),
                           stock(left, right, how="semi"), check_exact=True)

    def test_membership_stream_capsule_owns_release_on_success_and_failure(self):
        import ctypes as c
        from contextlib import ExitStack
        from metal_arrow import _polars_join as joins
        native = self.context.lib.ma_chunked_import_stream_with_copy_count
        column = pl.Series("id", [1, None, 1], dtype=pl.Int64)
        release_type = c.CFUNCTYPE(None, c.POINTER(_ffi.ArrowArrayStream))
        for fail in (False, True):
            released, callbacks = [], []

            class Producer:
                def __arrow_c_stream__(self, requested_schema):
                    self_requested.append(requested_schema)
                    capsule = column.__arrow_c_stream__(requested_schema)
                    stream = c.cast(joins._capsule_pointer(capsule, joins._STREAM_CAPSULE),
                                    c.POINTER(_ffi.ArrowArrayStream))
                    original = release_type(stream.contents.release)

                    @release_type
                    def release(pointer):
                        released.append(1)
                        original(pointer)

                    callbacks.append(release)
                    stream.contents.release = c.cast(release, c.c_void_p).value
                    return capsule

            def import_stream(*args):
                self.assertEqual(released, [])
                self.assertTrue(args[1].contents.release)
                return _ffi.EINVAL if fail else native(*args)

            self_requested = []
            with self.subTest(fail=fail), self.context.lock, ExitStack() as resources, \
                    patch.object(self.context.lib, "ma_chunked_import_stream_with_copy_count", side_effect=import_stream):
                if fail:
                    try:
                        joins._acquire_key_stream(self.context, resources, Producer())
                    except NativeError as error:
                        retained_error = error
                    else:
                        self.fail("stream import unexpectedly succeeded")
                    self.assertIsNotNone(retained_error.__traceback__)
                else:
                    handle = joins._acquire_key_stream(self.context, resources, Producer())
                    self.assertEqual(self.context.export_chunked(handle).to_pylist(), [1, None, 1])
                self.assertEqual(released, [1])
                self.assertEqual(self_requested, [None])

    def test_membership_stream_retains_native_exports_and_handles_empty_chunks(self):
        from contextlib import ExitStack
        from metal_arrow import _polars_join as joins
        for chunks in (([],), ([1, None], [], [3, 1])):
            arrow = pa.chunked_array([pa.array(chunk, pa.int64()) for chunk in chunks])
            original, _ = self.context.import_chunked(arrow)
            try:
                exported = self.context.export_chunked(original)
                column = pl.from_arrow(exported, rechunk=False).rename("id")
            finally:
                self.context.release("chunked", original)
            before = _residency.stats["imported_bytes"]
            with self.subTest(chunks=chunks), self.context.lock, ExitStack() as resources:
                retained = joins._acquire_key_stream(self.context, resources, column)
                self.assertEqual(_residency.stats["imported_bytes"], before)
                del exported, column
                gc.collect()
                self.assertTrue(self.context.export_chunked(retained).equals(arrow))


if __name__ == "__main__":
    unittest.main()
