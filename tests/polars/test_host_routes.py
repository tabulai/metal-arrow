"""The Polars adapter's fused host routes (ADR 0022) against Polars itself.

    PYTHONPATH=python python3 -B -m unittest discover -s tests/polars -v
"""
from contextlib import contextmanager
import gc
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

if importlib.util.find_spec("polars") is not None:
    import polars as pl
    from polars.testing import assert_frame_equal, assert_series_equal

    import metal_arrow as ma
    import metal_arrow.polars as mp
    from metal_arrow import _ffi, _host
    from metal_arrow._context import Context, get_context

INTEGERS = ("Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64")
METHODS = ("average", "min", "max", "dense", "ordinal")


@unittest.skipUnless(importlib.util.find_spec("polars"), "optional Polars dependency is not installed")
class HostRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        if not _host.available(cls.context):
            raise unittest.SkipTest("the native library has no host routes")
        cls.rng = np.random.default_rng(20261124)

    def frame(self, rows, key="Int64"):
        rng = self.rng
        return pl.DataFrame({
            "k": pl.Series(rng.integers(0, 100, rows), dtype=getattr(pl, key)),
            "a": rng.integers(-1000, 1000, rows),
            "b": rng.integers(-1000, 1000, rows),
            "f": rng.random(rows),
            "small": rng.integers(0, 200, rows).astype(np.uint8),
        })

    def imports(self):
        """Counts the snapshots the adapter takes: a host route takes none."""
        return patch.object(self.context, "import_chunked", wraps=self.context.import_chunked)

    def test_count_and_filter_match_polars_without_a_snapshot(self):
        for rows in (0, 1, 63, 64, 4097, 150_001):
            for key in INTEGERS:
                frame = self.frame(rows, key)
                for op, compare in (("==", "eq"), ("!=", "ne"), ("<", "lt"), ("<=", "le"), (">", "gt"), (">=", "ge")):
                    predicate = getattr(pl.col("k"), compare)(37)
                    expected = frame.filter(predicate)
                    for route in ("cpu", "auto"):
                        with self.subTest(rows=rows, key=key, op=op, route=route), self.imports() as imports:
                            self.assertEqual(mp.count_where(frame, "k", op, 37, execution=route), expected.height)
                            self.assertEqual(mp.count_where(frame["k"], None, op, 37, execution=route),
                                             expected.height)
                            assert_frame_equal(mp.filter_where(frame, "k", op, 37, execution=route), expected,
                                               check_exact=True)
                            assert_series_equal(mp.filter_where(frame["k"], None, op, 37, execution=route),
                                                expected["k"], check_exact=True)
                            self.assertEqual(imports.call_count, 0)

    def test_null_keys_are_dropped_and_other_nulls_fall_back(self):
        key = pl.Series("k", [5, None, 7, 1, None, 9] * 3000, dtype=pl.Int64)
        frame = pl.DataFrame({"k": key, "v": np.arange(len(key))})
        expected = frame.filter(pl.col("k") > 4)
        with self.imports() as imports:
            self.assertEqual(mp.count_where(key, None, ">", 4, execution="cpu"), 9000)
            assert_frame_equal(mp.filter_where(frame, "k", ">", 4, execution="cpu"), expected, check_exact=True)
            self.assertEqual(imports.call_count, 0)
        # A payload column with nulls is not a host route's to read: the snapshot route runs.
        holes = frame.with_columns(pl.when(pl.col("v") % 5 == 0).then(None).otherwise(pl.col("v")).alias("v"))
        with self.imports() as imports:
            assert_frame_equal(mp.filter_where(holes, "k", ">", 4, execution="cpu"), holes.filter(pl.col("k") > 4),
                               check_exact=True)
            self.assertGreater(imports.call_count, 0)

    def test_filter_preserves_all_columns_of_a_wide_frame(self):
        frame = pl.DataFrame({f"c{index}": [index, index + 1, index + 2] for index in range(4097)})
        expected = frame.filter(pl.col("c0") > 0)
        assert_frame_equal(mp.filter_where(frame, "c0", ">", 0, execution="cpu"), expected, check_exact=True)

    def test_several_chunks(self):
        key = pl.concat([pl.Series("k", np.arange(5000)), pl.Series("k", np.arange(5000))], rechunk=False)
        self.assertEqual(key.n_chunks(), 2)
        with self.imports() as imports:
            self.assertEqual(mp.count_where(key, None, "<", 10, execution="cpu"), 20)
            self.assertEqual(imports.call_count, 0)
        assert_series_equal(mp.filter_where(key, None, "<", 10, execution="cpu"), key.filter(key < 10),
                            check_exact=True)
        assert_series_equal(mp.cum_sum(key), key.cum_sum(), check_exact=True)
        for method in METHODS:
            assert_series_equal(mp.rank(key, method), key.rank(method), check_exact=True)

    def test_the_gpu_route_still_snapshots(self):
        if not self.context.metal:
            self.skipTest("requires a Metal context")
        frame = self.frame(70_000)
        before = self.context.counters()["gpu_dispatches"]
        with self.imports() as imports:
            self.assertEqual(mp.count_where(frame, "k", ">=", 37, execution="gpu"),
                             frame.filter(pl.col("k") >= 37).height)
            self.assertEqual(imports.call_count, 1)
        self.assertGreater(self.context.counters()["gpu_dispatches"], before)

    def test_select_matches_polars_without_a_snapshot(self):
        for rows in (0, 1, 4095, 4096, 200_003):
            frame = self.frame(rows)
            cases = {
                "ints": (ma.if_else(ma.col("k") >= 37, ma.col("a"), ma.col("b")),
                         pl.when(pl.col("k") >= 37).then(pl.col("a")).otherwise(pl.col("b"))),
                "flipped": (ma.if_else(37 > ma.col("k"), ma.col("f"), ma.col("f")),
                            pl.when(pl.col("k") < 37).then(pl.col("f")).otherwise(pl.col("f"))),
                "bytes": (ma.if_else(ma.col("k") == 37, ma.col("small"), ma.col("small")), pl.col("small")),
            }
            expected = frame.select([polars.alias(name) for name, (_, polars) in cases.items()])
            for route in ("cpu", "auto"):
                with self.subTest(rows=rows, route=route), self.imports() as imports:
                    got = mp.project(frame, {name: native for name, (native, _) in cases.items()}, execution=route)
                    assert_frame_equal(got, expected, check_exact=True)
                    self.assertEqual(imports.call_count, 0)

    def test_other_expressions_take_the_expression_route(self):
        frame = self.frame(1000)
        arithmetic = mp.project(frame, total=ma.col("a") + ma.col("b"), execution="cpu")
        assert_series_equal(arithmetic["total"], (frame["a"] + frame["b"]).alias("total"), check_exact=True)
        mixed = mp.project(frame, out=ma.if_else(ma.col("k") >= 37, ma.col("a"), ma.col("b")),
                           total=ma.col("a") + ma.col("b"), execution="cpu")
        assert_frame_equal(mixed, frame.select(
            pl.when(pl.col("k") >= 37).then(pl.col("a")).otherwise(pl.col("b")).alias("out"),
            (pl.col("a") + pl.col("b")).alias("total")), check_exact=True)

    def test_select_keeps_the_projection_unsigned_key_type_rules(self):
        frame = pl.DataFrame({"k": pl.Series([0, 2**63, 2**64 - 1], dtype=pl.UInt64),
                              "a": [1, 2, 3], "b": [4, 5, 6]})
        message = "mixed signed and uint64 operands require an explicit cast"
        for key_limit in (1, 2**63):
            expr = ma.if_else(ma.col("k") >= key_limit, ma.col("a"), ma.col("b"))
            for route in ("cpu", "auto"):
                with self.subTest(key_limit=key_limit, route=route), self.assertRaisesRegex(ma.NativeError, message):
                    mp.project(frame, out=expr, execution=route)

    def test_cum_sum_matches_polars(self):
        for dtype in ("Int32", "Int64", "UInt32", "UInt64"):
            info = np.iinfo(dtype.lower())
            for rows in (0, 1, 2, 262_143, 262_145, 1_300_003):
                # Values from the whole range, so the sums wrap as they do in Polars.
                values = self.rng.integers(info.min, info.max, rows, dtype=dtype.lower(), endpoint=True)
                series = pl.Series("v", values)
                with self.subTest(dtype=dtype, rows=rows):
                    result = mp.cum_sum(series)
                    assert_series_equal(result, series.cum_sum(), check_exact=True)
                    assert_series_equal(series.ma.cum_sum(), result, check_exact=True)

    def test_cum_sum_refuses_what_it_cannot_do(self):
        with self.assertRaisesRegex(TypeError, "nulls"):
            mp.cum_sum(pl.Series([1, None, 3]))
        for unsupported in (pl.Series([1.5, 2.5]), pl.Series([1, 2], dtype=pl.Int16), pl.Series(["a"])):
            with self.assertRaisesRegex(TypeError, "unsupported dtype"):
                mp.cum_sum(unsupported)
        with self.assertRaises(TypeError):
            mp.cum_sum([1, 2, 3])
        with self.assertRaises(ma.NativeError) as raised:
            mp.cum_sum(pl.Series([1, 2, 3]), execution="gpu")
        self.assertEqual(raised.exception.status, _ffi.ENOTSUP)

    def ranks(self, values, routes):
        series = pl.Series("v", values)
        for method in METHODS:
            expected = series.rank(method)
            for route in routes:
                with self.subTest(method=method, route=route, rows=len(series), dtype=series.dtype):
                    assert_series_equal(mp.rank(series, method, execution=route), expected, check_exact=True)

    def test_rank_matches_polars(self):
        routes = (None, "cpu", "auto") + (("gpu",) if self.context.metal else ())
        rng = self.rng
        for dtype in INTEGERS:
            info = np.iinfo(dtype.lower())
            self.ranks(np.array([], dtype=dtype.lower()), routes)
            self.ranks(np.array([info.max, info.min, 0, info.max, info.min], dtype=dtype.lower()), routes)
            for rows in (1, 2, 1000, 70_001):
                for span in (1, 50, 70_000, 2**33, 2**62):
                    low = max(info.min, -(span // 2))
                    high = min(info.max, low + span)
                    wide = np.int64 if dtype != "UInt64" else np.uint64
                    self.ranks(rng.integers(low, high, rows, dtype=wide, endpoint=True).astype(dtype.lower()), routes)
        self.assertEqual(pl.Series("v", [3, 1, 2]).ma.rank("ordinal").to_list(), [3, 1, 2])

    def test_rank_orders_keys_whose_top_halves_tie(self):
        routes = (None,) + (("gpu",) if self.context.metal else ())
        rng = self.rng
        for rows in (70_001, 600_011):
            high = rng.integers(0, 2**31, rows, dtype=np.int64) << 32
            distinct = high | rng.integers(0, 2**32, rows, dtype=np.int64)
            self.ranks(distinct, routes)
            hidden = distinct.copy()
            hidden[rows // 3 + 1] = hidden[rows // 3] ^ 5  # one pair of rows shares its top half
            hidden[-1] = hidden[rows // 3]                 # and one key occurs twice
            self.ranks(hidden, routes)
            self.ranks((rng.integers(0, 4, rows, dtype=np.int64) << 40) | rng.integers(0, 2**32, rows), routes)
            self.ranks(np.repeat(high[: rows // 4 + 1], 4)[:rows], routes)
            self.ranks(np.sort(distinct), routes)
            self.ranks(np.sort(distinct)[::-1].copy(), routes)

    def test_rank_of_dense_ids_and_repeated_keys(self):
        routes = (None, "cpu") + (("gpu",) if self.context.metal else ())
        rng = self.rng
        ids = rng.permutation(300_000)
        self.ranks(ids.astype(np.int64), routes)
        self.ranks((ids * 3).astype(np.int32), routes)
        self.ranks((ids // 7 + 1_000_000).astype(np.uint32), routes)  # every key seven times
        self.ranks(rng.integers(0, 2**24, 300_000, dtype=np.int64), routes)  # some keys repeat
        skewed = rng.integers(0, 2**40, 300_000, dtype=np.int64)
        skewed[5] = 2**62  # nearly every key in one of the host sort's buckets
        self.ranks(skewed, routes)

    def test_rank_refuses_what_it_cannot_do(self):
        with self.assertRaisesRegex(TypeError, "nulls"):
            mp.rank(pl.Series([1, None, 3]))
        with self.assertRaisesRegex(TypeError, "unsupported dtype"):
            mp.rank(pl.Series([1.5, 2.5]))
        with self.assertRaisesRegex(ValueError, "method"):
            mp.rank(pl.Series([1, 2]), "random")
        with self.assertRaises(TypeError):
            mp.rank([1, 2, 3])

    def test_host_operations_complete_on_a_retained_context_after_close(self):
        frame = pl.DataFrame({"k": [1, 3, 2], "a": [4, 5, 6], "b": [7, 8, 9]})
        values = frame["k"]
        conditional = ma.if_else(ma.col("k") > 1, ma.col("a"), ma.col("b"))
        cases = {
            "count": (lambda: mp.count_where(frame, "k", ">", 1, execution="cpu"), 2),
            "filter": (lambda: mp.filter_where(frame, "k", ">", 1, execution="cpu"), frame.slice(1)),
            "project": (lambda: mp.project(frame, out=conditional, execution="cpu"),
                        pl.DataFrame({"out": [7, 5, 6]})),
            "cum_sum": (lambda: mp.cum_sum(values), values.cum_sum()),
            "rank": (lambda: mp.rank(values), values.rank()),
        }
        for name, (call, expected) in cases.items():
            with self.subTest(operation=name):
                context = Context(lib=self.context.lib, storage=_ffi.CPU_STORAGE)
                self.addCleanup(context.close)
                borrow = context.borrow

                @contextmanager
                def close_after_borrow():
                    with borrow() as handle:
                        context.close()
                        yield handle

                with patch.object(mp, "get_context", return_value=context), \
                        patch.object(context, "borrow", side_effect=close_after_borrow):
                    actual = call()
                if isinstance(expected, pl.DataFrame):
                    assert_frame_equal(actual, expected, check_exact=True)
                elif isinstance(expected, pl.Series):
                    assert_series_equal(actual, expected, check_exact=True)
                else:
                    self.assertEqual(actual, expected)

    def test_results_outlive_their_inputs(self):
        series = pl.Series("v", self.rng.integers(0, 1 << 40, 300_000))
        expected = (series.cum_sum(), series.rank("ordinal"), series.filter(series >= 1 << 39))
        results = (mp.cum_sum(series), mp.rank(series, "ordinal"),
                   mp.filter_where(series, None, ">=", 1 << 39, execution="cpu"))
        del series
        gc.collect()
        for result, wanted in zip(results, expected):
            assert_series_equal(result, wanted, check_exact=True)
        del results, result
        gc.collect()


if __name__ == "__main__":
    unittest.main()
