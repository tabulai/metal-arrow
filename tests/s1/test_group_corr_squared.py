"""Grouped Pearson r² from pandas and Arrow, including pairwise missing data."""
from fractions import Fraction
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma


def routes():
    return ("cpu", "gpu") if ma.get_context().metal else ("cpu",)


def exact_r2(xs, ys):
    # All finite doubles and int32s have exact rational representations. This
    # oracle cannot overflow, lose a small variation around a large offset,
    # or round a tiny nonzero variance to zero before division.
    xs = [Fraction(float(x)) for x in xs]
    ys = [Fraction(float(y)) for y in ys]
    n = len(xs)
    sx, sy = sum(xs), sum(ys)
    xx = n * sum(x * x for x in xs) - sx * sx
    yy = n * sum(y * y for y in ys) - sy * sy
    xy = n * sum(x * y for x, y in zip(xs, ys)) - sx * sy
    return float(xy * xy / (xx * yy)) if xx and yy else None


class GroupCorrSquaredTest(unittest.TestCase):
    def test_signed_perfect_zero_and_imperfect_correlation(self):
        cases = [(9, [-2, 0, 4], [-3, 1, 9]), (1, [-2, 0, 4], [5, 1, -7]),
                 (5, [-1, 0, 1], [1, -2, 1]), (2, [1, 2, 3, 4], [1, 1, 2, 3])]
        x = [v for _, xs, _ in cases for v in xs]
        y = [v for _, _, ys in cases for v in ys]
        for xt in (pa.int32(), pa.float64()):
            for yt in (pa.int32(), pa.float64()):
                table = pa.table({"g": pa.array([g for g, xs, _ in cases for _ in xs], pa.int32()),
                                  "x": pa.array(x, xt), "y": pa.array(y, yt)})
                for route in routes():
                    with self.subTest(x=xt, y=yt, route=route):
                        answer = ma.group_corr_squared(table, "g", "x", "y", execution=route)
                        self.assertEqual(answer.column_names, ["g", "r2"])
                        self.assertEqual(answer["g"].to_pylist(), [9, 1, 5, 2])
                        self.assertEqual(answer["r2"].type, pa.float64())
                        self.assertEqual(answer["r2"].null_count, 0)
                        np.testing.assert_allclose(answer["r2"].to_numpy(), [1., 1., 0., 49/55], rtol=2e-14, atol=1e-30)

    def test_chunked_dictionary_keys_and_pairwise_missing(self):
        # The same labels have different codes in the two dictionaries.
        a = pa.DictionaryArray.from_arrays(pa.array([1, 0, 1, 2, 0, 3], pa.int8()), ["a", "b", "c", "d"])
        b = pa.DictionaryArray.from_arrays(pa.array([2, 1, None, 2, 1, 2, 0], pa.int8()), ["d", "a", "b", "unused"])
        keys = pa.chunked_array([a, b])
        second = pa.chunked_array([[1, 1], [1, None, 1, 0, 1, 1, 2, 2, 1, 2, 0]], type=pa.int32())
        x = pa.chunked_array([[None, 1., 3., 50., 2.], [math.nan, 4., 4., -2., 1., 3., 2., None]])
        y = pa.chunked_array([[110., 1., 7.], [-10., 4., 1., 9., None, 23., math.nan, 1., 3., None]])
        table = pa.table({"label": keys, "code": second, "x": x, "y": y})
        for route in routes():
            with self.subTest(route=route):
                result = ma.group_corr_squared(table, ("label", "code"), "x", "y", result_name="score", execution=route)
                self.assertEqual(result.column_names, ["label", "code", "score"])
                self.assertTrue(pa.types.is_dictionary(result["label"].type))
                self.assertEqual(result["label"].to_pylist(), ["b", "a", "d", "b"])
                self.assertEqual(result["code"].to_pylist(), [1, 1, 0, 2])
                self.assertEqual(result["score"].is_null().to_pylist(), [False, False, True, True])
                np.testing.assert_allclose(result["score"].to_pylist()[:2], [1., 0.], atol=1e-30, rtol=1e-14)

    def test_infinity_null_and_constants_are_distinct(self):
        cases = {
            "inf": ([1., math.inf], [1., 2.]), "singleton": ([math.inf], [1.]),
            "constant-x": ([1., 1.], [1., 2.]), "constant-y": ([1., 2.], [0., -0.]),
            "inf-constant": ([1., 1.], [0., -math.inf]), "no-pairs": ([None, math.nan], [1., 9.]),
            "ignored-inf": ([1., math.inf, 2.], [2., None, 4.]),
        }
        table = pa.table({"g": [g for g, (xs, _) in cases.items() for _ in xs],
                          "x": [x for xs, _ in cases.values() for x in xs],
                          "y": [y for _, ys in cases.values() for y in ys]})
        for route in routes():
            result = ma.group_corr_squared(table, "g", "x", "y", execution=route)
            self.assertEqual(result["g"].to_pylist(), list(cases))
            scores = result["r2"]
            self.assertEqual(scores.is_null().to_pylist(), [False, True, True, True, False, True, False])
            self.assertTrue(math.isnan(scores[0].as_py()) and math.isnan(scores[4].as_py()))
            self.assertAlmostEqual(scores[6].as_py(), 1.)

    def test_independent_scales_and_large_offsets(self):
        base = float(2**51)
        high = sys.float_info.max
        tiny = float.fromhex("0x1p-1060")
        cases = [([base, base+.5, base+1.5, base+2.], [-base+2., -base+.5, -base+1., -base]),
                 ([-high, -high/2, high/2, high], [3*tiny, -tiny, 2*tiny, 0.]),
                 ([tiny, 2*tiny, 3*tiny], [high, 0., -high]),
                 ([high, math.nextafter(high, 0.), math.nextafter(math.nextafter(high, 0.), 0.)], [1., 3., 2.])]
        table = pa.table({"g": pa.array([i for i, (xs, _) in enumerate(cases) for _ in xs], pa.int32()),
                          "x": [x for xs, _ in cases for x in xs],
                          "y": [y for _, ys in cases for y in ys]})
        expected = [exact_r2(xs, ys) for xs, ys in cases]
        for route in routes():
            result = ma.group_corr_squared(table, "g", "x", "y", execution=route)
            observed = result["r2"].to_numpy()
            self.assertTrue(np.all((observed >= 0) & (observed <= 1)))
            np.testing.assert_allclose(observed, expected, rtol=5e-14, atol=0)

    def test_pandas_q9_dense_pairs_and_signed_sparse_fallback(self):
        n = 9107
        rng = np.random.default_rng(926)
        ids = pd.Categorical.from_codes(rng.integers(0, 3, n), ["z", "a", "b", "unused"], ordered=True)
        x = rng.integers(1, 6, n, dtype=np.int32)
        y = rng.integers(1, 16, n, dtype=np.int32)
        for case, expect_gpu_fastpath in (("dense", True), ("late dense key", True),
                                          ("sparse prefix", False), ("late negative key", False)):
            codes = rng.integers(0, 7, n, dtype=np.int32)
            if case == "sparse prefix":
                codes[::3] = np.iinfo(np.int32).min
                codes[-3:] = np.iinfo(np.int32).max
            elif case == "late dense key":
                codes[-3:] = 23
            elif case == "late negative key":
                codes[-3:] = -12
            frame = pd.DataFrame({"id2": ids, "id4": codes, "v1": x, "v2": y}, index=np.arange(n)[::-1])
            groups = frame.groupby(["id2", "id4"], observed=True, sort=False)
            expected = groups[["v1", "v2"]].apply(lambda g: exact_r2(g.v1, g.v2)).rename("r2").reset_index()
            for route in routes():
                with self.subTest(case=case, route=route):
                    ctx = ma.get_context()
                    sym = "ma_table_group_aggregate"
                    before = ctx.counters()
                    with patch.object(ctx.lib, sym, wraps=getattr(ctx.lib, sym)) as observed:
                        result = ma.group_corr_squared(frame, ["id2", "id4"], "v1", "v2", execution=route, output="pandas")
                    after = ctx.counters()
                    self.assertIsInstance(result.index, pd.RangeIndex)
                    pd.testing.assert_frame_equal(result, expected, rtol=2e-12, atol=1e-22)
                    self.assertEqual(observed.call_count, 1)
                    if route == "gpu":
                        dispatches = after["gpu_dispatches"] - before["gpu_dispatches"]
                        self.assertGreater(dispatches, 0)

    def test_reused_columns_and_named_output(self):
        table = pa.table({"g": pa.array([4, 3, 4, 3, 3, 2], pa.int32()),
                          "x": pa.array([3, 7, 9, None, 7, 8], pa.int32())})
        for route in routes():
            answer = ma.group_corr_squared(table, ["g"], "x", "x", result_name="x", execution=route)
            self.assertEqual(answer.column_names, ["g", "x"])
            self.assertEqual(answer["g"].to_pylist(), [4, 3, 2])
            self.assertAlmostEqual(answer["x"][0].as_py(), 1.)
            self.assertEqual(answer["x"].to_pylist()[1:], [None, None])
            const = ma.group_corr_squared(table, "g", "g", "x", execution=route)
            self.assertEqual(const["r2"].to_pylist(), [None, None, None])
            with self.assertRaises(ValueError):
                ma.group_corr_squared(table, "g", "x", "x", result_name="g", execution=route)

    def test_dense_int32_tiny_variations_and_extreme_products(self):
        lo, hi = -(2**31), 2**31 - 1
        i = np.arange(9221, dtype=np.int32)
        k = i % 3
        # Allow variation within each key; group 2 has constant y.
        x, y = hi - (i // 3) % 4, lo + i % 5
        x[(k == 1) & (i % 2 == 0)] = lo
        y[(k == 1) & (i % 5 == 0)] = hi
        y[k == 2] = lo
        table = pa.table({"a": k, "b": np.zeros_like(k), "x": x, "y": y})
        expected = [exact_r2(x[k == g], y[k == g]) for g in range(3)]
        for route in routes():
            answer = ma.group_corr_squared(table, ["a", "b"], "x", "y", execution=route)
            self.assertEqual(answer["a"].to_pylist(), [0, 1, 2])
            self.assertEqual(answer["r2"].is_null().to_pylist(), [False, False, True])
            np.testing.assert_allclose(answer["r2"].to_pylist()[:2], expected[:2], rtol=3e-12, atol=1e-22)

    def test_large_products_distinguish_tiny_correlation_from_zero(self):
        v = 2**31 - 1
        xs = [[v, -v, v-1, -v+1], [v, -v, v, -v]]
        ys = [[v-2, -v+2, -(v-1), v-1], [v, v, -v, -v]]
        expected = [exact_r2(x, y) for x, y in zip(xs, ys)]
        self.assertGreater(expected[0], 0.)
        self.assertLess(expected[0], 1e-37)
        self.assertEqual(expected[1], 0.)
        for dtype in (pa.int32(), pa.float64()):
            table = pa.table({"a": pa.array([1] * 8, pa.int32()), "b": pa.array([2] * 4 + [0] * 4, pa.int32()),
                              "x": pa.array(xs[0] + xs[1], dtype), "y": pa.array(ys[0] + ys[1], dtype)})
            for route in routes():
                with self.subTest(dtype=dtype, route=route):
                    answer = ma.group_corr_squared(table, ["a", "b"], "x", "y", execution=route)
                    self.assertEqual(answer["b"].to_pylist(), [2, 0])
                    np.testing.assert_allclose(answer["r2"].to_numpy(), expected, rtol=1e-14, atol=0.)

    def test_empty_dropped_keys_and_all_singletons(self):
        keys = pd.Categorical(["second", None, "first"], categories=["unused", "first", "second"], ordered=True)
        frame = pd.DataFrame({"k": keys, "x": np.array([1, 2, 3], np.int32), "y": [2., 4., 6.]})
        for route in routes():
            for source in (frame, frame.iloc[:0], frame.iloc[1:2]):
                answer = ma.group_corr_squared(source, "k", "x", "y", execution=route)
                labels = ["second", "first"] if len(source) == 3 else []
                self.assertEqual(answer["k"].to_pylist(), labels)
                self.assertEqual(answer["r2"].to_pylist(), [None] * len(labels))
                self.assertEqual(answer["r2"].type, pa.float64())
                categories = answer.to_pandas().k.cat
                self.assertTrue(categories.ordered)
                self.assertEqual(list(categories.categories), list(keys.categories))

    def test_three_wide_keys_distinguish_common_prefixes(self):
        lo, hi = -(2**31), 2**31 - 1
        groups = [(hi, lo, hi), (lo, hi, lo), (hi, lo, lo), (0, hi, 0), (lo, hi, hi)]
        ys = [[0, 1, 2, 3], [0, 1, 1, 3], [4, 0, 0, 4], [3, 1, 4, 0], [1, 2, 4, 9]]
        data = {name: pa.array([key[j] for key in groups] * 4, pa.int32())
                for j, name in enumerate(("a", "b", "c"))}
        data["x"] = pa.array(np.repeat(np.arange(4, dtype=np.int32), len(groups)))
        data["y"] = pa.array([y[i] for i in range(4) for y in ys], pa.int32())
        expected = [exact_r2(range(4), y) for y in ys]
        for route in routes():
            answer = ma.group_corr_squared(pa.table(data), ["a", "b", "c"], "x", "y", execution=route)
            actual_keys = list(zip(*(answer[k].to_pylist() for k in ("a", "b", "c"))))
            self.assertEqual(actual_keys, groups)
            np.testing.assert_allclose(answer["r2"].to_numpy(), expected, rtol=2e-14, atol=1e-30)


if __name__ == "__main__":
    unittest.main()
