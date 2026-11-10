"""Public exact grouped median and sample standard deviation across pandas and Arrow."""
import math
from contextlib import nullcontext
from pathlib import Path
from statistics import stdev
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


class GroupStatisticsTest(unittest.TestCase):
    def test_q6_from_pandas_returns_first_observed_pairs(self):
        # Interleave all groups across block boundaries, and include ties.
        rng = np.random.default_rng(217)
        n = 2131
        frame = pd.DataFrame({
            "id4": rng.integers(1, 6, n, dtype=np.int32),
            "id5": rng.integers(1, 5, n, dtype=np.int32),
            "v3": rng.integers(-8, 21, n).astype(np.float64) / 8,
        }, index=np.arange(n)[::-1])
        plan = {"v3_median": ("v3", "median"), "v3_std": ("v3", "std")}
        expected = frame.groupby(["id4", "id5"], as_index=False, sort=False).agg(**plan)
        for route in routes():
            with self.subTest(route=route):
                result = ma.group_aggregate(frame, ["id4", "id5"], plan, execution=route, output="pandas")
                self.assertIsInstance(result.index, pd.RangeIndex)
                pd.testing.assert_frame_equal(result, expected, rtol=1e-13, atol=1e-14)

    def test_chunked_nulls_nans_empty_groups_and_independent_measures(self):
        # Sliced chunks with different boundaries exercise original row positions.
        groups = pa.chunked_array([pa.array(["discard", "z", "a", "z"]).slice(1),
                                   pa.array([], type=pa.string()), pa.array(["a", "b", None, "b", "c", "c"])])
        x = pa.chunked_array([[None], [1., np.nan, 5., -2., 100., 0., None, 17.]], type=pa.float64())
        i = pa.chunked_array([[3, None, 5, None, 7], [99, -3, None, None]], type=pa.int32())
        table = pa.table({"g": groups, "x": x, "i": i})
        plan = {"xm": ("x", "median"), "isd": ("i", "std"), "im": ("i", "median"),
                "xsd": ("x", "std"), "rows": ("x", "size"), "again": ("x", "median")}
        for route in routes():
            with self.subTest(route=route):
                answer = ma.group_aggregate(table, "g", plan, execution=route)
                self.assertEqual(answer.column_names, ["g", *plan])
                self.assertEqual(answer["g"].to_pylist(), ["z", "a", "b", "c"])
                self.assertEqual(answer["rows"].to_pylist(), [2, 2, 2, 2])
                self.assertEqual(answer["xm"].to_pylist(), [None, 3., -1., 17.])
                self.assertEqual(answer["im"].to_pylist(), [4., None, 2., None])
                self.assertTrue(answer["again"].equals(answer["xm"]))
                self.assertEqual(answer["xsd"].is_null().to_pylist(), [True, False, False, True])
                self.assertEqual(answer["isd"].is_null().to_pylist(), [False, True, False, True])
                np.testing.assert_allclose(answer["xsd"].to_numpy(), [np.nan, math.sqrt(8), math.sqrt(2), np.nan])
                np.testing.assert_allclose(answer["isd"].to_numpy(), [math.sqrt(2), np.nan, math.sqrt(50), np.nan])
                for name in ("xm", "im", "xsd", "isd", "again"):
                    self.assertEqual(answer[name].type, pa.float64())

    def test_singletons_empty_and_null_keys_preserve_category_schema(self):
        groups = pd.Categorical(["second", None, "first", "last"], categories=["unused", "first", "second", "last"],
                                ordered=True)
        frame = pd.DataFrame({"g": groups, "x": np.array([4., 98., np.nan, np.inf])})
        plan = {"sd": ("x", "std"), "med": ("x", "median")}
        for route in routes():
            for source in (frame, frame.iloc[:0], frame.iloc[1:2]):
                with self.subTest(route=route, n=len(source)):
                    result = ma.group_aggregate(source, "g", plan, execution=route)
                    full = len(source) == len(frame)
                    self.assertEqual(result["g"].to_pylist(), ["second", "first", "last"] if full else [])
                    self.assertEqual(result["sd"].to_pylist(), [None, None, None] if full else [])
                    self.assertEqual(result["med"].to_pylist(), [4., None, np.inf] if full else [])
                    self.assertEqual(result["sd"].type, pa.float64())
                    self.assertEqual(result["med"].type, pa.float64())
                    pandas = result.to_pandas()
                    self.assertEqual(list(pandas.g.cat.categories), list(groups.categories))
                    self.assertTrue(pandas.g.cat.ordered)

    def test_mixed_stats_sums_means_and_size(self):
        # This dense one-key shape can use the earlier specialized sum/mean
        # kernel. Also requesting a median/std must still compute those ops.
        frame = pd.DataFrame({"k": np.array([1, 0, 1, 0, 1, 0], np.int32),
                              "a": np.array([1, 4, 7, 4, 1, 10], np.int32),
                              "b": np.array([-2, 3, -9, 4, 8, 5], np.int32),
                              "x": np.array([1.5, -4, 8.5, -2, 1.5, 9.])})
        plan = {"mean_a": ("a", "mean"), "x_sd": ("x", "std"), "b_sum": ("b", "sum"),
                "x_med": ("x", "median"), "x_sum": ("x", "sum"), "n": ("x", "size")}
        expected = frame.groupby("k", sort=False, as_index=False).agg(**plan)
        expected["b_sum"] = expected["b_sum"].astype("int64")
        for route in routes():
            result = ma.group_aggregate(frame, "k", plan, execution=route, output="pandas")
            pd.testing.assert_frame_equal(result, expected, rtol=1e-14, atol=1e-14)

    def test_finite_extremes_and_precision(self):
        hi = np.finfo(np.float64).max
        base = 2.**50
        tiny = float.fromhex("0x1p-1060")
        values = [[hi, hi], [-1e308, 1e308], [base, base + .25, base + .5], [0., tiny, 2*tiny], [-hi, hi]]
        groups = [f"g{k}" for k, v in enumerate(values) for _ in v]
        table = pa.table({"g": groups, "x": [float(x) for v in values for x in v]})
        plan = {"m": ("x", "median"), "s": ("x", "std")}
        for route in routes():
            answer = ma.group_aggregate(table, "g", plan, execution=route)
            self.assertEqual(answer["m"].to_pylist(), [hi, 0., base + .25, tiny, 0.])
            got = answer["s"].to_pylist()
            for i in range(4):
                want = stdev(values[i])
                self.assertTrue(math.isclose(got[i], want, rel_tol=2e-14, abs_tol=0), (route, values[i], got[i], want))
            self.assertEqual(got[-1], math.inf)

    def test_infinities_are_observations_and_nan_results_are_valid(self):
        table = pa.table({"g": pa.array([1, 2, 1, 3, 2, 4, 3, 4], pa.int32()),
                          "v": [math.inf, -math.inf, -math.inf, math.inf, 10., 7., math.inf, math.nan]})
        for route in routes():
            answer = ma.group_aggregate(table, "g", {"med": ("v", "median"), "sd": ("v", "std")}, execution=route)
            self.assertEqual(answer["g"].to_pylist(), [1, 2, 3, 4])
            self.assertEqual(answer["med"].null_count, 0)
            self.assertTrue(math.isnan(answer["med"][0].as_py()))
            self.assertEqual(answer["med"].to_pylist()[1:], [-math.inf, math.inf, 7.])
            self.assertEqual(answer["sd"].is_null().to_pylist(), [False, False, False, True])
            self.assertTrue(all(math.isnan(x) for x in answer["sd"].to_pylist()[:3]))

    def test_int32_min_and_max_do_not_overflow_median_or_std(self):
        lo, hi = -(2**31), 2**31 - 1
        table = pa.table({"k": ["wide", "same", "wide", "same"], "i": pa.array([lo, hi, hi, hi], pa.int32())})
        for route in routes():
            answer = ma.group_aggregate(table, "k", {"median": ("i", "median"), "std": ("i", "std")}, execution=route)
            self.assertEqual(answer["median"].to_pylist(), [-.5, float(hi)])
            np.testing.assert_allclose(answer["std"].to_numpy(), [stdev([lo, hi]), 0.], rtol=1e-14)

    def test_single_statistic_and_measure_also_used_as_key(self):
        keys = pa.array([9, 1, 2, 1, None, 2, 3], pa.int32()).slice(1)
        table = pa.table({"k": keys})
        for route in routes():
            for op, expected in (("median", [1., 2., 3.]), ("std", [0., 0., None])):
                with self.subTest(route=route, op=op):
                    answer = ma.group_aggregate(table, "k", {"only": ("k", op)}, execution=route)
                    self.assertEqual(answer["k"].to_pylist(), [1, 2, 3])
                    self.assertEqual(answer["only"].to_pylist(), expected)

    def test_dense_pair_layout_and_late_keys(self):
        n = 9007
        i = np.arange(n, dtype=np.int32)
        plan = {"med": ("v", "median"), "sd": ("v", "std")}
        # The direct layout estimates domains from a prefix then validates all
        # rows. A later key can need a larger dense domain or the general GPU
        # factorization and CSR path.
        cases = ("dense", "integer payload", "late larger bound",
                 "negative in prefix", "sparse in prefix", "late negative")
        for case in cases:
            k0, k1 = 1 + i // 3 % 7, i * 3 % 5
            k0[-4:] = 0  # First appearances after the prefix, within its domain.
            if case == "late larger bound":
                k1[-3:] = 30
            elif case == "negative in prefix":
                k0[5] = -2
            elif case == "sparse in prefix":
                k0[5] = 1 << 28
            elif case == "late negative":
                k1[-3:] = -9
            v = i % 29 - 11
            if case != "integer payload":
                v = v.astype(np.float64)
                v[::31] = np.nan  # The first row still defines the group's order.
            frame = pd.DataFrame({"a": k0, "b": k1, "v": v})
            expected = frame.groupby(["a", "b"], sort=False, as_index=False).agg(**plan)
            for route in routes():
                with self.subTest(case=case, route=route):
                    ctx = ma.get_context()
                    sym = "ma_table_group_aggregate"
                    before = ctx.counters()
                    with patch.object(ctx.lib, sym, wraps=getattr(ctx.lib, sym)) as observed:
                        result = ma.group_aggregate(frame, ["a", "b"], plan, execution=route, output="pandas")
                    after = ctx.counters()
                    pd.testing.assert_frame_equal(result, expected, rtol=1e-13, atol=1e-14)
                    self.assertEqual(observed.call_count, 1)
                    if route == "gpu":
                        dispatches = after["gpu_dispatches"] - before["gpu_dispatches"]
                        self.assertGreater(dispatches, 0)


if __name__ == "__main__":
    unittest.main()
