"""Check mixed pandas and Arrow group reductions against explicit group results."""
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


class GroupAggregateTest(unittest.TestCase):
    def test_independent_missing_measures_and_first_seen_groups(self):
        labels = ["unused", "third", "first", "second"]
        frame = pd.DataFrame({
            "key": pd.Categorical(["third", "first", None, "third", "second", "first"],
                                  categories=labels, ordered=True),
            "n": pd.array([7, None, 500, -9, None, None], dtype="Int32"),
            "x": np.array([np.nan, 1.5, 99., 4., np.nan, -0.5]),
        })
        plan = {"n": ("n", "sum"), "n_avg": ("n", "mean"), "mean": ("x", "mean"),
                "total": ("x", "sum"), "size": ("x", "size")}
        for route in routes():
            for source in (frame, pa.Table.from_pandas(frame, preserve_index=False)):
                with self.subTest(route=route, source=type(source).__name__):
                    answer = ma.group_aggregate(source, "key", plan, output="pandas", execution=route)
                    self.assertEqual(answer["key"].tolist(), ["third", "first", "second"])
                    self.assertEqual(answer["key"].cat.categories.tolist(), labels)
                    self.assertTrue(answer["key"].cat.ordered)
                    self.assertEqual(answer["n"].tolist(), [-2, 0, 0])
                    self.assertEqual(answer["size"].tolist(), [2, 2, 1])
                    np.testing.assert_allclose(answer["n_avg"], [-1., np.nan, np.nan], equal_nan=True)
                    np.testing.assert_allclose(answer["mean"], [4., .5, np.nan], equal_nan=True)
                    self.assertEqual(answer["total"].tolist(), [4., 1., 0.])

    def test_wide_keys_sign_bits_duplicates_and_singletons(self):
        lo, hi = -(2**31), 2**31-1
        keys = ["a", "b", "c", "d", "e", "f"]
        rng = np.random.default_rng(77)
        frame = pd.DataFrame(rng.choice(np.array([lo, -1, 0, 9, hi], dtype="int32"),
                                        (100, len(keys))), columns=keys)
        frame = pd.concat([frame, frame.iloc[2:15], frame.iloc[:5]], ignore_index=True)
        frame["x"] = np.arange(len(frame), dtype=np.float64) / 2 - 5
        expected = frame.groupby(keys, as_index=False, sort=False).agg(v=("x", "sum"), n=("x", "size"))
        source = frame.assign(unrelated=[object()] * len(frame))
        for route in routes():
            result = ma.group_aggregate(source, keys, {"v": ("x", "sum"), "n": ("x", "size")},
                                        execution=route, output="pandas")
            pd.testing.assert_frame_equal(result, expected)
            result.loc[0, "a"] = 27
            self.assertNotEqual(frame.loc[0, "a"], 27)

    def test_aliases_and_output_snapshots(self):
        labels = np.array(["beta", "alpha", "unused"], dtype=object)
        codes = np.array([1, 0, 1], dtype=np.int8)
        values = np.array([3., -4., 0.5])
        frame = pd.DataFrame({
            "key": pd.Categorical.from_codes(codes, categories=pd.Index(labels, dtype=object, copy=False)),
            "x": values}, copy=False)
        plan = {"x": ("x", "sum")}
        old = ma.group_aggregate(frame, "key", plan, output="pandas")
        old_arrow = ma.group_aggregate(frame, "key", plan)
        labels[1], codes[1], values[1] = "new", 1, 5.
        new = ma.group_aggregate(frame, "key", plan, output="pandas")
        self.assertEqual(new.to_dict("list"), {"key": ["new"], "x": [8.5]})
        self.assertEqual(old.to_dict("list"), {"key": ["alpha", "beta"], "x": [3.5, -4.]})
        self.assertEqual(old_arrow.to_pydict(), old.to_dict("list"))
        old.loc[0, "x"] = 11.
        self.assertEqual(old_arrow["x"][0].as_py(), 3.5)
        labels[1] = labels[0]
        with self.assertRaises((ValueError, ma.NativeError)):
            ma.group_aggregate(frame, "key", plan)

    def test_label_mutation_during_code_snapshot(self):
        from metal_arrow import _aggregate
        backing = bytearray(b"ab")
        labels = pa.Array.from_buffers(pa.string(), 2, [None, pa.py_buffer(np.array([0, 1, 2], np.int32)),
                                                       pa.py_buffer(backing)])
        codes = pa.array([1, 0, 1], type=pa.int8())
        table = pa.table({"key": pa.DictionaryArray.from_arrays(codes, labels),
                          "v": pa.array([2, 7, 4], type=pa.int32())})
        original = _aggregate._snapshot

        def mutate_then_copy(context, column, capture=None):
            backing[1] = ord("a")
            return original(context, column, capture)

        with patch.object(_aggregate, "_snapshot", side_effect=mutate_then_copy):
            answer = ma.group_aggregate(table, "key", {"sum": ("v", "sum")}, output="pandas")
        self.assertEqual(answer.to_dict("list"), {"key": ["b", "a"], "sum": [6, 7]})
        with self.assertRaises(ValueError):
            ma.group_aggregate(table, "key", {"sum": ("v", "sum")})

    def test_unmasked_single_key_reuses_captured_buffers(self):
        from metal_arrow import primitives
        if not hasattr(ma.get_context().lib, "ma_column_get_values_buffer"):
            self.skipTest("loaded library predates native values-buffer access")
        frame = pd.DataFrame({"k": np.array([5, -4, -4, 5, 12], np.int32),
                              "i": np.array([2**31-1, 1, -10, 2**31-1, -7], np.int32),
                              "x": np.array([1., 3., -1., 4., 7.])})
        plan = {"n": ("i", "sum"), "avg": ("x", "mean"), "size": ("i", "size")}
        with patch.object(primitives._Call, "buffer", side_effect=AssertionError("unexpected second import")):
            for route in routes():
                got = ma.group_aggregate(frame, "k", plan, execution=route, output="pandas")
                self.assertEqual(got.to_dict("list"), {"k": [5, -4, 12], "n": [2**32-2, -9, -7],
                                                     "avg": [2.5, 1., 7.], "size": [2, 2, 1]})

    def test_empty_and_all_missing_groups(self):
        frame = pd.DataFrame({"key": pd.Categorical([None, None], categories=["later"]),
                              "value": np.array([1, 2], dtype=np.int32)})
        for source in (frame, frame.iloc[:0]):
            for route in routes():
                answer = ma.group_aggregate(source, ["key"], {"total": ("value", "sum")},
                                            output="pandas", execution=route)
                self.assertEqual(answer.shape, (0, 2))
                self.assertEqual(answer["key"].cat.categories.tolist(), ["later"])
                self.assertEqual(answer["total"].dtype, np.dtype("int64"))

    def test_single_key_size_only_and_with_max(self):
        # Regression: Fast Route 3 (1 key, 1-2 aggs) must guard COUNT_ALL (column == -1).
        table = pa.table({"id1": np.arange(500, dtype=np.int32) % 25})
        for route in routes():
            r1 = ma.group_aggregate(table, "id1", {"c": ("id1", "size")},
                                    max_cardinality=25, execution=route)
            self.assertEqual(r1.num_rows, 25)
            self.assertEqual(r1["c"].to_pylist(), [20] * 25)
            r2 = ma.group_aggregate(table, "id1", {"c": ("id1", "size"), "mx": ("id1", "max")},
                                    execution=route)
            self.assertEqual(r2.num_rows, 25)
            self.assertEqual(r2["c"].to_pylist(), [20] * 25)

    def test_hash_multi_agg_boundaries(self):
        if "gpu" not in routes():
            self.skipTest("GPU route unavailable")
        n = 4096
        keys = np.arange(n, dtype=np.int64) % 16
        i64 = np.zeros(n, dtype=np.int64)
        mask = np.zeros(n, dtype=bool)
        i64[keys == 0] = -2147483648  # enc32 == 0 boundary
        i64[keys == 1] = -2147483649  # just wide negative
        i64[keys == 2] = 2147483648   # just wide positive
        idx3 = np.where(keys == 3)[0]
        i64[idx3[0]] = -(1 << 63)
        i64[idx3[1]] = (1 << 63) - 1
        mask[keys == 4] = True        # all-null group
        u64 = np.zeros(n, dtype=np.uint64)
        u64[keys == 1] = 0xFFFFFFFF
        u64[keys == 2] = 0x100000000
        u64[idx3[0]] = 0xFFFFFFFFFFFFFFFF
        f64 = np.zeros(n, dtype=np.float64)
        f64[keys == 0] = -0.0
        idx1 = np.where(keys == 1)[0]
        f64[idx1] = 0.0
        f64[idx1[-1]] = -0.0
        f64[keys == 2] = np.nan
        f64[idx3[0]] = np.nan
        f64[idx3[1]] = -np.inf
        f64[idx3[2]] = np.inf
        tbl = pa.table({
            "k": pa.array(keys, type=pa.int64()),
            "i64": pa.array(i64, mask=mask, type=pa.int64()),
            "u64": pa.array(u64, mask=mask, type=pa.uint64()),
            "f64": pa.array(f64, mask=mask, type=pa.float64()),
        })
        aggs = {
            "ca": ("i64", "size"), "ci": ("i64", "count"),
            "si": ("i64", "sum"), "mni": ("i64", "min"), "mxi": ("i64", "max"),
            "mnf": ("f64", "min"), "mxf": ("f64", "max"), "mxu": ("u64", "max"),
        }
        for order in ("first", "sorted"):
            for feq in ("numeric", "bitwise"):
                g = ma.group_aggregate(tbl, "k", aggs, order=order, float_equivalence=feq, execution="gpu")
                c = ma.group_aggregate(tbl, "k", aggs, order=order, float_equivalence=feq, execution="cpu")
                for nm in g.schema.names:
                    gc, cc = g[nm].combine_chunks(), c[nm].combine_chunks()
                    if pa.types.is_floating(gc.type):
                        gv = gc.is_valid().to_numpy(zero_copy_only=False)
                        cv = cc.is_valid().to_numpy(zero_copy_only=False)
                        np.testing.assert_array_equal(gv, cv)
                        np.testing.assert_array_equal(
                            gc.to_numpy(zero_copy_only=False).view(np.uint64)[gv],
                            cc.to_numpy(zero_copy_only=False).view(np.uint64)[cv],
                        )
                    else:
                        self.assertTrue(gc.equals(cc), f"{order}/{feq}/{nm}")
        # Checked overflow must raise; wrap must match CPU.
        ovf_tbl = pa.table({
            "k": np.zeros(n, dtype=np.int64),
            "v": np.array([-(1 << 63), -1] + [0] * (n - 2), dtype=np.int64),
        })
        with self.assertRaises(ma.NativeError):
            ma.group_aggregate(ovf_tbl, "k", {"s": ("v", "sum"), "mn": ("v", "min")},
                               overflow="checked", execution="gpu")
        gw = ma.group_aggregate(ovf_tbl, "k", {"s": ("v", "sum"), "mn": ("v", "min")},
                                overflow="wrap", execution="gpu")
        cw = ma.group_aggregate(ovf_tbl, "k", {"s": ("v", "sum"), "mn": ("v", "min")},
                                overflow="wrap", execution="cpu")
        self.assertTrue(gw.equals(cw))

    def test_small_dense_f64_host_sum_exact(self):
        if "gpu" not in routes():
            self.skipTest("GPU route unavailable")
        rng = np.random.default_rng(19)
        n = 150_000
        k = rng.integers(0, 64, size=n, dtype=np.int32)
        v1 = rng.integers(-100, 100, size=n, dtype=np.int32)
        v3 = rng.standard_normal(n)
        v3[k == 0] = -0.0
        i1 = np.where(k == 1)[0]
        v3[i1] = 0.0
        v3[i1[0]] = np.inf
        v3[i1[1]] = -np.inf
        tbl = pa.table({"id1": k, "v1": v1, "v3": v3})
        aggs = {"m1": ("v1", "mean"), "s3": ("v3", "sum"), "m3": ("v3", "mean"), "c3": ("v3", "count")}
        g = ma.group_aggregate(tbl, "id1", aggs, execution="gpu")
        r = ma.group_aggregate(ma.table(tbl), "id1", aggs, execution="gpu")
        self.assertEqual(g.schema, r.schema)
        for nm in ("m1", "s3", "m3"):
            np.testing.assert_array_equal(
                g[nm].combine_chunks().to_numpy().view(np.uint64),
                r[nm].combine_chunks().to_numpy().view(np.uint64),
            )
        self.assertTrue(g["c3"].combine_chunks().equals(r["c3"].combine_chunks()))
        # Key named __ma_h3_cnt__ with float64-only aggregate must not collide with dummy COUNT_ALL.
        g_only = ma.group_aggregate(pa.table({"__ma_h3_cnt__": k.copy(), "v3": v3.copy()}),
                                    "__ma_h3_cnt__", {"s3": ("v3", "sum")}, execution="gpu")
        c_only = ma.group_aggregate(pa.table({"__ma_h3_cnt__": k.copy(), "v3": v3.copy()}),
                                    "__ma_h3_cnt__", {"s3": ("v3", "sum")}, execution="cpu")
        np.testing.assert_array_equal(
            g_only["s3"].combine_chunks().to_numpy().view(np.uint64),
            c_only["s3"].combine_chunks().to_numpy().view(np.uint64),
        )
        # Input NaN triggers fallback cleanly and stays bit-exact.
        v3_nan = v3.copy()
        v3_nan[-1] = np.nan
        tnan = pa.table({"id1": k.copy(), "v1": v1.copy(), "v3": v3_nan})
        gn = ma.group_aggregate(tnan, "id1", {"s3": ("v3", "sum")}, execution="gpu")
        cn = ma.group_aggregate(tnan, "id1", {"s3": ("v3", "sum")}, execution="cpu")
        np.testing.assert_array_equal(
            gn["s3"].combine_chunks().to_numpy().view(np.uint64),
            cn["s3"].combine_chunks().to_numpy().view(np.uint64),
        )

    def test_all_singleton_identity_exact(self):
        if "gpu" not in routes():
            self.skipTest("GPU route unavailable")
        n = 4096
        k1 = np.arange(n, dtype=np.int32)
        k2 = np.arange(n, dtype=np.int64) * 5 + 1
        vf = np.arange(n, dtype=np.float64) * 0.25
        vf[0] = -0.0
        vf[1] = np.nan
        vi = np.arange(n, dtype=np.int32)
        tbl = pa.table({"k1": k1, "k2": k2, "vf": vf, "vi": vi})
        aggs = {"ca": ("vf", "size"), "cv": ("vf", "count"), "sf": ("vf", "sum"),
                "mf": ("vf", "mean"), "si": ("vi", "sum")}
        for feq in ("numeric", "bitwise"):
            g = ma.group_aggregate(tbl, ["k1", "k2"], aggs, order="first",
                                   float_equivalence=feq, execution="gpu")
            c = ma.group_aggregate(tbl, ["k1", "k2"], aggs, order="first",
                                   float_equivalence=feq, execution="cpu")
            for nm in ("sf", "mf"):
                gc, cc = g[nm].combine_chunks(), c[nm].combine_chunks()
                gv = gc.is_valid().to_numpy(zero_copy_only=False)
                cv = cc.is_valid().to_numpy(zero_copy_only=False)
                np.testing.assert_array_equal(gv, cv)
                np.testing.assert_array_equal(
                    gc.to_numpy(zero_copy_only=False).view(np.uint64)[gv],
                    cc.to_numpy(zero_copy_only=False).view(np.uint64)[cv],
                )
            for nm in ("k1", "k2", "ca", "cv", "si"):
                self.assertTrue(g[nm].combine_chunks().equals(c[nm].combine_chunks()))

    def test_hash_multi_agg_hll_underestimate_retry_and_fallback(self):
        if "gpu" not in routes():
            self.skipTest("GPU route unavailable")
        # Invert Murmur3 fmix64 so every key lands in HLL register 0 and slot 0,
        # forcing target=256: 400 keys exercises slot doubling (256->512), 600 keys
        # exhausts both attempts and falls back to factorize_to_csr.
        def inv_mix64(h):
            h &= 0xFFFFFFFFFFFFFFFF
            h ^= h >> 33
            h = (h * 0x9CB4B2F8129337DB) & 0xFFFFFFFFFFFFFFFF
            h ^= h >> 33
            h = (h * 0x4F74430C22A54005) & 0xFFFFFFFFFFFFFFFF
            h ^= h >> 33
            return h

        rng = np.random.default_rng(123)
        aggs = {"s": ("v", "sum"), "mn": ("v", "min"), "mx": ("v", "max"), "c": ("v", "size")}
        for n_distinct in (400, 600):
            keys = np.resize(np.array([inv_mix64((i + 1) << 14) for i in range(n_distinct)], dtype=np.uint64), 8192)
            rng.shuffle(keys)
            vals = rng.integers(-1000, 1000, size=len(keys), dtype=np.int64)
            tbl = pa.table({"k": pa.array(keys, type=pa.uint64()), "v": pa.array(vals, type=pa.int64())})
            for order in ("first", "sorted"):
                g = ma.group_aggregate(tbl, "k", aggs, order=order, execution="gpu")
                c = ma.group_aggregate(tbl, "k", aggs, order=order, execution="cpu")
                self.assertEqual(g.schema, c.schema)
                self.assertTrue(g.equals(c), f"G={n_distinct}/{order}")
