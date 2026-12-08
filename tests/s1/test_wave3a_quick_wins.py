"""Regression tests for Wave 3A quick wins, bugfixes, Q4-ex, S1c, S1d, policy.cpp, and u32 sort."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _dataset, _ffi, _residency
from metal_arrow._table import Table


def _routes():
    return ["cpu", "gpu"] if ma.get_context().metal else ["cpu"]


class DatasetOptimizerTests(unittest.TestCase):
    def test_wrap_safe_op_sets(self):
        self.assertNotIn("cast_int64", _dataset._SAFE_UNARY_OPS)
        self.assertIn("cast_int64", _dataset._WRAP_SAFE_UNARY_OPS)
        self.assertIn("cast_int32", _dataset._WRAP_SAFE_UNARY_OPS)
        self.assertNotIn("cast_int32", _dataset._SAFE_UNARY_OPS)
        self.assertIn("/", _dataset._WRAP_SAFE_BINARY_OPS)
        self.assertIn("div", _dataset._WRAP_SAFE_BINARY_OPS)
        self.assertNotIn("/", _dataset._SAFE_BINARY_OPS)

    def test_checked_cast_int64_overflow_not_hoisted_onto_filtered_rows(self):
        # Filtered-out rows hold float64 values that overflow int64 (1e30, inf, nan).
        tbl = pa.table({
            "ok": pa.array([True, False, False, False, True], type=pa.bool_()),
            "xf": pa.array([42.9, 1e30, float("inf"), float("nan"), -7.2], type=pa.float64()),
            "xu": pa.array([10, (1 << 63) + 5, (1 << 64) - 1, 1 << 63, 3], type=pa.uint64()),
            "y": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
        })
        for route in _routes():
            with self.subTest(route=route):
                out_f = (
                    ma.dataset(tbl)
                    .filter(ma.col("ok"), overflow="checked", execution=route)
                    .filter(ma.col("xf").cast_int64() > 0, overflow="checked", execution=route)
                    .select("y")
                    .collect(execution=route)
                    .to_arrow()
                )
                self.assertEqual(out_f.to_pydict(), {"y": [1]})

                out_u = (
                    ma.dataset(tbl)
                    .filter(ma.col("ok"), overflow="checked", execution=route)
                    .filter(ma.col("xu").cast_int64() > 5, overflow="checked", execution=route)
                    .select("y")
                    .collect(execution=route)
                    .to_arrow()
                )
                self.assertEqual(out_u.to_pydict(), {"y": [1]})

                # Dropped overflowing column in checked mode must still raise EOVERFLOW.
                with self.assertRaises(ma.NativeError) as err:
                    (
                        ma.dataset(tbl)
                        .with_columns(bad=ma.col("xf").cast_int64(), overflow="checked", execution=route)
                        .project({"y": ma.col("y")}, overflow="checked", execution=route)
                        .collect(execution=route)
                    )
                self.assertEqual(err.exception.status, _ffi.EOVERFLOW)

                # In wrap mode, cast_int64, cast_int32, and '/' are safe to merge/fuse.
                out_wrap = (
                    ma.dataset(tbl)
                    .with_columns(bad=ma.col("xf").cast_int64(), overflow="wrap", execution=route)
                    .project({"y": ma.col("y")}, overflow="wrap", execution=route)
                    .collect(execution=route)
                    .to_arrow()
                )
                self.assertEqual(out_wrap.to_pydict(), {"y": [1, 2, 3, 4, 5]})

    def test_wrap_mode_fuses_div_and_casts_without_error(self):
        tbl = pa.table({
            "a": pa.array([10, 20, 30, 40], type=pa.int64()),
            "b": pa.array([2, 0, 5, 0], type=pa.int64()),
            "f": pa.array([1.0, 1e30, 3.0, -1e30], type=pa.float64()),
        })
        ops = [
            ("filter_expr", ma.col("b") != 0, "drop", "wrap", None),
            ("filter_expr", ((ma.col("a") / ma.col("b")) + ma.col("f").cast_int64().cast_int32()) > 5, "drop", "wrap", None),
        ]
        fused = _dataset._optimize_ops(ops, lambda ex: ex)
        self.assertEqual(len(fused), 1)
        for route in _routes():
            got = (
                ma.dataset(tbl)
                .filter(ma.col("b") != 0, overflow="wrap", execution=route)
                .filter(((ma.col("a") / ma.col("b")) + ma.col("f").cast_int64().cast_int32()) > 5,
                        overflow="wrap", execution=route)
                .select("a")
                .collect(execution=route)
                .to_arrow()
            )
            self.assertEqual(got.to_pydict(), {"a": [10, 30]})

    def test_dead_predicate_column_not_scattered(self):
        tbl = pa.table({
            "keep": pa.array([10, 20, 30, 40, 50], type=pa.int64()),
            "pred_only": pa.array([1, 8, None, 12, 3], type=pa.int64()),
            "unused": pa.array([99, 98, 97, 96, 95], type=pa.int64()),
        })
        seen_filter_cols = []
        orig_filter = Table.filter

        def spy_filter(self, predicate, *args, **kwargs):
            seen_filter_cols.append(list(self.column_names))
            return orig_filter(self, predicate, *args, **kwargs)

        for route in _routes():
            seen_filter_cols.clear()
            with patch.object(Table, "filter", spy_filter):
                out = (
                    ma.dataset(tbl)
                    .filter(ma.col("pred_only") > 5, execution=route)
                    .select("keep")
                    .collect(execution=route)
                    .to_arrow()
                )
            self.assertEqual(out.to_pydict(), {"keep": [20, 40]})
            # Only `keep` was scattered; `pred_only` and `unused` were excluded.
            self.assertEqual(seen_filter_cols, [["keep"]])

            # Empty live_after uses count_expr without scattering any column.
            seen_filter_cols.clear()
            with patch.object(Table, "filter", spy_filter):
                cnt_tbl = (
                    ma.dataset(tbl)
                    .filter(ma.col("pred_only") > 5, execution=route)
                    .project({"c": ma.lit(7)}, execution=route)
                    .collect(execution=route)
                    .to_arrow()
                )
            self.assertEqual(cnt_tbl.to_pydict(), {"c": [7, 7]})
            self.assertEqual(seen_filter_cols, [])

            # Non-boolean predicate still raises plan-time error instead of evaluating overflow.
            ovf_tbl = pa.table({
                "keep": pa.array([1], type=pa.int64()),
                "p": pa.array([(1 << 63) - 1], type=pa.int64()),
            })
            with self.assertRaises(ma.NativeError) as err:
                (
                    ma.dataset(ovf_tbl)
                    .filter(ma.col("p") + 1, execution=route)
                    .select("keep")
                    .collect(execution=route)
                )
            self.assertIn(err.exception.status, (_ffi.EINVAL, _ffi.ENOTSUP))

    def test_join_live_set_propagation_and_suffix_safety(self):
        left = pa.table({
            "id": pa.array([1, 2, 3, 4], type=pa.int64()),
            "amt": pa.array([10, 20, 30, 40], type=pa.int64()),
            "flag": pa.array([1, 0, 1, 1], type=pa.int64()),
            "unused": pa.array([9, 9, 9, 9], type=pa.int64()),
            "dup": pa.array([100, 200, 300, 400], type=pa.int64()),
        })
        right = pa.table({
            "id": pa.array([1, 3, 4], type=pa.int64()),
            "region": pa.array([5, 6, 5], type=pa.int64()),
            "dup": pa.array([7, 8, 9], type=pa.int64()),
        })
        seen_filter_cols = []
        orig_filter = Table.filter

        def spy_filter(self, predicate, *args, **kwargs):
            seen_filter_cols.append(list(self.column_names))
            return orig_filter(self, predicate, *args, **kwargs)

        # Inner join: drops `flag` and `unused`, keeps `dup` as suffix collision witness.
        with patch.object(Table, "filter", spy_filter):
            out = (
                ma.dataset(left)
                .filter(ma.col("flag") > 0)
                .join(right, on="id", how="inner")
                .select("id", "amt", "region", "dup_y")
                .collect()
                .to_arrow()
            )
        self.assertEqual(seen_filter_cols, [["id", "amt", "dup"]])
        self.assertEqual(out.sort_by("id").to_pydict(), {
            "id": [1, 3, 4],
            "amt": [10, 30, 40],
            "region": [5, 6, 5],
            "dup_y": [7, 8, 9],
        })

        # Semi join: drops `flag`, `unused`, and `dup`.
        seen_filter_cols.clear()
        with patch.object(Table, "filter", spy_filter):
            out_semi = (
                ma.dataset(left)
                .filter(ma.col("flag") > 0)
                .join(right, on="id", how="semi")
                .select("amt")
                .collect()
                .to_arrow()
            )
        self.assertEqual(seen_filter_cols, [["id", "amt"]])
        self.assertEqual(sorted(out_semi["amt"].to_pylist()), [10, 30, 40])

        # Missing column after join still raises KeyError.
        with self.assertRaises(KeyError):
            (
                ma.dataset(left)
                .filter(ma.col("flag") > 0)
                .join(right, on="id", how="left")
                .select("does_not_exist")
                .collect()
            )


class Q4ExactOverlapTests(unittest.TestCase):
    def test_q4_ex_bit_exact_parity_and_fallbacks(self):
        ctx = ma.get_context()
        if not ctx.metal:
            self.skipTest("requires Metal context")
        rng = np.random.default_rng(12345)
        n = 200_000  # >= 131,072 H3 threshold
        id4 = rng.integers(1, 101, size=n, dtype=np.int32)
        v1 = rng.integers(-1000, 1000, size=n, dtype=np.int32)
        v2 = rng.integers(-500, 500, size=n, dtype=np.int32)
        v3 = rng.standard_normal(n) * 1e6 + rng.standard_normal(n) * 1e-6
        v3[::1024] = -0.0
        tbl = pa.table({"id4": id4, "v1": v1, "v2": v2, "v3": v3})
        plan = {
            "s1": ("v1", "sum"),
            "m1": ("v1", "mean"),
            "m2": ("v2", "mean"),
            "s3": ("v3", "sum"),
            "m3": ("v3", "mean"),
            "c3": ("v3", "count"),
        }
        for order in ("first", "sorted"):
            for max_card in (0, 101):
                with self.subTest(order=order, max_card=max_card):
                    cpu = ma.group_aggregate(tbl, "id4", plan, order=order, max_cardinality=max_card, execution="cpu")
                    gpu = ma.group_aggregate(tbl, "id4", plan, order=order, max_cardinality=max_card, execution="gpu")
                    auto = ma.group_aggregate(tbl, "id4", plan, order=order, max_cardinality=max_card, execution="auto")
                    for got in (gpu, auto):
                        self.assertEqual(got.column_names, cpu.column_names)
                        np.testing.assert_array_equal(got["id4"].to_numpy(), cpu["id4"].to_numpy())
                        np.testing.assert_array_equal(got["s1"].to_numpy(), cpu["s1"].to_numpy())
                        np.testing.assert_array_equal(got["c3"].to_numpy(), cpu["c3"].to_numpy())
                        for col in ("m1", "m2", "s3", "m3"):
                            np.testing.assert_array_equal(
                                got[col].to_numpy().view(np.uint64),
                                cpu[col].to_numpy().view(np.uint64),
                                err_msg=f"bit mismatch in {col} ({order}, max_card={max_card})",
                            )

        # Late out-of-range key past probe window (max_cardinality=0 falls back cleanly).
        import ctypes as c

        def _alloc_count():
            info = _ffi.MemoryInfo(struct_size=c.sizeof(_ffi.MemoryInfo), abi_version=_ffi.RUNTIME_ABI_VERSION)
            ctx.check(ctx.lib.ma_context_memory_info(ctx.handle, c.byref(info)))
            return int(info.allocation_count)

        id4_late = id4.copy()
        id4_late[150_000] = 500
        tbl_late = pa.table({"id4": id4_late, "v1": v1, "v2": v2, "v3": v3})
        before_alloc = _alloc_count()
        got_late = ma.group_aggregate(tbl_late, "id4", plan, order="sorted", execution="gpu")
        exp_late = ma.group_aggregate(tbl_late, "id4", plan, order="sorted", execution="cpu")
        np.testing.assert_array_equal(got_late["id4"].to_numpy(), exp_late["id4"].to_numpy())
        np.testing.assert_array_equal(got_late["s3"].to_numpy().view(np.uint64), exp_late["s3"].to_numpy().view(np.uint64))
        del got_late, exp_late
        self.assertEqual(_alloc_count(), before_alloc)

        with self.assertRaises(ma.NativeError) as err:
            ma.group_aggregate(tbl_late, "id4", plan, max_cardinality=256, execution="gpu")
        self.assertEqual(err.exception.status, _ffi.EINVAL)

        # Sorted high-cardinality keys rejected by fast O(1) strided/tail probe.
        tbl_sorted = pa.table({
            "id4": np.arange(n, dtype=np.int32),
            "v1": v1,
            "v3": v3,
        })
        got_s = ma.group_aggregate(tbl_sorted, "id4", {"s1": ("v1", "sum"), "s3": ("v3", "sum")}, order="sorted", execution="gpu")
        self.assertEqual(got_s.num_rows, n)

        # Late NaN in v3 falls back cleanly with zero leaked allocations.
        v3_nan = v3.copy()
        v3_nan[150_000] = np.nan
        tbl_nan = pa.table({"id4": id4, "v1": v1, "v2": v2, "v3": v3_nan})
        before_alloc = _alloc_count()
        got_nan = ma.group_aggregate(tbl_nan, "id4", plan, order="sorted", execution="gpu")
        exp_nan = ma.group_aggregate(tbl_nan, "id4", plan, order="sorted", execution="cpu")
        np.testing.assert_array_equal(got_nan["s3"].to_numpy().view(np.uint64), exp_nan["s3"].to_numpy().view(np.uint64))
        del got_nan, exp_nan
        self.assertEqual(_alloc_count(), before_alloc)


class S1dHostSingleCodeGroupSumTests(unittest.TestCase):
    def test_pandas_and_arrow_parity_across_widths_and_zero_import_under_auto(self):
        rng = np.random.default_rng(777)
        n = 150_000
        for dtype, card in ((np.int8, 100), (np.int16, 1000), (np.int32, 5000)):
            with self.subTest(dtype=dtype, card=card):
                labels = np.array([f"id{i:04d}" for i in range(card)], dtype=object)
                raw = rng.integers(-1, card, size=n, dtype=dtype)
                vals = rng.integers(-10_000_000, 10_000_000, size=n, dtype=np.int32)
                cat = pd.Categorical.from_codes(raw, categories=pd.Index(labels, dtype=object, copy=False), ordered=True)
                frame = pd.DataFrame({"k": cat, "v": vals}, copy=False)

                expected = ma.group_sum(frame, "k", "v", execution="cpu", output="pandas")
                before_unreg = _residency.stats["unregistered_imports"]
                actual_auto = ma.group_sum(frame, "k", "v", execution="auto", output="pandas")
                self.assertEqual(_residency.stats["unregistered_imports"], before_unreg)
                pd.testing.assert_frame_equal(actual_auto, expected, check_exact=True)

                # Arrow Table input with validity bitmaps and non-zero slice offset.
                k_mask = raw == -1
                k_clean = np.where(k_mask, 0, raw).astype(dtype)
                v_mask = (rng.integers(0, 16, size=n) == 0)
                idx_pa = pa.array(k_clean, mask=k_mask)
                dict_pa = pa.DictionaryArray.from_arrays(idx_pa, pa.array(labels.tolist()), ordered=True)
                val_pa = pa.array(vals, mask=v_mask, type=pa.int32())
                schema = pa.schema(
                    [pa.field("k", dict_pa.type, metadata={"m": "1"}), pa.field("v", pa.int32())],
                    metadata={"tbl": "yes"},
                )
                pa_tbl = pa.Table.from_arrays([dict_pa, val_pa], schema=schema).slice(13, n - 29)
                exp_pa = ma.group_sum(pa_tbl, "k", "v", execution="cpu")
                before_unreg = _residency.stats["unregistered_imports"]
                got_pa = ma.group_sum(pa_tbl, "k", "v", execution="auto")
                self.assertEqual(_residency.stats["unregistered_imports"], before_unreg)
                self.assertEqual(got_pa.schema, exp_pa.schema)
                self.assertEqual(got_pa.to_pydict(), exp_pa.to_pydict())

                # Explicit execution="gpu" still executes on GPU.
                ctx = ma.get_context()
                if ctx.metal and dtype is np.int8:
                    b = ctx.counters()["gpu_operations"]
                    gpu_out = ma.group_sum(frame, "k", "v", execution="gpu", output="pandas")
                    self.assertGreater(ctx.counters()["gpu_operations"], b)
                    pd.testing.assert_frame_equal(gpu_out, expected, check_exact=True)

    def test_arrow_all_null_group_and_invalid_minus1(self):
        dict_arr = pa.DictionaryArray.from_arrays(pa.array([1, 0, None, 2], type=pa.int8()), ["a", "b", "c"])
        vals = pa.array([10, None, 99, None], type=pa.int32())
        tbl = pa.table({"k": dict_arr, "v": vals})
        self.assertEqual(ma.group_sum(tbl, "k", "v", execution="auto").to_pydict(), {"k": ["b", "a", "c"], "v": [10, 0, 0]})

        # Valid -1 index in Arrow DictionaryArray is invalid (not null).
        bad_dict = pa.DictionaryArray.from_arrays(pa.array([0, -1], type=pa.int8()), ["a", "b"], safe=False)
        bad_tbl = pa.table({"k": bad_dict, "v": pa.array([1, 2], type=pa.int32())})
        with self.assertRaises(ma.NativeError) as err:
            ma.group_sum(bad_tbl, "k", "v", execution="auto")
        self.assertEqual(err.exception.status, _ffi.EINVAL)

        # Duplicate dictionary labels raise ValueError.
        dup_dict = pa.DictionaryArray.from_arrays(pa.array([0, 1], type=pa.int8()), ["a", "a"])
        with self.assertRaises(ValueError):
            ma.group_sum(pa.table({"k": dup_dict, "v": pa.array([1, 2], type=pa.int32())}), "k", "v", execution="auto")

        # Empty table returns empty result.
        empty_df = pd.DataFrame({
            "k": pd.Categorical.from_codes(np.array([], dtype=np.int8), categories=["a", "b"]),
            "v": np.array([], dtype=np.int32),
        })
        self.assertEqual(ma.group_sum(empty_df, "k", "v", execution="auto").to_pydict(), {"k": [], "v": []})


class AutoPolicyF32GateTests(unittest.TestCase):
    def test_multi_op_pure_f32_routes_to_cpu_under_auto(self):
        ctx = ma.get_context()
        if not ctx.metal:
            self.skipTest("requires Metal context")
        rng = np.random.default_rng(42)
        n = 600_000  # >= 524,288
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        c = rng.standard_normal(n).astype(np.float32)
        tbl = ma.table({"a": a, "b": b, "c": c})

        # Single-op f32 (hits ma_project_bin_f32_v4) stays on GPU under AUTO.
        before = ctx.counters()["gpu_operations"]
        r1 = tbl.project({"z": ma.col("a") + ma.col("b")}, execution="auto")
        self.assertGreater(ctx.counters()["gpu_operations"], before)
        del r1

        # Multi-op pure-f32 matched by S3-f32 (ma_project_fused_f32_v4, single-chunk non-null <= 8 regs)
        # sets has_fast_f32_gpu_path and routes to GPU under AUTO.
        expr5 = ((ma.col("a") + ma.col("b")) * (ma.col("c") - ma.col("a")) + (ma.col("b") * ma.col("c"))) - ma.col("a")
        before = ctx.counters()["gpu_operations"]
        r_auto = tbl.project({"z": expr5}, execution="auto").to_arrow()
        self.assertGreater(ctx.counters()["gpu_operations"], before)
        r_cpu = tbl.project({"z": expr5}, execution="cpu").to_arrow()
        np.testing.assert_array_equal(
            r_auto["z"].to_numpy().view(np.uint32),
            r_cpu["z"].to_numpy().view(np.uint32),
        )

        # Multi-op pure-f32 NOT matched by S3-f32 (nullable input falls back to scalar bytecode VM)
        # still routes to CPU under AUTO (with MA_JIT=0 default).
        mask = np.zeros(n, dtype=bool)
        mask[7] = True
        tbl_null = ma.table({
            "a": pa.array(a, mask=mask),
            "b": pa.array(b),
            "c": pa.array(c),
        })
        before = ctx.counters()["gpu_operations"]
        rn_auto = tbl_null.project({"z": expr5}, execution="auto").to_arrow()
        self.assertEqual(ctx.counters()["gpu_operations"], before)

        # Explicit GPU still executes on GPU and matches bit-for-bit.
        before = ctx.counters()["gpu_operations"]
        rn_gpu = tbl_null.project({"z": expr5}, execution="gpu").to_arrow()
        self.assertGreater(ctx.counters()["gpu_operations"], before)
        np.testing.assert_array_equal(rn_auto["z"].is_null().to_numpy(), rn_gpu["z"].is_null().to_numpy())
        valid = ~mask
        np.testing.assert_array_equal(
            rn_auto["z"].to_numpy(zero_copy_only=False)[valid].view(np.uint32),
            rn_gpu["z"].to_numpy(zero_copy_only=False)[valid].view(np.uint32),
        )


class S1cParallelMaterializeAndU32SortTests(unittest.TestCase):
    def test_parallel_small_struct_and_fixed_float_materialize(self):
        rng = np.random.default_rng(99)
        n = 750_000  # ~3 MiB per i32/f32 column (< 8 MiB each, total > 20 MiB)
        mask = (rng.integers(0, 10, size=n) == 0)
        s_full = pa.array([f"s{i % 97}" for i in range(n + 5)], type=pa.string()).slice(5, n)
        f64_big = rng.standard_normal(1_200_000)  # > 8 MiB f64 triggers extended gpu_key_snapshot
        struct_arr = pa.StructArray.from_arrays(
            [
                pa.array(rng.integers(-1000, 1000, size=n, dtype=np.int32), mask=mask).slice(3, n - 3),
                pa.array(rng.standard_normal(n).astype(np.float32)).slice(3, n - 3),
                pa.array(rng.standard_normal(n).astype(np.float32), mask=mask).slice(3, n - 3),
                pa.array(rng.standard_normal(n).astype(np.float64)).slice(3, n - 3),
                s_full.slice(3, n - 3),
            ],
            names=["c_i32", "c_f32", "c_f32_n", "c_f64", "c_str"],
        )
        col = ma.column(struct_arr)
        roundtrip = col.to_arrow()
        self.assertTrue(roundtrip.equals(struct_arr))

        big_col = ma.column(pa.array(f64_big))
        np.testing.assert_array_equal(big_col.to_arrow().to_numpy().view(np.uint64), f64_big.view(np.uint64))

    def test_u32_sorted_rows_factorize_and_csr_parity(self):
        ctx = ma.get_context()
        if not ctx.metal:
            self.skipTest("requires Metal context")
        rng = np.random.default_rng(2026)
        n = 40_000
        k1 = pa.array(rng.integers(0, 50, size=n, dtype=np.int64))
        k2_vals = rng.choice([-0.0, 0.0, 1.5, -2.5, np.nan, 4.0], size=n)
        k2_null = (rng.integers(0, 12, size=n) == 0)
        k2 = pa.array(k2_vals, mask=k2_null)
        v = pa.array(rng.integers(-100, 100, size=n, dtype=np.int64))

        # Both missing == 0 (collect_csr_direct) and missing > 0 (compact_csr).
        for drop_nulls in (True, False):
            for order in ("first", "sorted"):
                tbl = pa.table({"k1": k1, "k2": k2 if drop_nulls else pa.array(k2_vals), "v": v})
                g_cpu = ma.group_aggregate(
                    tbl, ["k1", "k2"], {"s": ("v", "sum"), "c": ("*", "count_all")},
                    order=order, drop_null_keys=drop_nulls, execution="cpu",
                )
                g_gpu = ma.group_aggregate(
                    tbl, ["k1", "k2"], {"s": ("v", "sum"), "c": ("*", "count_all")},
                    order=order, drop_null_keys=drop_nulls, execution="gpu",
                )
                self.assertEqual(g_gpu.column_names, g_cpu.column_names)
                np.testing.assert_array_equal(g_gpu["k1"].to_numpy(), g_cpu["k1"].to_numpy())
                np.testing.assert_array_equal(g_gpu["k2"].is_null().to_numpy(), g_cpu["k2"].is_null().to_numpy())
                np.testing.assert_array_equal(
                    g_gpu["k2"].to_numpy(zero_copy_only=False),
                    g_cpu["k2"].to_numpy(zero_copy_only=False),
                )
                np.testing.assert_array_equal(g_gpu["s"].to_numpy(), g_cpu["s"].to_numpy())
                np.testing.assert_array_equal(g_gpu["c"].to_numpy(), g_cpu["c"].to_numpy())

        # Singleton identity path (G == count, missing == 0).
        uniq_tbl = pa.table({
            "k1": pa.array(np.arange(n, dtype=np.int64)[::-1]),
            "k2": pa.array(np.arange(n, dtype=np.int32)),
            "v": v,
        })
        self.assertEqual(
            ma.group_aggregate(uniq_tbl, ["k1", "k2"], {"s": ("v", "sum")}, order="first", execution="gpu").to_pydict(),
            ma.group_aggregate(uniq_tbl, ["k1", "k2"], {"s": ("v", "sum")}, order="first", execution="cpu").to_pydict(),
        )

    def test_s1d_all_null_categorical_group_sum(self):
        import pandas as pd
        from metal_arrow import relational as rel

        for label, labels in (("card0", pa.array([], type=pa.string())), ("card3", pa.array(["a", "b", "c"]))):
            pt = pa.table({
                "k": pa.DictionaryArray.from_arrays(pa.array([None, None, None], type=pa.int8()), labels),
                "v": pa.array([10, 20, 30], type=pa.int32()),
            })
            with self.subTest(kind="arrow", case=label):
                exp = rel.group_sum(pt, "k", "v", execution="cpu")
                got = rel.group_sum(pt, "k", "v", execution="auto")
                self.assertEqual(got.num_rows, 0)
                self.assertTrue(got.equals(exp))

        for label, cats in (("card0", pd.Index([], dtype=object)), ("card3", ["a", "b", "c"])):
            df = pd.DataFrame({
                "k": pd.Categorical.from_codes(np.array([-1, -1], dtype=np.int8), categories=cats),
                "v": np.array([10, 20], dtype=np.int32),
            })
            for out in ("arrow", "pandas"):
                with self.subTest(kind="pandas", case=label, out=out):
                    exp = rel.group_sum(df, "k", "v", execution="cpu", output=out)
                    got = rel.group_sum(df, "k", "v", execution="auto", output=out)
                    self.assertTrue(got.equals(exp))


if __name__ == "__main__":
    unittest.main()
