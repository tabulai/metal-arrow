"""End-to-end Python API tests for the 4 orthogonal ABI v1 operator families."""
from decimal import Decimal
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import ctypes as c
import metal_arrow as ma
from metal_arrow import _ffi as f, _join


def routes():
    return ("cpu", "gpu") if ma.get_context().metal else ("cpu",)


class AbiV1PythonApiTests(unittest.TestCase):
    def test_project_dag_arithmetic_comparisons_and_kleene_logic(self):
        table = pa.table({
            "x": pa.chunked_array([[10, -4], [None, 7]], type=pa.int32()),
            "y": pa.chunked_array([[2, 5], [3, 0]], type=pa.int32()),
            "z": pa.chunked_array([[5.0, -2.0], [None, 3.5]], type=pa.float32()),
            "f": pa.chunked_array([[True, False], [None, None]], type=pa.bool_()),
            "g": pa.chunked_array([[None, None], [True, False]], type=pa.bool_()),
        }).replace_schema_metadata({b"tag": b"v1"})

        exprs = {
            "pass_x": "x",
            "sum_plus_1": (("+", "x", "y"), "+", 1),
            "neg_x": ("neg", "x"),
            "widen_x": ("cast_int64", "x"),
            "f32_double": ("z", "+", "z"),
            "x_is_null": ("is_null", "x"),
            "gt_five": ("x", ">", 5),
            "kleene_and": ("f", "&", "g"),
            "kleene_or": ("f", "|", "g"),
        }
        for route in routes():
            out = ma.project(table, exprs, execution=route)
            self.assertEqual(out.schema.metadata, {b"tag": b"v1"})
            self.assertEqual(out["pass_x"].to_pylist(), [10, -4, None, 7])
            self.assertEqual(out["sum_plus_1"].to_pylist(), [13, 2, None, 8])
            self.assertEqual(out["neg_x"].to_pylist(), [-10, 4, None, -7])
            self.assertEqual(out["widen_x"].to_pylist(), [10, -4, None, 7])
            self.assertEqual(out["f32_double"].to_pylist(), [10.0, -4.0, None, 7.0])
            self.assertEqual(out["x_is_null"].to_pylist(), [False, False, True, False])
            self.assertEqual(out["gt_five"].to_pylist(), [True, False, None, True])
            # Kleene 3VL: False & None -> False; True | None -> True.
            self.assertEqual(out["kleene_and"].to_pylist(), [None, False, None, False])
            self.assertEqual(out["kleene_or"].to_pylist(), [True, None, True, None])

            # Division by zero: checked raises NativeError(EINVAL); wrap emits None!
            with self.assertRaises(ma.NativeError) as err:
                ma.project(table, {"q": ("x", "/", "y")}, overflow="checked", execution=route)
            self.assertEqual(err.exception.status, f.EINVAL)
            wrapped = ma.project(table, {"q": ("x", "/", "y")}, overflow="wrap", execution=route)
            self.assertEqual(wrapped["q"].to_pylist(), [5, 0, None, None])

            # Bit-exact float64 arithmetic runs on both CPU and GPU.
            f64_out = ma.project(table, {"as_f64": (("cast_float64", "x"), "/", 2.0)}, execution=route)
            self.assertEqual(f64_out["as_f64"].to_pylist(), [5.0, -2.0, None, 3.5])

    def test_top_k_global_and_grouped_multi_key_and_null_flags(self):
        fw_table = pa.table({
            "dept": pa.array([10, 20, 10, 10, 20, None, 10], pa.int32()),
            "score": pa.array([80.0, 95.0, 95.0, np.nan, 70.0, 99.0, 95.0], pa.float64()),
            "emp": pa.array([1, 2, 3, 4, 5, 6, 7], pa.int32()),
        })
        for route in routes():
            # Global top-3 descending score, tie-broken by ascending emp, dropping NaN/null order.
            g_top = ma.top_k(fw_table, 3, [("score", "desc"), ("emp", "asc")], execution=route)
            self.assertEqual(g_top["emp"].to_pylist(), [6, 2, 3])

            # Grouped top-2 by dept (dropping null keys & NaN order), sorted group order.
            grp = ma.top_k(fw_table, 2, [("score", "desc")], by="dept", group_order="sorted", execution=route)
            self.assertEqual(grp["dept"].to_pylist(), [10, 10, 20, 20])
            self.assertEqual(grp["emp"].to_pylist(), [3, 7, 2, 5])

            # Retain null keys when drop_null_keys=False; k=0 returns 0 rows keeping schema.
            with_null_key = ma.top_k(
                fw_table, 1, [("score", "desc")], by="dept", drop_null_keys=False, group_order="first", execution=route
            )
            self.assertEqual(with_null_key["dept"].to_pylist(), [10, 20, None])
            self.assertEqual(with_null_key["emp"].to_pylist(), [3, 2, 6])

            zero = ma.top_k(fw_table, 0, "score", by="dept", execution=route)
            self.assertEqual(zero.num_rows, 0)
            self.assertEqual(zero.column_names, fw_table.column_names)

        # String-typed columns work on CPU/auto and refuse forced GPU selection with ENOTSUP.
        str_table = pa.table({
            "dept": ["eng", "sales", "eng", None],
            "score": [80.0, 95.0, 90.0, 99.0],
        })
        str_top = ma.top_k(str_table, 1, [("score", "desc")], by="dept", execution="cpu")
        self.assertEqual(str_top.to_pydict(), {"dept": ["eng", "sales"], "score": [90.0, 95.0]})
        if ma.get_context().metal:
            with self.assertRaises(ma.NativeError) as err:
                ma.top_k(str_table, 1, [("score", "desc")], by="dept", execution="gpu")
            self.assertEqual(err.exception.status, f.ENOTSUP)

    def test_group_aggregate_all_ops_global_and_null_key_retention(self):
        table = pa.table({
            "g": ["b", "a", "b", None, "a", "b", "c"],
            "x": pa.array([10, 4, 20, 99, None, 30, None], pa.int32()),
            "y": pa.array([2, 8, 4, 99, 10, 6, 1], pa.int32()),
        })
        plan = {
            "n_all": ("*", "count_all"),
            "n_x": ("x", "count"),
            "sum_x": ("x", "sum"),
            "min_x": ("x", "min"),
            "max_x": ("x", "max"),
            "mean_x": ("x", "mean"),
            "var_x": ("x", "var"),
            "std_x": ("x", "std"),
            "med_x": ("x", "median"),
            "first_x": ("x", "first"),
            "last_x": ("x", "last"),
            "cov_xy": ("x", "y", "cov"),
            "corr_xy": ("x", "y", "corr"),
            "r2_xy": ("x", "y", "r2"),
        }
        for route in routes():
            res = ma.group_aggregate(table, "g", plan, order="sorted", drop_null_keys=False, execution=route)
            self.assertEqual(res["g"].to_pylist(), ["a", "b", "c", None])
            self.assertEqual(res["n_all"].to_pylist(), [2, 3, 1, 1])
            self.assertEqual(res["n_x"].to_pylist(), [1, 3, 0, 1])
            self.assertEqual(res["sum_x"].to_pylist(), [4, 60, 0, 99])
            self.assertEqual(res["min_x"].to_pylist(), [4, 10, None, 99])
            self.assertEqual(res["max_x"].to_pylist(), [4, 30, None, 99])
            self.assertEqual(res["first_x"].to_pylist(), [4, 10, None, 99])
            self.assertEqual(res["last_x"].to_pylist(), [4, 30, None, 99])
            # For group 'b': x=[10, 20, 30], y=[2, 4, 6] -> perfect linear correlation 1.0!
            np.testing.assert_allclose(res["var_x"][1].as_py(), 100.0, rtol=1e-14)
            np.testing.assert_allclose(res["std_x"][1].as_py(), 10.0, rtol=1e-14)
            np.testing.assert_allclose(res["cov_xy"][1].as_py(), 20.0, rtol=1e-14)
            np.testing.assert_allclose(res["corr_xy"][1].as_py(), 1.0, rtol=1e-14)
            np.testing.assert_allclose(res["r2_xy"][1].as_py(), 1.0, rtol=1e-14)

            # Global aggregation (by=None) emits 1 summary row even on an empty table!
            glob = ma.group_aggregate(table, None, {"rows": ("*", "size"), "tot": ("x", "sum")}, execution=route)
            self.assertEqual(glob.to_pydict(), {"rows": [7], "tot": [163]})
            empty_glob = ma.group_aggregate(
                table.slice(0, 0), None,
                {"rows": ("*", "size"), "tot": ("x", "sum"), "lo": ("x", "min")},
                execution=route,
            )
            self.assertEqual(empty_glob.to_pydict(), {"rows": [0], "tot": [0], "lo": [None]})

    def test_join_inner_left_semi_anti_one_to_many_and_multi_key(self):
        ctx = ma.get_context()
        left = pa.table({
            "k1": pa.array([1, 1, 2, None], pa.int32()),
            "k2": pa.array([10, 20, 10, 10], pa.int32()),
            "lv": pa.array([100, 200, 300, 400], pa.int32()),
        })
        right = pa.table({
            "rk1": pa.array([1, 1, None, 3], pa.int32()),
            "rk2": pa.array([10, 10, 10, 30], pa.int32()),
            "lv": pa.array([7, 8, 9, 10], pa.int32()),
        })
        for route in routes():
            before = ctx.counters()["gpu_dispatches"]
            # 1:N inner join with null_keys='never'
            inner = ma.join(
                left, right, on=["k1", "k2"], right_on=["rk1", "rk2"],
                how="inner", null_keys="never", uniqueness="any", execution=route
            )
            self.assertEqual(inner.to_pydict(), {
                "k1": [1, 1], "k2": [10, 10], "lv_x": [100, 100], "lv_y": [7, 8]
            })

            # 1:N left join with null_keys='match'
            left_m = ma.join(
                left, right, on=["k1", "k2"], right_on=["rk1", "rk2"],
                how="left", null_keys="match", uniqueness="any", execution=route
            )
            self.assertEqual(left_m.to_pydict(), {
                "k1": [1, 1, 1, 2, None],
                "k2": [10, 10, 20, 10, 10],
                "lv_x": [100, 100, 200, 300, 400],
                "lv_y": [7, 8, None, None, 9],
            })

            # Semi and anti joins return left's schema and rows in order without duplicating 1:N matches.
            semi = ma.join(
                left, right, on=["k1", "k2"], right_on=["rk1", "rk2"],
                how="semi", null_keys="never", execution=route
            )
            self.assertEqual(semi.to_pydict(), {"k1": [1], "k2": [10], "lv": [100]})

            anti = ma.join(
                left, right, on=["k1", "k2"], right_on=["rk1", "rk2"],
                how="anti", null_keys="never", execution=route
            )
            self.assertEqual(anti.to_pydict(), {
                "k1": [1, 2, None], "k2": [20, 10, 10], "lv": [200, 300, 400]
            })
            after = ctx.counters()["gpu_dispatches"]
            if route == "gpu":
                self.assertGreater(after, before)
            else:
                self.assertEqual(after, before)

            # max_output_rows guard raises NativeError(EOVERFLOW).
            with self.assertRaises(ma.NativeError) as err:
                ma.join(left, right, on=["k1", "k2"], right_on=["rk1", "rk2"], max_output_rows=1, execution=route)
            self.assertEqual(err.exception.status, f.EOVERFLOW)

    def test_join_gpu_wide_multi_key_float_decimal_and_nested_payloads(self):
        ctx = ma.get_context()
        left = pa.table({
            "a": pa.array([10, 10, 20, 30, None, 40], pa.int64()),
            "b": pa.array([100, 100, 200, 300, 500, 400], pa.int64()),
            "f": pa.array([-0.0, np.nan, 1.5, 2.5, 0.0, -0.0], pa.float64()),
            "l_str": pa.array(["p0", "p1", None, "p3", "p4", "p5"], pa.string()),
            "l_lst": pa.array([[1, 2], [3], None, [], [4, None], [5]], pa.list_(pa.int32())),
        })
        right = pa.table({
            "a": pa.array([10, 10, 10, 20, None, 40], pa.int64()),
            "b": pa.array([100, 100, 100, 200, 500, 400], pa.int64()),
            "f": pa.array([0.0, 0.0, np.nan, 1.5, -0.0, 0.0], pa.float64()),
            "r_str": pa.array(["r0a", "r0b", "r_nan", None, "r_null", "r40"], pa.string()),
            "r_lst": pa.array([[10], [20, 30], [99], [40], None, [50]], pa.list_(pa.int32())),
        })
        right_unique = pa.table({
            "a": pa.array([10, 10, 20, None], pa.int64()),
            "b": pa.array([100, 100, 200, 500], pa.int64()),
            "f": pa.array([0.0, np.nan, 1.5, 0.0], pa.float64()),
            "r_str": pa.array(["u0", "u_nan", "u15", "u_null"], pa.string()),
            "r_lst": pa.array([[10], [99], [40], None], pa.list_(pa.int32())),
        })

        def _buf_sig(arr):
            return (
                arr.type,
                len(arr),
                arr.null_count,
                [bytes(b) if b is not None else None for b in arr.buffers()],
                [_buf_sig(arr.field(i)) for i in range(arr.type.num_fields)]
                if pa.types.is_struct(arr.type)
                else ([_buf_sig(arr.values)] if pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) else []),
            )

        def _assert_tables_exact(t1, t2):
            self.assertTrue(t1.schema.equals(t2.schema, check_metadata=True))
            self.assertEqual(t1.num_rows, t2.num_rows)
            for i in range(t1.num_columns):
                c1 = t1.column(i).combine_chunks()
                c2 = t2.column(i).combine_chunks()
                self.assertEqual(_buf_sig(c1), _buf_sig(c2))

        for how in ("inner", "left", "semi", "anti"):
            for null_keys in ("match", "never"):
                cpu_any = ma.join(
                    left, right, on=["a", "b", "f"],
                    how=how, null_keys=null_keys, uniqueness="any", execution="cpu",
                )
                cpu_uniq = ma.join(
                    left, right_unique, on=["a", "b", "f"],
                    how=how, null_keys=null_keys, uniqueness="build_unique", execution="cpu",
                )
                if ctx.metal:
                    before = ctx.counters()["gpu_dispatches"]
                    gpu_any = ma.join(
                        left, right, on=["a", "b", "f"],
                        how=how, null_keys=null_keys, uniqueness="any", execution="gpu",
                    )
                    mid = ctx.counters()["gpu_dispatches"]
                    gpu_uniq = ma.join(
                        left, right_unique, on=["a", "b", "f"],
                        how=how, null_keys=null_keys, uniqueness="build_unique", execution="gpu",
                    )
                    after = ctx.counters()["gpu_dispatches"]
                    self.assertGreater(mid, before)
                    self.assertGreater(after, mid)
                    _assert_tables_exact(cpu_any, gpu_any)
                    _assert_tables_exact(cpu_uniq, gpu_uniq)

        # Decimal128 + string multi-key 1:N join across CPU and GPU routes.
        dec_t = pa.decimal128(28, 6)
        dec_left = pa.table({
            "d": pa.array([Decimal("12345.678900"), Decimal("-0.000001"), None, Decimal("99.000000")], dec_t),
            "s": pa.array(["alpha", "beta", "alpha", "gamma"], pa.string()),
            "id": pa.array([0, 1, 2, 3], pa.int32()),
        })
        dec_right = pa.table({
            "d": pa.array([Decimal("12345.678900"), Decimal("12345.678900"), None, Decimal("-0.000001")], dec_t),
            "s": pa.array(["alpha", "alpha", "alpha", "beta"], pa.string()),
            "tag": pa.array(["m1", "m2", "m_null", "m_neg"], pa.string()),
        })
        cpu_dec = ma.join(
            dec_left, dec_right, on=["d", "s"], how="left", null_keys="match", uniqueness="any", execution="cpu"
        )
        self.assertEqual(cpu_dec["tag"].to_pylist(), ["m1", "m2", "m_neg", "m_null", None])
        if ctx.metal:
            before = ctx.counters()["gpu_dispatches"]
            gpu_dec = ma.join(
                dec_left, dec_right, on=["d", "s"], how="left", null_keys="match", uniqueness="any", execution="gpu"
            )
            self.assertGreater(ctx.counters()["gpu_dispatches"], before)
            self.assertTrue(cpu_dec.equals(gpu_dec, check_metadata=True))

    def test_pandas_left_join_writable_right_indexer_lease(self):
        ctx = ma.get_context()
        probe = pa.chunked_array([[30, 99, None], [10, 30]], type=pa.int64())
        build = pa.chunked_array([[10, None, 30, 40]], type=pa.int64())

        def run_writable_right_indexer(left_ca, right_ca, *, exec_mode=None):
            route = f.GPU if (exec_mode is None and ctx.metal) else f.CPU
            l_tbl = ma.from_arrow(pa.table({"k": left_ca}), context=ctx)
            r_tbl = ma.from_arrow(pa.table({"k": right_ca}), context=ctx)
            lk = (c.c_int64 * 1)(0)
            rk = (c.c_int64 * 1)(0)
            jopts = f.JoinOptions(
                c.sizeof(f.JoinOptions),
                f.ARROW_ABI_VERSION,
                f.JOIN_LEFT,
                f.NULL_KEYS_MATCH,
                f.JOIN_BUILD_UNIQUE,
                f.JOIN_WRITABLE_RIGHT_INDEXER,
                0,
                (c.c_uint64 * 2)(0, 0),
            )
            lease = (c.c_void_p * 1)()
            out_rows = c.c_int64(0)
            ctx.check(
                ctx.lib.ma_table_join_writable(
                    ctx.handle,
                    l_tbl._handle,
                    r_tbl._handle,
                    lk,
                    rk,
                    1,
                    b"_x",
                    b"_y",
                    c.byref(jopts),
                    route,
                    None,
                    lease,
                    1,
                    c.byref(out_rows),
                )
            )
            try:
                return _join._writable_numpy(ctx, lease[0], np.intp, out_rows.value)
            finally:
                ctx.lib.ma_writable_buffer_release(lease[0])

        with mock.patch.object(ctx, "export_column", side_effect=AssertionError("export_column must not be called")):
            right_idx = run_writable_right_indexer(probe, build)

        self.assertEqual(right_idx.dtype, np.dtype(np.intp))
        self.assertTrue(right_idx.flags.writeable)
        np.testing.assert_array_equal(right_idx, np.array([2, -1, 1, 0, 2], dtype=np.intp))

        # Mutating the returned writable indexer in place works cleanly.
        right_idx[1] = 3
        self.assertEqual(int(right_idx[1]), 3)

        # 0-row probe returns empty writable np.intp array cleanly.
        empty_probe = pa.chunked_array([pa.array([], type=pa.int64())], type=pa.int64())
        empty_idx = run_writable_right_indexer(empty_probe, build)
        self.assertEqual(len(empty_idx), 0)
        self.assertEqual(empty_idx.dtype, np.dtype(np.intp))

        # Duplicate build keys raise NativeError(MA_ENOTSUP, "... left lookup requires unique build keys").
        dup_build = pa.chunked_array([[10, 30, 10]], type=pa.int64())
        with self.assertRaises(ma.NativeError) as err:
            run_writable_right_indexer(probe, dup_build)
        self.assertEqual(err.exception.status, f.ENOTSUP)
        self.assertIn("left lookup requires unique build keys", str(err.exception))

    def test_phase4_expr_dsl_cse_if_else_coalesce_and_casts(self):
        from metal_arrow import relational as rel

        table = pa.table({
            "x": pa.chunked_array([[10, -4], [None, 2**40]], type=pa.int64()),
            "y": pa.chunked_array([[2, 0], [3, 4]], type=pa.int64()),
            "fb": pa.chunked_array([[99, 88], [77, 66]], type=pa.int64()),
            "flag": pa.chunked_array([[True, False], [None, True]], type=pa.bool_()),
        })

        # Common-subexpression elimination memoizes repeated Expr subtrees.
        shared = (ma.col("x") + ma.col("y")) * 3
        combined = shared - shared
        index_by_name = {n: i for i, n in enumerate(table.column_names)}
        nodes: list = []
        memo: dict = {}
        rel._compile_expr(combined, index_by_name.__getitem__, nodes, memo)
        self.assertEqual(len(nodes), 6)  # col(x), col(y), x+y, lit(3), (x+y)*3, sub(self, self)

        exprs = {
            "guarded_div": ma.if_else(ma.col("y") != 0, ma.col("x") / ma.col("y"), 0),
            "coal_non_null": ma.coalesce(ma.col("x"), ma.col("fb"), 0),
            "bool_from_y": ma.col("y").cast_bool(),
            "f32_from_y": ma.col("y").cast_float32(),
            "lit_true": ma.lit(True),
            "inv_flag": ~ma.col("flag"),
            "valid_x": ma.col("x").is_valid(),
        }
        for route in routes():
            out = ma.project(table, exprs, overflow="checked", execution=route)
            self.assertEqual(out["guarded_div"].to_pylist(), [5, 0, None, 2**38])
            self.assertEqual(out["coal_non_null"].to_pylist(), [10, -4, 77, 2**40])
            self.assertFalse(out.schema.field("coal_non_null").nullable)
            self.assertEqual(out["bool_from_y"].to_pylist(), [True, False, True, True])
            self.assertEqual(out["f32_from_y"].to_pylist(), [2.0, 0.0, 3.0, 4.0])
            self.assertEqual(out["lit_true"].to_pylist(), [True, True, True, True])
            self.assertEqual(out["inv_flag"].to_pylist(), [False, True, None, False])
            self.assertEqual(out["valid_x"].to_pylist(), [True, True, False, True])

            # Narrowing cast_int32 raises EOVERFLOW on overflow in checked mode, wraps in wrap mode.
            with self.assertRaises(ma.NativeError) as err:
                ma.project(table, {"i32": ma.col("x").cast_int32()}, overflow="checked", execution=route)
            self.assertEqual(err.exception.status, f.EOVERFLOW)
            wrapped = ma.project(table, {"i32": ma.col("x").cast_int32()}, overflow="wrap", execution=route)
            self.assertEqual(wrapped["i32"].to_pylist(), [10, -4, None, 0])

    def test_phase4_ieee754_float64_and_float32_bitwise_parity(self):
        ctx = ma.get_context()
        a64 = [
            0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324,
            2.2250738585072014e-308, 1.7976931348623157e308,
            float("inf"), float("-inf"), float("nan"), None,
        ]
        b64 = [
            -0.0, 0.0, 3.0, 7.0, 5e-324, 2.0,
            0.5, 2.0,
            float("-inf"), 0.0, 1.0, 2.0,
        ]
        a32 = np.array([0.0, -0.0, 1.0, -1.0, 1.4e-45, 1.17549435e-38, 3.4028235e38, np.inf, -np.inf, np.nan, 5.0, 9.0], dtype=np.float32)
        b32 = np.array([-0.0, 0.0, 3.0, 7.0, 2.0, 0.5, 2.0, -np.inf, 0.0, 1.0, 0.0, -3.0], dtype=np.float32)
        big_i64 = [0, 1, -1, (1 << 53) + 1, (1 << 53) + 3, -(1 << 62) - 7, (1 << 63) - 1, -(1 << 63), 42, -42, 7, None]
        big_u64 = [0, 1, (1 << 53) + 1, (1 << 53) + 3, (1 << 63) + 5, (1 << 64) - 1, 99, 100, 101, 102, 103, None]

        tbl = pa.table({
            "a64": pa.array(a64, type=pa.float64()),
            "b64": pa.array(b64, type=pa.float64()),
            "a32": pa.array(a32, type=pa.float32()),
            "b32": pa.array(b32, type=pa.float32()),
            "i64": pa.array(big_i64, type=pa.int64()),
            "u64": pa.array(big_u64, type=pa.uint64()),
        })
        exprs = {
            "add64": ma.col("a64") + ma.col("b64"),
            "sub64": ma.col("a64") - ma.col("b64"),
            "mul64": ma.col("a64") * ma.col("b64"),
            "div64": ma.col("a64") / ma.col("b64"),
            "add32": ma.col("a32") + ma.col("b32"),
            "sub32": ma.col("a32") - ma.col("b32"),
            "mul32": ma.col("a32") * ma.col("b32"),
            "div32": ma.col("a32") / ma.col("b32"),
            "to32": ma.col("a64").cast_float32(),
            "i64_f64": ma.col("i64").cast_float64(),
            "u64_f64": ma.col("u64").cast_float64(),
            "i64_f32": ma.col("i64").cast_float32(),
            "u64_f32": ma.col("u64").cast_float32(),
        }
        cpu_out = ma.project(tbl, exprs, execution="cpu")
        if ctx.metal:
            before = ctx.counters()
            gpu_out = ma.project(tbl, exprs, execution="gpu")
            after = ctx.counters()
            self.assertEqual(after["gpu_command_buffers"] - before["gpu_command_buffers"], 1)
            self.assertEqual(after["gpu_dispatches"] - before["gpu_dispatches"], 1)
            for i in range(cpu_out.num_columns):
                c_cpu = cpu_out.column(i).combine_chunks()
                c_gpu = gpu_out.column(i).combine_chunks()
                self.assertEqual(c_cpu.null_count, c_gpu.null_count)
                self.assertEqual(
                    [bytes(b) if b is not None else None for b in c_cpu.buffers()],
                    [bytes(b) if b is not None else None for b in c_gpu.buffers()],
                )

    def test_phase4_is_null_is_valid_all_arrow_layouts(self):
        tbl = pa.table({
            "s": pa.array(["hi", None, "", "ok"], type=pa.string()),
            "bin": pa.array([b"ab", None, b"", b"x"], type=pa.large_binary()),
            "lst": pa.array([[1, 2], None, [], [3]], type=pa.list_(pa.int32())),
            "flst": pa.array([[1, 2], None, [3, 4], [5, 6]], type=pa.list_(pa.int32(), 2)),
            "st": pa.array([{"a": 1}, None, {"a": None}, {"a": 2}], type=pa.struct([("a", pa.int32())])),
            "nl": pa.nulls(4),
            "dc": pa.DictionaryArray.from_arrays(
                pa.array([0, None, 1, 0], type=pa.int8()),
                pa.array(["x", "y"], type=pa.string()),
            ),
        })
        exprs = {}
        for name in tbl.column_names:
            exprs[f"{name}_null"] = ma.col(name).is_null()
            exprs[f"{name}_valid"] = ma.col(name).is_valid()
        for route in routes():
            out = ma.project(tbl, exprs, execution=route)
            for name in ("s", "bin", "lst", "flst", "st", "dc"):
                self.assertEqual(out[f"{name}_null"].to_pylist(), [False, True, False, False])
                self.assertEqual(out[f"{name}_valid"].to_pylist(), [True, False, True, True])
            self.assertEqual(out["nl_null"].to_pylist(), [True, True, True, True])
            self.assertEqual(out["nl_valid"].to_pylist(), [False, False, False, False])

    def test_phase4_filter_expr_and_count_expr(self):
        ctx = ma.get_context()
        tbl = pa.table({
            "x": pa.chunked_array([[10, -4, 7], [None, 20, 0]], type=pa.int32()),
            "y": pa.chunked_array([[2.0, 5.0, -1.0], [3.0, 4.0, 1.0]], type=pa.float64()),
            "tag": pa.chunked_array([["a", "b", "c"], ["d", None, "f"]], type=pa.string()),
        })
        pred = (ma.col("x").cast_float64() + ma.col("y") > 8.0) & ma.col("tag").is_valid()

        for route in routes():
            dropped = ma.filter_expr(tbl, pred, null_selection="drop", execution=route)
            self.assertEqual(dropped.to_pydict(), {
                "x": [10],
                "y": [2.0],
                "tag": ["a"],
            })
            emitted = ma.filter_expr(tbl, pred, null_selection="emit_null", execution=route)
            self.assertEqual(emitted.to_pydict(), {
                "x": [10, None],
                "y": [2.0, None],
                "tag": ["a", None],
            })
            self.assertEqual(ma.count_expr(tbl, pred, execution=route), 1)
            self.assertEqual(ma.count_expr(tbl, ma.col("x") >= 7, execution=route), 3)

        # Pandas DataFrame round-trip through filter_expr & count_expr.
        pdf = pd.DataFrame({"a": [1, 5, 10, 2], "b": [10, 20, 30, 40]})
        f_pdf = ma.filter_expr(pdf, (ma.col("a") * 4) >= ma.col("b"), output="pandas")
        self.assertIsInstance(f_pdf, pd.DataFrame)
        self.assertEqual(f_pdf["a"].tolist(), [5, 10])
        self.assertEqual(ma.count_expr(pdf, (ma.col("a") * 4) >= ma.col("b")), 2)

        # Non-nullable schema field rejects EMIT_NULL when predicate evaluates to null.
        non_null_schema = pa.schema([
            pa.field("x", pa.int32(), nullable=True),
            pa.field("req", pa.int32(), nullable=False),
        ])
        strict_tbl = pa.Table.from_arrays(
            [pa.array([10, None, 3], pa.int32()), pa.array([1, 2, 3], pa.int32())],
            schema=non_null_schema,
        )
        for route in routes():
            with self.assertRaises(ma.NativeError) as err:
                ma.filter_expr(strict_tbl, ma.col("x") > 5, null_selection="emit_null", execution=route)
            self.assertEqual(err.exception.status, f.EINVAL)

        # Single-chunk fixed-width GPU filter_expr executes in 2 CBs; count_expr in 1 CB.
        if ctx.metal:
            fw = pa.table({
                "x": pa.array([1, 2, 3, 4, 5, 6], type=pa.int64()),
                "y": pa.array([10.0, 2.0, 30.0, 1.0, 50.0, 0.0], type=pa.float64()),
            })
            c0 = ctx.counters()
            _ = ma.filter_expr(fw, ma.col("x").cast_float64() + ma.col("y") > 15.0, execution="gpu")
            c1 = ctx.counters()
            self.assertEqual(c1["gpu_command_buffers"] - c0["gpu_command_buffers"], 2)
            cnt = ma.count_expr(fw, ma.col("x").cast_float64() + ma.col("y") > 15.0, execution="gpu")
            c2 = ctx.counters()
            self.assertEqual(cnt, 2)
            self.assertEqual(c2["gpu_command_buffers"] - c1["gpu_command_buffers"], 1)

    def test_single_key_unique_semi_anti_with_right_payloads_and_overflow(self):
        # Regression: try_plan_fused_inner must NOT append right_payloads for SEMI/ANTI
        # (previously caused out-of-bounds read on out_schema->children / GPU OOB on ANTI).
        ctx = ma.get_context()
        if not ctx.metal:
            self.skipTest("Metal backend unavailable")
        for kt in (pa.int32(), pa.int64()):
            left = pa.table({
                "k": pa.array([0, 1, 2, 3, 4, 5, -1, 100] * 16, type=kt),
                "lv": pa.array(np.arange(128, dtype=np.int64), type=pa.int64()),
            })
            right_fw = pa.table({
                "k": pa.array([1, 3, 5, 7, 9], type=kt),
                "rv1": pa.array([10, 20, 30, 40, 50], type=pa.int64()),
                "rv2": pa.array([1.5, 2.5, 3.5, 4.5, 5.5], type=pa.float64()),
            })
            right_str = pa.table({
                "k": pa.array([1, 3, 5, 7], type=kt),
                "rs": pa.array(["a", None, "c", "d"], type=pa.string()),
            })
            right_null = pa.table({
                "k": pa.array([1, None, 5], type=kt),
                "rv": pa.array([10, 20, 30], type=pa.int64()),
            })
            right_empty = pa.table({
                "k": pa.array([], type=kt),
                "rv": pa.array([], type=pa.int64()),
            })
            left_null = pa.table({
                "k": pa.array([1, None, 2, 5, None] * 10, type=kt),
                "lv": pa.array(np.arange(50, dtype=np.int64), type=pa.int64()),
            })
            for L, R in ((left, right_fw), (left, right_str), (left, right_null),
                         (left, right_empty), (left_null, right_fw), (left_null, right_null)):
                for how in ("semi", "anti"):
                    for nk in ("never", "match"):
                        g = ma.join(L, R, on="k", how=how, uniqueness="build_unique",
                                    null_keys=nk, execution="gpu")
                        ct = ma.join(L, R, on="k", how=how, uniqueness="build_unique",
                                     null_keys=nk, execution="cpu")
                        self.assertEqual(g.schema, ct.schema)
                        self.assertTrue(g.equals(ct), f"{kt}/{how}/{nk}")
            right_dup = pa.table({
                "k": pa.array([1, 1, 2], type=kt),
                "rv": pa.array([10, 20, 30], type=pa.int64()),
            })
            for how in ("semi", "anti"):
                with self.assertRaises(ma.NativeError):
                    ma.join(left, right_dup, on="k", how=how, uniqueness="build_unique", execution="gpu")
                with self.assertRaises(ma.NativeError) as err:
                    ma.join(left, right_fw, on="k", how=how, uniqueness="build_unique",
                            max_output_rows=5, execution="gpu")
                self.assertEqual(err.exception.status, f.EOVERFLOW)

        # Exact 2^32 (65536 * 65536) multimap scan_u32 overflow fallback.
        big_l = pa.table({"k": np.zeros(65536, dtype=np.int32)})
        big_r = pa.table({"k": np.zeros(65536, dtype=np.int32)})
        for how in ("inner", "left"):
            for max_out, exp_st in ((0, f.ENOTSUP), (1000, f.EOVERFLOW),
                                    ((1 << 32) - 1, f.EOVERFLOW), (1 << 32, f.ENOTSUP)):
                with self.assertRaises(ma.NativeError) as err:
                    ma.join(big_l, big_r, on="k", how=how, max_output_rows=max_out, execution="gpu")
                self.assertEqual(err.exception.status, exp_st)


if __name__ == "__main__":
    unittest.main()
