"""Integration tests for Dataset S3 fused sink dispatch and S3+S7 sparse star hash joins."""

import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa

import metal_arrow as ma
from metal_arrow import _ffi


class DatasetS3SinkDispatchTests(unittest.TestCase):
    def setUp(self):
        self.ctx = ma.get_context()
        if not self.ctx.metal:
            self.skipTest("requires Metal context")

    def test_filter_project_dispatch_and_emit_null_nonstrict(self):
        tbl = pa.table({
            "a": pa.array([10, 20, 30, 40, 50], type=pa.int64()),
            "b": pa.array([2, 0, 5, 0, 10], type=pa.int64()),
            "p": pa.array([True, False, None, False, True], type=pa.bool_()),
        })
        calls = 0
        orig = self.ctx.lib.ma_table_filter_project

        def spy(*args):
            nonlocal calls
            calls += 1
            return orig(*args)

        with patch.object(self.ctx.lib, "ma_table_filter_project", side_effect=spy):
            # Filtered-out rows have b == 0; checked division must not fire on dropped rows.
            got_drop = (
                ma.dataset(tbl)
                .filter(ma.col("p"), null_selection="drop", overflow="checked", execution="gpu")
                .project({"q": ma.col("a") / ma.col("b"), "a": ma.col("a")}, overflow="checked", execution="gpu")
                .to_arrow()
            )
        self.assertEqual(calls, 1)
        exp_drop = (
            ma.dataset(tbl)
            .filter(ma.col("p"), null_selection="drop", overflow="checked", execution="cpu")
            .project({"q": ma.col("a") / ma.col("b"), "a": ma.col("a")}, overflow="checked", execution="cpu")
            .to_arrow()
        )
        self.assertEqual(got_drop.to_pydict(), exp_drop.to_pydict())
        self.assertEqual(got_drop.to_pydict(), {"q": [5, 5], "a": [10, 50]})

        # emit_null with non-strict is_null / coalesce on masked rows.
        calls = 0
        with patch.object(self.ctx.lib, "ma_table_filter_project", side_effect=spy):
            got_emit = (
                ma.dataset(tbl)
                .filter(ma.col("p"), null_selection="emit_null", overflow="checked", execution="gpu")
                .project({
                    "was_null": ma.col("a").is_null(),
                    "filled": ma.coalesce(ma.col("a"), ma.lit(42)),
                }, overflow="checked", execution="gpu")
                .to_arrow()
            )
        self.assertEqual(calls, 1)
        exp_emit = (
            ma.dataset(tbl)
            .filter(ma.col("p"), null_selection="emit_null", overflow="checked", execution="cpu")
            .project({
                "was_null": ma.col("a").is_null(),
                "filled": ma.coalesce(ma.col("a"), ma.lit(42)),
            }, overflow="checked", execution="cpu")
            .to_arrow()
        )
        self.assertEqual(got_emit.to_pydict(), exp_emit.to_pydict())
        self.assertEqual(got_emit.to_pydict(), {"was_null": [False, True, False], "filled": [10, 42, 50]})

    def test_filter_project_aggregate_global_grouped_and_error_safety(self):
        tbl = pa.table({
            "k": pa.array([1, 2, 1, 2, 1, None], type=pa.int64()),
            "a": pa.array([10, 20, 30, 40, 50, 60], type=pa.int64()),
            "b": pa.array([2, 0, 5, 0, 10, 3], type=pa.int64()),
            "xf": pa.array([1.0, 1e30, 2.0, 1e30, 3.0, 4.0], type=pa.float64()),
        })
        calls = 0
        orig = self.ctx.lib.ma_table_filter_aggregate

        def spy(*args):
            nonlocal calls
            calls += 1
            return orig(*args)

        # Global agg with 1/0 on filtered-out rows.
        with patch.object(self.ctx.lib, "ma_table_filter_aggregate", side_effect=spy):
            got_g = (
                ma.dataset(tbl)
                .filter(ma.col("b") != 0, overflow="checked", execution="gpu")
                .project({"q": ma.col("a") / ma.col("b")}, overflow="checked", execution="gpu")
                .groupby(execution="gpu")
                .agg({"s": ("q", "sum"), "c": ("*", "count_all")}, execution="gpu")
                .to_arrow()
            )
        self.assertEqual(calls, 1)
        self.assertEqual(got_g.to_pydict(), {"s": [5 + 6 + 5 + 20], "c": [4]})

        # Global agg with 0 surviving rows (and 1/0 on every filtered-out row).
        calls = 0
        with patch.object(self.ctx.lib, "ma_table_filter_aggregate", side_effect=spy):
            got_empty = (
                ma.dataset(tbl)
                .filter(ma.col("a") > 1000, overflow="checked", execution="gpu")
                .project({"q": ma.col("a") / ma.lit(0)}, overflow="checked", execution="gpu")
                .groupby(execution="gpu")
                .agg({"s": ("q", "sum"), "c": ("*", "count_all")}, execution="gpu")
                .to_arrow()
            )
        self.assertEqual(calls, 1)
        exp_empty = (
            ma.dataset(tbl)
            .filter(ma.col("a") > 1000, overflow="checked", execution="cpu")
            .project({"q": ma.col("a") / ma.lit(0)}, overflow="checked", execution="cpu")
            .groupby(execution="cpu")
            .agg({"s": ("q", "sum"), "c": ("*", "count_all")}, execution="cpu")
            .to_arrow()
        )
        self.assertEqual(got_empty.to_pydict(), exp_empty.to_pydict())

        # Grouped agg over filter + computed key/value project.
        calls = 0
        with patch.object(self.ctx.lib, "ma_table_filter_aggregate", side_effect=spy):
            got_grp = (
                ma.dataset(tbl)
                .filter(ma.col("b") > 0, overflow="checked", execution="gpu")
                .project({"k2": ma.col("k") * ma.lit(10), "v": ma.col("a") + ma.col("b")},
                         overflow="checked", execution="gpu")
                .groupby("k2", order="sorted", drop_null_keys=False, execution="gpu")
                .agg({"s": ("v", "sum"), "mn": ("v", "min"), "mx": ("v", "max")}, execution="gpu")
                .to_arrow()
            )
        self.assertEqual(calls, 1)
        exp_grp = (
            ma.dataset(tbl)
            .filter(ma.col("b") > 0, overflow="checked", execution="cpu")
            .project({"k2": ma.col("k") * ma.lit(10), "v": ma.col("a") + ma.col("b")},
                     overflow="checked", execution="cpu")
            .groupby("k2", order="sorted", drop_null_keys=False, execution="cpu")
            .agg({"s": ("v", "sum"), "mn": ("v", "min"), "mx": ("v", "max")}, execution="cpu")
            .to_arrow()
        )
        self.assertEqual(got_grp.to_pydict(), exp_grp.to_pydict())

        # Unreferenced overflowing cast_int64 in checked project must still raise EOVERFLOW.
        with self.assertRaises(ma.NativeError) as err:
            (
                ma.dataset(tbl)
                .project({"k": ma.col("k"), "a": ma.col("a"), "bad": ma.col("xf").cast_int64()},
                         overflow="checked", execution="gpu")
                .groupby("k", execution="gpu")
                .agg({"s": ("a", "sum")}, execution="gpu")
                .collect(execution="gpu")
            )
        self.assertEqual(err.exception.status, _ffi.EOVERFLOW)

    def test_star_expr_defaults_and_sparse_s7_hash_dim_payload_minmax(self):
        # Test defaults: how="inner", drop_null_keys=True, overflow="checked",
        # plus sparse i32 / u32 / i64 / u64 keys hitting S7 Slot A32 / Slot A hash index,
        # plus dim payload expressions with 8-byte min/max (exercising HostRowEvaluator hash probe).
        for key_type, sparse_keys in (
            (pa.int32(), [-1_000_000, 0, 500_000, 2_000_000_000]),
            (pa.uint32(), [0, 777_777, 3_000_000_000, 4_000_000_000]),
            (pa.int64(), [-(1 << 50), 0, 1 << 45, (1 << 60) + 7]),
            (pa.uint64(), [0, 1 << 40, (1 << 63) + 12345, (1 << 64) - 9]),
        ):
            with self.subTest(key_type=key_type):
                dim = pa.table({
                    "dk": pa.array([*sparse_keys, None], type=key_type),
                    "reg": pa.array([10, 20, 10, None, 30], type=pa.int64()),
                    "weight": pa.array([100, -250, 300, 50, 999], type=pa.int64()),
                })
                fact_keys = [
                    sparse_keys[0], sparse_keys[1], sparse_keys[2], sparse_keys[3],
                    sparse_keys[0], None, sparse_keys[2],
                ]
                fact = pa.table({
                    "fk": pa.array(fact_keys, type=key_type),
                    "amt": pa.array([5, 15, 25, 35, -1, 45, 55], type=pa.int64()),
                })
                for how in ("inner", "left"):
                    for drop_null in (True, False):
                        for null_keys in ("never", "match"):
                            calls = 0
                            orig = self.ctx.lib.ma_table_star_expr_aggregate

                            def spy(*args):
                                nonlocal calls
                                calls += 1
                                return orig(*args)

                            dim_tbl = ma.table(dim)
                            with patch.object(self.ctx.lib, "ma_table_star_expr_aggregate", side_effect=spy):
                                got = (
                                    ma.dataset(fact)
                                    .filter(ma.col("amt") > 0, execution="gpu")
                                    .join(dim_tbl, "fk", right_on="dk", how=how,
                                          null_keys=null_keys, execution="gpu")
                                    .project({
                                        "reg": ma.col("reg"),
                                        "score": ma.col("amt") * ma.coalesce(ma.col("weight"), ma.lit(1)),
                                    }, execution="gpu")
                                    .groupby("reg", order="sorted", drop_null_keys=drop_null,
                                             overflow="checked", execution="gpu")
                                    .agg({
                                        "s": ("score", "sum"),
                                        "mn": ("score", "min"),
                                        "mx": ("score", "max"),
                                        "c": ("*", "count_all"),
                                    }, execution="gpu")
                                    .to_arrow()
                                )
                            self.assertEqual(calls, 1)
                            exp = (
                                ma.dataset(fact)
                                .filter(ma.col("amt") > 0, execution="cpu")
                                .join(dim_tbl, "fk", right_on="dk", how=how,
                                      null_keys=null_keys, execution="cpu")
                                .project({
                                    "reg": ma.col("reg"),
                                    "score": ma.col("amt") * ma.coalesce(ma.col("weight"), ma.lit(1)),
                                }, execution="cpu")
                                .groupby("reg", order="sorted", drop_null_keys=drop_null,
                                         overflow="checked", execution="cpu")
                                .agg({
                                    "s": ("score", "sum"),
                                    "mn": ("score", "min"),
                                    "mx": ("score", "max"),
                                    "c": ("*", "count_all"),
                                }, execution="cpu")
                                .to_arrow()
                            )
                            self.assertEqual(got.to_pydict(), exp.to_pydict())

    def test_star_expr_duplicate_dim_key_semantics(self):
        fact = pa.table({"k": pa.array([1000, 2000], type=pa.int64()), "v": pa.array([3, 4], type=pa.int64())})
        dim_dup = pa.table({
            "k": pa.array([1000, 1000, 2000], type=pa.int64()),
            "reg": pa.array([1, 2, 1], type=pa.int64()),
        })
        dim_tbl = ma.table(dim_dup)
        # uniqueness="any" falls back cleanly and preserves duplicate multiplicity.
        got = (
            ma.dataset(fact)
            .join(dim_tbl, "k", how="inner", uniqueness="any", execution="gpu")
            .groupby("reg", order="sorted", execution="gpu")
            .agg({"s": ("v", "sum")}, execution="gpu")
            .to_arrow()
        )
        self.assertEqual(got.to_pydict(), {"reg": [1, 2], "s": [7, 3]})

        # uniqueness="build_unique" raises MA_ENOTSUP.
        with self.assertRaises(ma.NativeError) as err:
            (
                ma.dataset(fact)
                .join(dim_tbl, "k", how="inner", uniqueness="build_unique", execution="gpu")
                .groupby("reg", order="sorted", execution="gpu")
                .agg({"s": ("v", "sum")}, execution="gpu")
                .collect(execution="gpu")
            )
        self.assertEqual(err.exception.status, _ffi.ENOTSUP)

    def test_star_expr_large_sparse_hash_collision_parity(self):
        rng = np.random.default_rng(12345)
        n_dim = 8192
        n_fact = 65536
        # Sparse keys including 0 (tests Slot A32 key_bits==0 build-collision guard via star_expr).
        dim_keys = rng.choice(np.arange(1, 50_000_000, dtype=np.int32), size=n_dim, replace=False)
        dim_keys[0] = 0
        dim_reg = rng.integers(0, 64, size=n_dim, dtype=np.int64)
        dim_w = rng.integers(-500, 500, size=n_dim, dtype=np.int64)
        pick = rng.integers(0, n_dim, size=n_fact)
        fact_keys = dim_keys[pick].copy()
        fact_keys[::17] = -999_999  # unmatched
        fact_amt = rng.integers(-100, 1000, size=n_fact, dtype=np.int64)

        dim_tbl = ma.table({"k": dim_keys, "reg": dim_reg, "w": dim_w})
        fact_tbl = ma.table({"k": fact_keys, "amt": fact_amt})
        got = (
            ma.dataset(fact_tbl)
            .filter(ma.col("amt") >= 0, execution="gpu")
            .join(dim_tbl, "k", execution="gpu")  # defaults: inner, never, any
            .project({"reg": ma.col("reg"), "p": ma.col("amt") * ma.col("w")}, execution="gpu")
            .groupby("reg", order="sorted", execution="gpu")  # defaults: drop_null_keys=True, checked
            .agg({"s": ("p", "sum"), "mn": ("p", "min"), "mx": ("p", "max")}, execution="gpu")
            .to_arrow()
        )
        exp = (
            ma.dataset(fact_tbl)
            .filter(ma.col("amt") >= 0, execution="cpu")
            .join(dim_tbl, "k", execution="cpu")
            .project({"reg": ma.col("reg"), "p": ma.col("amt") * ma.col("w")}, execution="cpu")
            .groupby("reg", order="sorted", execution="cpu")
            .agg({"s": ("p", "sum"), "mn": ("p", "min"), "mx": ("p", "max")}, execution="cpu")
            .to_arrow()
        )
        self.assertEqual(got.to_pydict(), exp.to_pydict())

    def test_filter_where_validation_parity_vs_cpu(self):
        # Float64 filter_where must raise TypeError just like CPU Table.filter_where.
        tf = ma.table(pa.table({"x": pa.array([1.0, 2.0, 3.0], type=pa.float64()), "y": [1, 2, 3]}))
        df = ma.table(pa.table({"y": [1, 2, 3], "r": [10, 10, 20]}))
        for val in (1, 1.5, float("nan"), float("inf")):
            with self.subTest(kind="f64", val=val):
                with self.assertRaises(TypeError):
                    ma.dataset(tf).filter_where("x", ">", val).project({"z": ma.col("y") + 1}).collect(execution="gpu")
                with self.assertRaises(TypeError):
                    ma.dataset(tf).filter_where("x", ">", val).groupby().agg({"s": ("y", "sum")}).collect(execution="gpu")
                with self.assertRaises(TypeError):
                    (
                        ma.dataset(tf)
                        .filter_where("x", ">", val)
                        .join(df, "y")
                        .groupby("r")
                        .agg({"s": ("y", "sum")})
                        .collect(execution="gpu")
                    )

        # Out-of-range narrow integer literals must raise OverflowError just like CPU Table.filter_where.
        for ptype, bad_val in ((pa.int8(), 200), (pa.int16(), 40_000), (pa.int32(), 1 << 33)):
            ti = ma.table(pa.table({"x": pa.array([0, 1, 2], type=ptype), "y": [1, 2, 3]}))
            with self.subTest(kind=str(ptype), val=bad_val):
                with self.assertRaises(OverflowError):
                    ma.dataset(ti).filter_where("x", ">", bad_val).project({"z": ma.col("y") + 1}).collect(execution="gpu")
                with self.assertRaises(OverflowError):
                    ma.dataset(ti).filter_where("x", ">", bad_val).groupby().agg({"s": ("y", "sum")}).collect(execution="gpu")

    def test_unreferenced_projected_column_validation_parity(self):
        t = ma.table(pa.table({"k": [1, 2], "v": [10, 20], "s": ["a", "b"]}))
        d = ma.table(pa.table({"k": [1, 2], "r": [100, 200]}))
        for label, build in (
            ("proj_agg_missing", lambda: ma.dataset(t).project({"k": ma.col("k"), "v": ma.col("v"), "dead": ma.col("nope")}).groupby("k").agg({"sv": ("v", "sum")})),
            ("flt_proj_agg_missing", lambda: ma.dataset(t).filter(ma.col("v") > 0).project({"k": ma.col("k"), "v": ma.col("v"), "dead": ma.col("nope")}).groupby("k").agg({"sv": ("v", "sum")})),
            ("star_proj_missing", lambda: ma.dataset(t).join(d, "k").project({"r": ma.col("r"), "v": ma.col("v"), "dead": ma.col("nope")}).groupby("r").agg({"sv": ("v", "sum")})),
        ):
            with self.subTest(case=label):
                with self.assertRaises(KeyError):
                    build().collect(execution="cpu")
                with self.assertRaises(KeyError):
                    build().collect(execution="gpu")

        for label, build in (
            ("proj_agg_bad_type", lambda: ma.dataset(t).project({"k": ma.col("k"), "v": ma.col("v"), "dead": ma.col("s") == 1}).groupby("k").agg({"sv": ("v", "sum")})),
            ("proj_agg_wrap_bad_type", lambda: ma.dataset(t).project({"k": ma.col("k"), "v": ma.col("v"), "dead": ma.col("s") + 1}, overflow="wrap").groupby("k").agg({"sv": ("v", "sum")})),
            ("star_proj_bad_type", lambda: ma.dataset(t).join(d, "k").project({"r": ma.col("r"), "v": ma.col("v"), "dead": ma.col("s") == 1}).groupby("r").agg({"sv": ("v", "sum")})),
        ):
            with self.subTest(case=label):
                with self.assertRaises(ma.NativeError) as ce:
                    build().collect(execution="cpu")
                with self.assertRaises(ma.NativeError) as ge:
                    build().collect(execution="gpu")
                self.assertEqual(ge.exception.status, ce.exception.status)

    def test_fast_bin_nonzero_buffer_offset_regression(self):
        # Single-stage ma_project_bin_{f32_v4,i32_v4,i64_v2} on 16B-aligned non-zero-offset slices.
        for label, ptype, step, vals_a, vals_b in (
            ("f32", pa.float32(), 4, [float(i * 3 + 1) for i in range(24)], [float(i * 5 + 2) for i in range(24)]),
            ("i32", pa.int32(), 4, [i * 3 + 1 for i in range(24)], [i * 5 + 2 for i in range(24)]),
            ("i64", pa.int64(), 2, [i * 3 + 1 for i in range(24)], [i * 5 + 2 for i in range(24)]),
        ):
            schema = pa.schema([pa.field("a", ptype, nullable=False), pa.field("b", ptype, nullable=False)])
            base = ma.table(pa.table({"a": pa.array(vals_a, type=ptype), "b": pa.array(vals_b, type=ptype)}, schema=schema))
            sliced = base.slice(step, 16)
            mul_rhs = (
                ma.col("a") * ma.lit(3.0).cast_float32()
                if label == "f32"
                else ma.col("a") * (ma.lit(3).cast_int32() if label == "i32" else 3)
            )
            for op_name, expr in (
                ("add", ma.col("a") + ma.col("b")),
                ("sub", ma.col("a") - ma.col("b")),
                ("mul_rhs", mul_rhs),
            ):
                for ovf in ("checked", "wrap"):
                    with self.subTest(kind=label, op=op_name, ovf=ovf):
                        got = sliced.project({"z": expr}, overflow=ovf, execution="gpu").to_arrow().to_pydict()
                        exp = sliced.project({"z": expr}, overflow=ovf, execution="cpu").to_arrow().to_pydict()
                        self.assertEqual(got, exp)

        # Multi-stage stage_fast[s] reading/writing sub-allocated non-zero-offset scratch slices.
        f32_schema = pa.schema([pa.field("a", pa.float32(), nullable=False)])
        tf = ma.table(pa.table({"a": pa.array([1.0, 2.0, 3.0, 4.0], type=pa.float32())}, schema=f32_schema))
        for k in (16, 17, 25):
            e = ma.col("a")
            for i in range(1, k + 1):
                e = e + ma.col("a") * ma.lit(float(i)).cast_float32()
            with self.subTest(stage_fast="f32", k=k):
                got = tf.project({"z": e}, execution="gpu").to_arrow().to_pydict()
                exp = tf.project({"z": e}, execution="cpu").to_arrow().to_pydict()
                self.assertEqual(got, exp)

        i64_schema = pa.schema([pa.field("a", pa.int64(), nullable=False)])
        ti = ma.table(pa.table({"a": pa.array([1, 2, 3, 4], type=pa.int64())}, schema=i64_schema))
        for k in (22, 25):
            e_add = ma.col("a")
            for i in range(1, k + 1):
                e_add = e_add + ma.col("a") * i
            for name, expr in (("add_1000", e_add + ma.col("a") * 1000), ("sub_1000", e_add - ma.col("a") * 1000)):
                with self.subTest(stage_fast="i64", k=k, op=name):
                    got = ti.project({"z": expr}, execution="gpu").to_arrow().to_pydict()
                    exp = ti.project({"z": expr}, execution="cpu").to_arrow().to_pydict()
                    self.assertEqual(got, exp)


if __name__ == "__main__":
    unittest.main()
