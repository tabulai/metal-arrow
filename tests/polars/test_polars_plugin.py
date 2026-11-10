"""Phase 6 verification suite for metal_arrow.polars bridges, relational operators, scan_metal, and df.ma/s.ma/lf.ma."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

if importlib.util.find_spec("polars") is not None:
    import polars as pl
    from polars.testing import assert_frame_equal, assert_series_equal

    import metal_arrow as ma
    import metal_arrow.polars as mp
    from metal_arrow import _residency
    from metal_arrow._context import get_context


@unittest.skipUnless(importlib.util.find_spec("polars"), "optional Polars dependency is not installed")
class PolarsPluginPhase6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        cls.exec_modes = ("cpu", "auto", None)

    def tearDown(self):
        _residency.clear()

    def test_zero_copy_from_polars_and_to_polars_roundtrips(self):
        # Nullable numerics, String, Binary, and Categorical in single-chunk and multi-chunk layouts.
        df1 = pl.DataFrame({
            "i64": pl.Series([10, None, -30, 40], dtype=pl.Int64),
            "f32": pl.Series([1.5, -2.25, None, 8.0], dtype=pl.Float32),
            "u16": pl.Series([0, 65535, 42, None], dtype=pl.UInt16),
            "txt": pl.Series(["hello", None, "", "🚀 metal"], dtype=pl.String),
            "raw": pl.Series([b"\x00\x01", None, b"", b"arrow"], dtype=pl.Binary),
            "cat": pl.Series(["north", "south", None, "north"], dtype=pl.Categorical),
        })
        df2 = pl.DataFrame({
            "i64": pl.Series([50, -60], dtype=pl.Int64),
            "f32": pl.Series([0.5, 4.0], dtype=pl.Float32),
            "u16": pl.Series([7, 8], dtype=pl.UInt16),
            "txt": pl.Series(["tail", "end"], dtype=pl.String),
            "raw": pl.Series([b"t1", b"t2"], dtype=pl.Binary),
            "cat": pl.Series(["east", "north"], dtype=pl.Categorical),
        })
        chunked_df = pl.concat([df1, df2], rechunk=False)
        self.assertEqual(chunked_df["i64"].n_chunks(), 2)

        for src_df in (df1, chunked_df):
            ma_tbl = mp.from_polars(src_df)
            self.assertIsInstance(ma_tbl, ma.Table)

            # Export via mp.to_polars, pl.DataFrame(ma_tbl), and pl.from_arrow(ma_tbl).
            via_to_polars = mp.to_polars(ma_tbl)
            via_df_ctor = pl.DataFrame(ma_tbl)
            via_from_arrow = pl.from_arrow(ma_tbl)
            assert_frame_equal(via_to_polars, src_df, check_exact=True)
            assert_frame_equal(via_df_ctor, src_df, check_exact=True)
            assert_frame_equal(via_from_arrow, src_df, check_exact=True)
            self.assertEqual(via_to_polars["cat"].dtype, pl.Categorical)
            self.assertEqual(via_to_polars["cat"].to_list(), src_df["cat"].to_list())

        # Rechunk flag on mp.to_polars.
        rechunked = mp.to_polars(mp.from_polars(chunked_df), rechunk=True)
        self.assertEqual(rechunked["i64"].n_chunks(), 1)
        assert_frame_equal(rechunked, chunked_df.rechunk(), check_exact=True)

        # Series round-trips including pl.Series("x", ma_col) and mp.to_polars(ma_col).
        for col_name in ("i64", "f32", "txt", "raw", "cat"):
            s_orig = chunked_df.get_column(col_name).rename("x")
            ma_col = mp.from_polars(s_orig)
            self.assertIsInstance(ma_col, ma.Column)
            self.assertEqual(ma_col.name, "x")

            s_rt1 = mp.to_polars(ma_col)
            s_rt2 = pl.Series("x", ma_col)
            assert_series_equal(s_rt1, s_orig, check_exact=True)
            self.assertEqual(s_rt2.to_list(), s_orig.to_list())
            self.assertEqual(s_rt2.dtype, s_orig.dtype)

        # 0-row DataFrame and 0-row Series round-trips preserve exact column names and dtypes.
        zero_df = df1.clear()
        self.assertEqual(zero_df.shape, (0, 6))
        ma_zero_tbl = mp.from_polars(zero_df)
        self.assertEqual(ma_zero_tbl.num_rows, 0)
        for exported_zero in (mp.to_polars(ma_zero_tbl), pl.DataFrame(ma_zero_tbl), pl.from_arrow(ma_zero_tbl)):
            self.assertEqual(exported_zero.shape, (0, 6))
            self.assertEqual(exported_zero.columns, zero_df.columns)
            self.assertEqual(exported_zero.dtypes, zero_df.dtypes)

        zero_s = pl.Series("empty_txt", [], dtype=pl.String)
        ma_zero_col = mp.from_polars(zero_s)
        rt_zero_s = mp.to_polars(ma_zero_col)
        assert_series_equal(rt_zero_s, zero_s, check_exact=True)

    def test_dataframe_namespace_project_with_columns_and_filter_expr(self):
        df = pl.DataFrame({
            "a": pl.Series([10, -4, None, 25, 0, 8], dtype=pl.Int64),
            "b": pl.Series([2, 5, 3, 4, 10, -2], dtype=pl.Int64),
            "price": pl.Series([1.5, 2.0, 4.5, 0.5, 3.0, 10.0], dtype=pl.Float64),
            "label": pl.Series(["p0", "p1", "p2", "p3", None, "p5"], dtype=pl.String),
        })

        expected_proj = df.select(
            sum_ab=(pl.col("a") + pl.col("b")),
            gross=(pl.col("a").cast(pl.Float64) * pl.col("price")),
            safe_a=pl.coalesce([pl.col("a"), pl.lit(-1, dtype=pl.Int64)]),
        )
        expected_with = df.with_columns(
            b=(pl.col("b") * 2),
            net=(pl.col("a").cast(pl.Float64) * pl.col("price") + 5.0),
        )
        expected_filt = df.filter((pl.col("a") > 5) & pl.col("label").is_not_null())

        for mode in self.exec_modes:
            with self.subTest(mode=mode):
                actual_proj = df.ma.project(
                    sum_ab=ma.col("a") + ma.col("b"),
                    gross=ma.col("a").cast_float64() * ma.col("price"),
                    safe_a=ma.coalesce(ma.col("a"), -1),
                    execution=mode,
                )
                assert_frame_equal(actual_proj, expected_proj, check_exact=True)

                actual_with = df.ma.with_columns(
                    b=ma.col("b") * 2,
                    net=ma.col("a").cast_float64() * ma.col("price") + 5.0,
                    execution=mode,
                )
                assert_frame_equal(actual_with, expected_with, check_exact=True)

                pred = (ma.col("a") > 5) & ma.col("label").is_valid()
                actual_filt = df.ma.filter_expr(pred, execution=mode)
                assert_frame_equal(actual_filt, expected_filt, check_exact=True)
                assert_frame_equal(df.ma.filter(pred, execution=mode), expected_filt, check_exact=True)
                self.assertEqual(df.ma.count_expr(pred, execution=mode), expected_filt.height)

    def test_dataframe_namespace_join_group_aggregate_sort_and_top_k(self):
        orders = pl.DataFrame({
            "oid": pl.Series([1, 2, 3, 4, 5, 6, 7], dtype=pl.Int32),
            "cid": pl.Series([10, 20, 10, 30, 20, None, 99], dtype=pl.Int32),
            "dept": pl.Series(["eng", "sales", "eng", "ops", "sales", "eng", "ops"], dtype=pl.String),
            "qty": pl.Series([4, 2, 6, 5, 8, 3, 1], dtype=pl.Int64),
            "amt": pl.Series([40.0, 25.0, 60.0, 50.0, 80.0, 30.0, 10.0], dtype=pl.Float64),
        })
        customers = pl.DataFrame({
            "cust_key": pl.Series([10, 20, 30, 40], dtype=pl.Int32),
            "tier": pl.Series([1, 2, 1, 3], dtype=pl.Int32),
            "amt": pl.Series([100.0, 200.0, 300.0, 400.0], dtype=pl.Float64),
        })

        expected_inner = orders.join(
            customers, left_on="cid", right_on="cust_key", how="inner", suffix="_right"
        ).sort("oid")
        expected_left = orders.join(
            customers, left_on="cid", right_on="cust_key", how="left", suffix="_right"
        ).sort("oid", nulls_last=True)
        expected_semi = orders.join(customers, left_on="cid", right_on="cust_key", how="semi").sort("oid")
        expected_anti = orders.join(customers, left_on="cid", right_on="cust_key", how="anti").sort("oid")

        expected_agg = (
            orders.group_by("dept")
            .agg(
                n_all=pl.len().cast(pl.Int64),
                sum_qty=pl.col("qty").sum(),
                mean_amt=pl.col("amt").mean(),
                min_qty=pl.col("qty").min(),
                max_qty=pl.col("qty").max(),
            )
            .sort("dept")
        )

        expected_sorted = orders.sort(["dept", "qty"], descending=[False, True], nulls_last=True)

        # Global top-3 by amt descending, tie-broken by oid ascending.
        expected_top3 = orders.sort(["amt", "oid"], descending=[True, False]).head(3)

        # Grouped top-1 per dept by amt descending (preserving input column order).
        expected_grp_top1 = (
            orders.sort(["dept", "amt", "oid"], descending=[False, True, False])
            .group_by("dept", maintain_order=True)
            .head(1)
            .select(orders.columns)
        )

        for mode in self.exec_modes:
            with self.subTest(mode=mode):
                act_inner = orders.ma.join(
                    customers, on="cid", right_on="cust_key", how="inner", suffixes=("", "_right"), execution=mode
                ).sort("oid")
                assert_frame_equal(act_inner, expected_inner, check_exact=True)

                act_left = orders.ma.join(
                    customers, on="cid", right_on="cust_key", how="left", suffixes=("", "_right"), execution=mode
                ).sort("oid", nulls_last=True)
                assert_frame_equal(act_left, expected_left, check_exact=True)

                act_semi = orders.ma.join(
                    customers, on="cid", right_on="cust_key", how="semi", execution=mode
                ).sort("oid")
                assert_frame_equal(act_semi, expected_semi, check_exact=True)

                act_anti = orders.ma.join(
                    customers, on="cid", right_on="cust_key", how="anti", execution=mode
                ).sort("oid")
                assert_frame_equal(act_anti, expected_anti, check_exact=True)

                act_agg = orders.ma.group_aggregate(
                    "dept",
                    order="sorted",
                    execution=mode,
                    n_all=("*", "count_all"),
                    sum_qty=("qty", "sum"),
                    mean_amt=("amt", "mean"),
                    min_qty=("qty", "min"),
                    max_qty=("qty", "max"),
                )
                assert_frame_equal(act_agg, expected_agg, check_exact=True)

                act_sorted = orders.ma.sort_by(["dept", "qty"], descending=[False, True], nulls_last=True, execution=mode)
                assert_frame_equal(act_sorted, expected_sorted, check_exact=True)

                act_top3 = orders.ma.top_k(3, [("amt", "desc"), ("oid", "asc")], execution=mode)
                assert_frame_equal(act_top3, expected_top3, check_exact=True)

                act_grp_top1 = orders.ma.top_k(
                    1, [("amt", "desc"), ("oid", "asc")], by="dept", group_order="sorted", execution=mode
                )
                assert_frame_equal(act_grp_top1, expected_grp_top1, check_exact=True)

    def test_series_and_lazyframe_namespaces_and_dlpack(self):
        s_num = pl.Series("scores", [42, None, -7, 19, 0, 42], dtype=pl.Int64)
        for mode in self.exec_modes:
            for desc in (False, True):
                for nl in (True, False):
                    with self.subTest(mode=mode, desc=desc, nulls_last=nl):
                        assert_series_equal(
                            s_num.ma.sort(descending=desc, nulls_last=nl, execution=mode),
                            s_num.sort(descending=desc, nulls_last=nl),
                            check_exact=True,
                        )
            assert_series_equal(
                s_num.ma.take([3, 0, None, -1], execution=mode),
                s_num.gather([3, 0, None, -1]),
                check_exact=True,
            )
            assert_series_equal(
                s_num.ma.filter([True, True, False, True, False, None], execution=mode),
                s_num.filter(pl.Series([True, True, False, True, False, None], dtype=pl.Boolean)),
                check_exact=True,
            )
            assert_series_equal(
                s_num.ma.filter_where(">", 0, execution=mode),
                s_num.filter(s_num > 0),
                check_exact=True,
            )
            self.assertEqual(s_num.ma.count_where(">", 0, execution=mode), int((s_num > 0).sum()))

        # s.ma.to_dlpack() zero-copy export to NumPy (single-chunk and multi-chunk).
        dense_s = pl.concat([
            pl.Series("vec", [1.25, 2.5, 3.75], dtype=pl.Float64),
            pl.Series("vec", [5.0, -6.5], dtype=pl.Float64),
        ], rechunk=False)
        dl_prod = dense_s.ma.to_dlpack()
        dl_np = np.from_dlpack(dl_prod)
        self.assertFalse(dl_np.flags.writeable)
        np.testing.assert_array_equal(dl_np, dense_s.to_numpy())
        if self.context.metal:
            metal_dl = dense_s.ma.to_dlpack(metal=True)
            self.assertEqual(metal_dl.__dlpack_device__(), (8, 0))

        # Nullable and boolean Series DLPack export must raise BufferError.
        with self.assertRaises(BufferError):
            np.from_dlpack(s_num.ma.to_dlpack())
        with self.assertRaises(BufferError):
            np.from_dlpack(pl.Series("b", [True, False]).ma.to_dlpack())

        # LazyFrame.ma: collect_metal(), group_aggregate(), join(), top_k().
        lf = pl.DataFrame({
            "g": [1, 2, 1, 2, 1],
            "v": [10, 50, 30, 20, 40],
            "unused": ["a", "b", "c", "d", "e"],
        }).lazy()
        ma_collected = lf.filter(pl.col("v") >= 20).ma.collect_metal()
        self.assertIsInstance(ma_collected, ma.Table)
        self.assertEqual(ma_collected.num_rows, 4)

        lf_agg = lf.ma.group_aggregate("g", order="sorted", tot=("v", "sum"), n=("*", "count_all"))
        assert_frame_equal(
            lf_agg,
            pl.DataFrame({"g": [1, 2], "tot": [80, 70], "n": [3, 2]}),
            check_exact=True,
        )

        dim_lf = pl.DataFrame({"g": [1, 2], "mult": [100, 200]}).lazy()
        lf_joined = lf.select(["g", "v"]).ma.join(dim_lf, on="g", how="inner").sort("v")
        assert_frame_equal(
            lf_joined,
            lf.select(["g", "v"]).join(dim_lf, on="g", how="inner").sort("v").collect(),
            check_exact=True,
        )

        lf_top2 = lf.select(["g", "v"]).ma.top_k(2, [("v", "desc")])
        assert_frame_equal(
            lf_top2,
            pl.DataFrame({"g": [2, 1], "v": [50, 40]}),
            check_exact=True,
        )

    def test_scan_metal_projection_slice_and_predicate_pushdown(self):
        raw_df = pl.DataFrame({
            "k": list(range(30)),
            "v": [i * 2 for i in range(30)],  # 0, 2, ..., 58
            "tag": [f"item_{i}" for i in range(30)],
            "extra_unused": [float(i) * 0.1 for i in range(30)],
        })
        ma_tbl = mp.from_polars(raw_df)

        # Spy on ma_tbl.select and ma_tbl.head to verify Polars IO source pushdown.
        with mock.patch.object(ma_tbl, "select", wraps=ma_tbl.select) as spy_select:
            out = (
                mp.scan_metal(ma_tbl)
                .select(["k", "v"])
                .filter(pl.col("v") > 10)
                .head(5)
                .collect()
            )
            spy_select.assert_called_once_with("k", "v")

        expected = raw_df.lazy().select(["k", "v"]).filter(pl.col("v") > 10).head(5).collect()
        assert_frame_equal(out, expected, check_exact=True)
        self.assertEqual(out["k"].to_list(), [6, 7, 8, 9, 10])
        self.assertEqual(out["v"].to_list(), [12, 14, 16, 18, 20])

        # Verify pre-filter slice pushdown (n_rows passed directly to Metal .head(n_rows)).
        with (
            mock.patch.object(ma_tbl, "select", wraps=ma_tbl.select) as spy_sel2,
            mock.patch.object(type(ma_tbl), "head", autospec=True, wraps=type(ma_tbl).head) as spy_cls_head,
        ):
            sliced = mp.scan_metal(ma_tbl).select(["k", "v"]).head(4).collect()
            spy_sel2.assert_called_once_with("k", "v")
            self.assertTrue(spy_cls_head.called)
            self.assertEqual(spy_cls_head.call_args.args[1], 4)
        assert_frame_equal(sliced, raw_df.select(["k", "v"]).head(4), check_exact=True)

        # Complex Polars string/compound predicate post-filter fallback on yielded batch.
        complex_out = (
            mp.scan_metal(ma_tbl)
            .filter((pl.col("v") >= 20) & pl.col("tag").str.ends_with("2"))
            .select(["k", "tag"])
            .collect()
        )
        expected_complex = (
            raw_df.lazy()
            .filter((pl.col("v") >= 20) & pl.col("tag").str.ends_with("2"))
            .select(["k", "tag"])
            .collect()
        )
        assert_frame_equal(complex_out, expected_complex, check_exact=True)

        # scan_metal over ma.Dataset backed by multi-row-group Parquet file.
        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = Path(tmpdir) / "scan.parquet"
            pq.write_table(raw_df.to_arrow(compat_level=pl.CompatLevel.oldest()), pq_path, row_group_size=10)
            ds = ma.dataset(pq_path)
            ds_out = (
                mp.scan_metal(ds)
                .select(["k", "v"])
                .filter(pl.col("v") > 40)
                .head(3)
                .collect()
            )
            assert_frame_equal(
                ds_out,
                raw_df.select(["k", "v"]).filter(pl.col("v") > 40).head(3),
                check_exact=True,
            )

    def test_concurrent_polars_namespace_execution(self):
        rng = np.random.default_rng(20261111)
        df = pl.DataFrame({
            "g": rng.integers(0, 16, size=4096, dtype=np.int32),
            "x": rng.integers(-100, 500, size=4096, dtype=np.int64),
            "y": rng.standard_normal(4096),
        })
        expected_agg = (
            df.group_by("g")
            .agg(sx=pl.col("x").sum(), n=pl.len().cast(pl.Int64))
            .sort("g")
        )
        expected_cnt = int((df["x"] > 100).sum())

        def _worker(tid):
            mode = self.exec_modes[tid % len(self.exec_modes)]
            agg = df.ma.group_aggregate("g", order="sorted", execution=mode, sx=("x", "sum"), n=("*", "count_all"))
            assert_frame_equal(agg, expected_agg, check_exact=True)
            cnt = df.ma.count_where("x", ">", 100, execution=mode)
            self.assertEqual(cnt, expected_cnt)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_worker, i) for i in range(12)]
            for fut in futs:
                fut.result(timeout=60)


if __name__ == "__main__":
    unittest.main()
