"""Phase 7 verification: zero-hack pandas scope, multi-version pandas 2.x/3.x
ArrowExtensionArray + lexsort_indexer acceleration, and explicit resident
ma.from_pandas(df) / df.ma / s.ma relational pipelines.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

import metal_arrow as ma  # noqa: E402
import metal_arrow.pandas as mp  # noqa: E402
from metal_arrow import _residency  # noqa: E402
from metal_arrow._context import get_context  # noqa: E402


try:
    get_context()
    NATIVE = True
except OSError:
    NATIVE = False


@unittest.skipUnless(NATIVE, "libmetalarrow is unavailable")
class Phase7PandasZeroHackAndPipelineTests(unittest.TestCase):
    def tearDown(self):
        mp.disable()
        _residency.clear()

    def test_01_zero_private_relational_or_blockmanager_monkeypatches(self):
        from pandas.core.groupby.generic import SeriesGroupBy
        from pandas.core.internals.managers import BaseBlockManager
        from pandas.core.reshape.merge import _MergeOperation

        orig_merge_idx = _MergeOperation._get_join_indexers
        orig_groupby_sum = SeriesGroupBy.sum
        orig_mgr_take = BaseBlockManager.take
        orig_df_bool = getattr(pd.DataFrame, "_getitem_bool_array", None)

        mp.enable(min_rows=0, strict=True)
        st = mp.status()
        self.assertTrue(st["installed"])
        # ADR 0011 adds the same two sorts for NumPy-backed columns.
        self.assertEqual(set(st["operations"]),
                         {"argsort", "filter", "lexsort", "take", "numpy_argsort", "numpy_lexsort"})
        self.assertNotIn("relational_hooks", st)

        # Private relational and BlockManager internals MUST remain 100% untouched.
        self.assertIs(_MergeOperation._get_join_indexers, orig_merge_idx)
        self.assertIs(SeriesGroupBy.sum, orig_groupby_sum)
        self.assertIs(BaseBlockManager.take, orig_mgr_take)
        if orig_df_bool is not None:
            self.assertIs(pd.DataFrame._getitem_bool_array, orig_df_bool)

    def test_02_multiversion_enable_acceleration_and_threaded_concurrency(self):
        mp.enable(min_rows=0, strict=True)
        mp.reset_stats()

        rng = np.random.default_rng(701)
        n = 4096
        df = pd.DataFrame(
            {
                "k1": pd.array(rng.integers(0, 12, n), dtype="int32[pyarrow]"),
                "k2": pd.array(rng.integers(-100, 100, n), dtype="int64[pyarrow]"),
                "val": pd.array(rng.standard_normal(n), dtype="float64[pyarrow]"),
            }
        )
        pos = rng.integers(0, n, size=1024)
        mask = (rng.random(n) < 0.45)

        with mp.disabled():
            exp_take = df["val"].iloc[pos]
            exp_filt = df["val"][mask]
            exp_sort1 = df["k2"].sort_values()
            exp_sort2 = df.sort_values(["k1", "k2"])

        mp.reset_stats()
        act_take = df["val"].iloc[pos]
        act_filt = df["val"][mask]
        act_sort1 = df["k2"].sort_values()
        act_sort2 = df.sort_values(["k1", "k2"])

        pd.testing.assert_series_equal(act_take, exp_take)
        pd.testing.assert_series_equal(act_filt, exp_filt)
        pd.testing.assert_series_equal(act_sort1, exp_sort1)
        pd.testing.assert_frame_equal(act_sort2, exp_sort2)

        calls = mp.status()["calls"]
        for op in ("take", "filter", "argsort", "lexsort"):
            self.assertGreater(calls.get(op, {}).get("native", 0), 0, f"{op} did not run natively")

        # 8-thread concurrent sort_values + iloc without global lock contention.
        def worker(tid):
            sub_pos = np.roll(pos, tid * 13)
            got_t = df["val"].iloc[sub_pos]
            got_s = df.sort_values(["k1", "k2"], ascending=[tid % 2 == 0, True])
            return len(got_t), len(got_s)

        with ThreadPoolExecutor(max_workers=8) as pool:
            outs = list(pool.map(worker, range(16)))
        self.assertEqual(outs, [(1024, n)] * 16)

    def test_03_from_pandas_and_df_ma_resident_relational_pipeline(self):
        rng = np.random.default_rng(703)
        n_orders = 6000
        orders = pd.DataFrame(
            {
                "order_id": np.arange(n_orders, dtype=np.int64),
                "cust_id": rng.integers(1, 250, size=n_orders, dtype=np.int64),
                "qty": rng.integers(1, 10, size=n_orders, dtype=np.int64),
                "price": rng.choice([5.5, 12.0, 25.25, 100.0], size=n_orders),
            }
        )
        customers = pd.DataFrame(
            {
                "cust_id": np.arange(1, 201, dtype=np.int64),
                "region": np.array([f"reg_{i % 6}" for i in range(1, 201)]),
            }
        )

        # Reference in pure pandas:
        filt_pd = orders[orders["qty"] > 3].copy()
        filt_pd["rev"] = filt_pd["qty"].astype(np.float64) * filt_pd["price"]
        joined_pd = filt_pd.merge(customers, on="cust_id", how="inner")
        exp_pd = (
            joined_pd.groupby("region", as_index=False)
            .agg(
                total_rev=("rev", "sum"),
                avg_rev=("rev", "mean"),
                order_cnt=("order_id", "count"),
            )
            .sort_values("total_rev", ascending=False)
            .reset_index(drop=True)
        )

        modes = ("cpu", "auto", "gpu") if get_context().metal else ("cpu", "auto")
        for mode in modes:
            # 1. Explicit ma.from_pandas(df) fluent pipeline
            step1 = ma.from_pandas(orders, execution=mode).filter(ma.col("qty") > 3, execution=mode)
            self.assertIsInstance(step1, ma.Table)
            got1 = (
                step1.with_columns(rev=ma.col("qty").cast_float64() * ma.col("price"), execution=mode)
                .join(customers, on="cust_id", how="inner", uniqueness="build_unique", execution=mode)
                .groupby("region", execution=mode)
                .agg(
                    total_rev=("rev", "sum"),
                    avg_rev=("rev", "mean"),
                    order_cnt=("*", "count_all"),
                    execution=mode,
                )
                .sort_by("total_rev", ascending=False, execution=mode)
                .to_pandas()
            )

            # 2. Public df.ma accessor fluent pipeline
            got2 = (
                orders.ma.filter(ma.col("qty") > 3, execution=mode)
                .with_columns(rev=ma.col("qty").cast_float64() * ma.col("price"), execution=mode)
                .join(customers, on="cust_id", how="inner", uniqueness="build_unique", execution=mode)
                .groupby("region", execution=mode)
                .agg(
                    total_rev=("rev", "sum"),
                    avg_rev=("rev", "mean"),
                    order_cnt=("*", "count_all"),
                    execution=mode,
                )
                .sort_by("total_rev", ascending=False, execution=mode)
                .to_pandas()
            )

            for got in (got1, got2):
                self.assertEqual(list(got["region"]), list(exp_pd["region"]))
                self.assertEqual(list(got["order_cnt"]), list(exp_pd["order_cnt"]))
                np.testing.assert_allclose(got["total_rev"].to_numpy(), exp_pd["total_rev"].to_numpy(), rtol=1e-12)
                np.testing.assert_allclose(got["avg_rev"].to_numpy(), exp_pd["avg_rev"].to_numpy(), rtol=1e-12)

        # Series accessor s.ma
        s = pd.Series([30, 10, 20, 40], name="vals")
        np.testing.assert_array_equal(s.ma.take([3, 1]).to_numpy(), np.array([40, 10]))
        np.testing.assert_array_equal(s.ma.filter([True, False, True, False]).to_numpy(), np.array([30, 20]))
        np.testing.assert_array_equal(s.ma.sort_indices().to_numpy(), np.array([1, 2, 0, 3], dtype=np.uint64))
        np.testing.assert_array_equal(np.from_dlpack(s.ma.to_dlpack()), np.array([30, 10, 20, 40]))

    def test_04_dtypes_nullable_categorical_index_and_zero_copy_arrow_dtypes(self):
        cat_with_nulls_and_unused = pd.Categorical(
            ["beta", None, "alpha", "beta"],
            categories=["alpha", "beta", "unused_gamma"],
            ordered=True,
        )
        df = pd.DataFrame(
            {
                "i64_ext": pd.array([10, pd.NA, -5, 42], dtype="Int64"),
                "f64_ext": pd.array([1.5, pd.NA, np.nan, -0.0], dtype="Float64"),
                "b_ext": pd.array([True, pd.NA, False, True], dtype="boolean"),
                "s_pa": pd.array(["x", pd.NA, "y", "z"], dtype="string[pyarrow]"),
                "s_std": pd.Series(["p", None, "q", "r"]),
                "cat": cat_with_nulls_and_unused,
                "ts_utc": pd.date_range("2025-06-01", periods=4, freq="h", tz="UTC"),
            },
            index=pd.Index([100, 101, 102, 103], name="row_key"),
        )

        # Default preserve_index=False drops row_key and materializes nullable Categorical cleanly
        t_no_idx = ma.from_pandas(df)
        self.assertNotIn("row_key", t_no_idx.column_names)
        rt_pd = t_no_idx.to_pandas()
        self.assertIsInstance(rt_pd["cat"].dtype, pd.CategoricalDtype)
        self.assertTrue(rt_pd["cat"].cat.ordered)
        self.assertEqual(list(rt_pd["cat"].cat.categories), ["alpha", "beta", "unused_gamma"])
        self.assertEqual(rt_pd["cat"].isna().tolist(), [False, True, False, False])
        self.assertEqual([x for x in rt_pd["cat"].tolist() if pd.notna(x)], ["beta", "alpha", "beta"])
        self.assertEqual(str(rt_pd["ts_utc"].dtype.tz), "UTC")

        # Column.to_pandas() on nullable Categorical
        col_cat = ma.from_pandas(df["cat"])
        s_cat_rt = col_cat.to_pandas()
        self.assertIsInstance(s_cat_rt.dtype, pd.CategoricalDtype)
        self.assertEqual(s_cat_rt.isna().tolist(), [False, True, False, False])

        # preserve_index=True and preserve_index=None (auto)
        t_with_idx = ma.from_pandas(df, preserve_index=True)
        self.assertIn("row_key", t_with_idx.column_names)
        self.assertEqual(t_with_idx["row_key"].to_pylist(), [100, 101, 102, 103])

        t_auto_named = ma.from_pandas(df, preserve_index=None)
        self.assertIn("row_key", t_auto_named.column_names)
        t_auto_range = ma.from_pandas(df.reset_index(drop=True), preserve_index=None)
        self.assertEqual(t_auto_range.num_columns, len(df.columns))

        # 0-column N-row DataFrame preserves row count
        empty_cols_df = pd.DataFrame(index=pd.RangeIndex(9))
        rt_empty = ma.from_pandas(empty_cols_df).to_pandas()
        self.assertEqual(len(rt_empty), 9)
        self.assertEqual(len(rt_empty.columns), 0)

        # Duplicate column names preserved by Table.to_pandas() and arrow_dtypes=True
        dup_pa = pa.Table.from_arrays(
            [pa.array([1, 2, 3]), pa.array([4, 5, 6])],
            schema=pa.schema([pa.field("dup", pa.int64()), pa.field("dup", pa.int64())]),
        )
        dup_tbl = ma.from_arrow(dup_pa)
        dup_pd = dup_tbl.to_pandas()
        self.assertEqual(list(dup_pd.columns), ["dup", "dup"])
        np.testing.assert_array_equal(dup_pd.to_numpy(), np.array([[1, 4], [2, 5], [3, 6]]))

        dup_pd_arrow = dup_tbl.to_pandas(arrow_dtypes=True)
        self.assertEqual(list(dup_pd_arrow.columns), ["dup", "dup"])
        self.assertTrue(all(isinstance(dt, pd.ArrowDtype) for dt in dup_pd_arrow.dtypes))

        # Zero-copy arrow_dtypes=True round-trip reuses resident Metal buffers
        _residency.clear()
        base_tbl = ma.from_pandas(pd.DataFrame({"a": np.arange(1024, dtype=np.int64), "b": np.linspace(0.0, 1.0, 1024)}))
        arrow_df = base_tbl.to_pandas(arrow_dtypes=True)
        self.assertTrue(all(isinstance(dt, pd.ArrowDtype) for dt in arrow_df.dtypes))

        # Pointer identity between ArrowExtensionArray buffers and re-imported Table
        pa_buf_addr = arrow_df["a"].array._pa_array.chunk(0).buffers()[1].address
        reimported = ma.from_pandas(arrow_df)
        self.assertEqual(reimported["a"].metal_buffer_view().host_address, pa_buf_addr)


if __name__ == "__main__":
    unittest.main()
