"""Tests for widened Wave 3C S3 Polars MetalEngine star expression aggregation."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import polars as mp
    from metal_arrow._context import get_context


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.44.2", "requires engine-qualified Polars")
class PolarsStarExprEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = mp.MetalEngine()
        self.is_metal = get_context().metal

    def _assert_matches(self, lf, *, expect_metal=True, ordered=True):
        expected = lf.collect()
        with patch.object(mp, "fused_star_agg", side_effect=AssertionError("narrow kernel should not run")):
            actual = lf.collect(engine=self.engine)
        if not ordered:
            self.assertEqual(actual.schema, expected.schema)
            actual = actual.sort(actual.columns)
            expected = expected.sort(expected.columns)
        assert_frame_equal(actual, expected, check_exact=True)
        if expect_metal and self.is_metal:
            self.assertEqual(self.engine.last_execution["backend"], "metal")
            self.assertIn("star expression", self.engine.last_execution["reason"])
        else:
            self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_key_dtypes_and_inner_left_joins(self):
        for dt in (pl.Int32, pl.Int64, pl.UInt32, pl.UInt64):
            fact = pl.DataFrame({
                "id": pl.Series([1, 2, None, 99, 3, 2, 1, 4], dtype=dt),
                "amount": pl.Series([10, 20, 5, 8, None, 15, 3, 7], dtype=pl.Int32),
            })
            dim = pl.DataFrame({
                "id": pl.Series([3, None, 4, 1, 2], dtype=dt),
                "region": pl.Series([11, 200, None, 12, 11], dtype=dt),
            })
            for how in ("left", "inner"):
                with self.subTest(dtype=dt, how=how):
                    q = (fact.lazy()
                         .filter(pl.col("amount") >= 5)
                         .join(dim.lazy(), on="id", how=how)
                         .group_by("region")
                         .agg(pl.len().alias("n"),
                              pl.col("amount").count().alias("cnt"),
                              pl.col("amount").sum().alias("s"),
                              pl.col("amount").min().alias("mn"),
                              pl.col("amount").max().alias("mx"))
                         .sort("region", nulls_last=True))
                    self._assert_matches(q, expect_metal=True, ordered=True)

    def test_dim_payload_and_dead_predicate_column_and_wrap(self):
        fact = pl.DataFrame({
            "id": pl.Series([0, 1, 2, 3, 4, 0, 1], dtype=pl.Int32),
            "qty": pl.Series([1_000_000, 2_000_000, 3, 4, 5, 1_500_000, 7], dtype=pl.Int32),
            "dead_flag": pl.Series([10, 20, 0, 30, 40, 50, 60], dtype=pl.Int32),
        })
        dim = pl.DataFrame({
            "id": pl.Series([0, 1, 2, 3], dtype=pl.Int32),
            "region": pl.Series([5, 2, 5, 1], dtype=pl.Int64),
            "price": pl.Series([2000, 2000, 10, 20], dtype=pl.Int32),
        })
        # Exercises Int32 multiplication & sum modulo 2^32 wrap (MA_OVERFLOW_WRAP),
        # dim payload column ref, dead predicate column elimination, and sorted finish.
        q = (fact.lazy()
             .filter((pl.col("dead_flag") > 0) & pl.col("qty").is_not_null())
             .join(dim.lazy(), on="id", how="left")
             .group_by("region")
             .agg((pl.col("qty") * pl.col("price")).sum().alias("wrap_rev"),
                  pl.len().alias("n"))
             .sort("region", nulls_last=True))
        self._assert_matches(q, expect_metal=True, ordered=True)

    def test_unfiltered_and_return_and_polars_after(self):
        fact = pl.DataFrame({
            "id": pl.Series([1, 2, 3, 4], dtype=pl.Int64),
            "amount": pl.Series([10, -5, 30, 40], dtype=pl.Int64),
        })
        dim = pl.DataFrame({
            "id": pl.Series([1, 2, 3], dtype=pl.Int64),
            "region": pl.Series([2, 1, 2], dtype=pl.Int64),
        })
        # finish == "return"
        q_ret = (fact.lazy()
                 .join(dim.lazy(), on="id", how="inner")
                 .group_by("region")
                 .agg(pl.col("amount").max().alias("mx")))
        self._assert_matches(q_ret, expect_metal=True, ordered=False)

        # finish == "polars" (unique left keys)
        q_post = (fact.lazy()
                  .filter(pl.col("amount") != 0)
                  .join(dim.lazy(), on="id", how="left")
                  .group_by("region")
                  .agg(pl.col("amount").sum().alias("s"))
                  .with_columns((pl.col("s") * 2).alias("s2"))
                  .sort("region", descending=True, nulls_last=True))
        self._assert_matches(q_post, expect_metal=True, ordered=True)

    def test_join_validation_and_duplicate_dim_preserved(self):
        fact_dup = pl.DataFrame({"id": [1, 1, 2], "amount": [5, 6, 7]})
        dim = pl.DataFrame({"id": [1, 2], "region": [10, 20]})
        q_1to1 = (fact_dup.lazy()
                  .filter(pl.col("amount") >= 5)
                  .join(dim.lazy(), on="id", how="inner", validate="1:1")
                  .group_by("region")
                  .agg(pl.col("amount").max().alias("mx")))
        with self.assertRaises(pl.exceptions.ComputeError):
            q_1to1.collect(engine=self.engine)

        dup_dim = pl.DataFrame({"id": [1, 1, 2], "region": [10, 11, 20]})
        q_dup_dim = (fact_dup.lazy()
                     .filter(pl.col("amount") >= 5)
                     .join(dup_dim.lazy(), on="id", how="inner")
                     .group_by("region")
                     .agg(pl.col("amount").sum().alias("s"))
                     .sort("region", nulls_last=True))
        self._assert_matches(q_dup_dim, expect_metal=False, ordered=True)

    def test_unsupported_plans_delegate_to_polars(self):
        fact = pl.DataFrame({"id": [1, 2], "amount": [5, 6], "f": [1.5, 2.5]})
        dim = pl.DataFrame({"id": [1, 2], "region": [10, 20]})
        unsupported = [
            fact.lazy().join(dim.lazy(), on="id", how="left", nulls_equal=True)
                .group_by("region").agg(pl.col("amount").sum()),
            fact.lazy().join(dim.lazy(), on="id", how="left")
                .group_by("region").agg((pl.col("amount") // 2).sum()),
            fact.lazy().join(dim.lazy(), on="id", how="left")
                .group_by("region").agg(pl.col("f").sum()),
            fact.lazy().join(dim.lazy(), on="id", how="left")
                .group_by("region").agg(pl.col("amount").std()),
        ]
        for q in unsupported:
            with self.subTest(plan=q.explain()):
                self._assert_matches(q, expect_metal=False, ordered=False)

    def test_ternary_null_cond_float_nan_cmp_and_literal_agg_parity(self):
        fact = pl.DataFrame({
            "id": pl.Series([1, 2, 3, 4], dtype=pl.Int64),
            "cond": pl.Series([True, False, None, None], dtype=pl.Boolean),
            "x": pl.Series([10, 20, 30, 40], dtype=pl.Int64),
            "y": pl.Series([1, 2, None, 4], dtype=pl.Int64),
            "f": pl.Series([float("nan"), 1.0, -0.0, float("inf")], dtype=pl.Float64),
            "f32": pl.Series([float("nan"), 1.0, 0.0, 2.0], dtype=pl.Float32),
        })
        dim = pl.DataFrame({
            "id": pl.Series([1, 2, 3, 4], dtype=pl.Int64),
            "region": pl.Series([10, 10, 20, 20], dtype=pl.Int64),
        })
        # Ternary NULL predicate must route to `otherwise` branch (Polars semantics) on Metal.
        for label, q in (
            ("when_agg_sum", fact.lazy().join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.when(pl.col("y") > 0).then(pl.col("x")).otherwise(pl.lit(999)).sum().alias("s"))
             .sort("region", nulls_last=True)),
            ("when_agg_count", fact.lazy().join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.when(pl.col("y") > 0).then(pl.col("x")).otherwise(pl.lit(999)).count().alias("c"))
             .sort("region", nulls_last=True)),
            ("when_pred_bool", fact.lazy().filter(pl.when(pl.col("cond")).then(False).otherwise(True))
             .join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.col("x").sum().alias("s"))
             .sort("region", nulls_last=True)),
            ("when_pred_cmp", fact.lazy().filter(pl.when(pl.col("y") > 0).then(False).otherwise(True))
             .join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.col("x").sum().alias("s"))
             .sort("region", nulls_last=True)),
        ):
            with self.subTest(case=label):
                self._assert_matches(q, expect_metal=True, ordered=True)

        # Float NaN total-order comparisons and column-free literal aggregations must delegate to Polars.
        for label, q in (
            ("nan_eq", fact.lazy().filter(pl.col("f") == pl.col("f")).join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.col("x").sum().alias("s")).sort("region", nulls_last=True)),
            ("nan_ne", fact.lazy().filter(pl.col("f") != pl.col("f")).join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.col("x").sum().alias("s")).sort("region", nulls_last=True)),
            ("nan_gt", fact.lazy().filter(pl.col("f") > 0.0).join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.col("x").sum().alias("s")).sort("region", nulls_last=True)),
            ("f32_nan_gt", fact.lazy().filter(pl.col("f32") > 2.0).join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.col("x").sum().alias("s")).sort("region", nulls_last=True)),
            ("lit_sum", fact.lazy().join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.lit(1, dtype=pl.Int32).sum().alias("s")).sort("region", nulls_last=True)),
            ("lit_count", fact.lazy().join(dim.lazy(), on="id", how="inner")
             .group_by("region").agg(pl.lit(1).count().alias("c")).sort("region", nulls_last=True)),
        ):
            with self.subTest(case=label):
                self._assert_matches(q, expect_metal=False, ordered=True)


if __name__ == "__main__":
    unittest.main()
