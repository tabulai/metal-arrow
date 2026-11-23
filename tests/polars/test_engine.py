"""Exercise the lazy engine through Polars' public collection entry points."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import NativeError, _ffi, polars as mp
    from metal_arrow._context import get_context


def frames():
    fact = pl.DataFrame({"customer_id": [1, 2, None, 7, 3, 2, 3, 4, 1],
                         "amount": [0, 5, 3, 8, None, -2, 6, 1, 7]})
    dim = pl.DataFrame({"customer_id": [3, None, 4, 1, 2],
                        "region_id": [11, 200, None, 12, 11]})
    return fact, dim


def star(fact, dim, *, predicate=None, count=None, total=None, names=("rows", "valid", "revenue"), aggs=None,
         how="left", nulls_equal=False, validate="m:m", descending=False, nulls_last=True):
    amount = pl.col("amount")
    if aggs is None:
        aggs = [pl.len().alias(names[0]), (amount.count() if count is None else count).alias(names[1]),
                (amount.sum() if total is None else total).alias(names[2])]
    return (
        fact.lazy().filter(amount > 0 if predicate is None else predicate)
        .join(dim.lazy(), on="customer_id", how=how, nulls_equal=nulls_equal, validate=validate)
        .group_by("region_id")
        .agg(*aggs)
        .sort("region_id", descending=descending, nulls_last=nulls_last)
    )


def reference_kernel(fact, dim, *, on, amount, region, threshold):
    """Mirror only the explicit kernel's fixed contract, irrespective of the original plan."""
    return (fact.filter(pl.col(amount) > threshold)
            .join(dim, on=on, how="left", maintain_order="left")
            .group_by(region, maintain_order=True)
            .agg(pl.len().alias("rows"), pl.col(amount).count().alias("valid"),
                 pl.col(amount).sum().alias("revenue")))


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.44.2", "requires engine-qualified Polars")
class PolarsEngineTests(unittest.TestCase):
    def setUp(self):
        from metal_arrow.polars import MetalEngine

        self.fact, self.dim = frames()
        self.engine = MetalEngine()
        self.assertIsNone(self.engine.last_execution)

    def test_collect_engine_preserves_aliases_nulls_and_output_schema(self):
        for names in (("rows", "valid", "revenue"), ("counted", "present", "total"), ("valid", "revenue", "rows")):
            with self.subTest(names=names):
                query = star(self.fact, self.dim, names=names)
                expected = query.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    actual = query.collect(engine=self.engine)
                kernel.assert_called_once()
                self.assertEqual(self.engine.last_execution["backend"], "metal")
                assert_frame_equal(actual, expected, check_exact=True)
                self.assertEqual(actual.rows(), [(11, 2, 2, 11), (12, 1, 1, 7), (None, 3, 3, 12)])

    def test_matched_filter_uses_the_actual_literal(self):
        query = star(self.fact, self.dim, predicate=pl.col("amount") > 6)
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        assert_frame_equal(actual, query.collect(), check_exact=True)

    def test_one_time_affinity_covers_plain_collect_and_eager_calls_stay_on_polars(self):
        query = star(self.fact, self.dim)
        expected = query.collect()
        eager = self.fact.join(self.dim, on="customer_id", how="left")
        with pl.Config(), patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            pl.Config.set_engine_affinity(self.engine)
            assert_frame_equal(query.collect(), expected, check_exact=True)
            assert_frame_equal(self.fact.join(self.dim, on="customer_id", how="left"), eager)
            kernel.assert_called_once()

    def test_similar_plans_keep_polars_semantics(self):
        amount = pl.col("amount")
        cases = {
            "inclusive bound": {"predicate": amount >= 0},
            "different reduction": {"total": amount.max()},
            "count another column": {"count": pl.col("customer_id").count()},
            "different reduction order": {"count": amount.sum(), "total": amount.count()},
            "descending": {"descending": True},
            "nulls first": {"nulls_last": False},
            "match null keys": {"nulls_equal": True},
            "inner join": {"how": "inner"},
        }
        for case, options in cases.items():
            with self.subTest(case=case):
                query = star(self.fact, self.dim, **options)
                with patch.object(mp, "fused_star_agg") as kernel:
                    assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                kernel.assert_not_called()
                self.assertEqual(self.engine.last_execution["backend"], "polars")
                self.assertTrue(self.engine.last_execution["reason"])

    def test_limits_other_dtypes_and_file_scans_delegate(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fact.parquet"
            self.fact.write_parquet(path)
            queries = [
                star(self.fact, self.dim).head(1),
                star(self.fact, self.dim).slice(1, 2),
                star(self.fact.with_columns(pl.col("amount").cast(pl.Int32)), self.dim),
                # After this join, region_id refers to the left payload.
                star(self.fact.with_columns(pl.lit(700, dtype=pl.Int64).alias("region_id")), self.dim),
                star(pl.scan_parquet(path), self.dim),
            ]
            for query in queries:
                with self.subTest(plan=query.explain()), patch.object(mp, "fused_star_agg") as kernel:
                    assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                    kernel.assert_not_called()

    def test_disabled_optimizations_use_stock_plan(self):
        query = star(self.fact, self.dim)
        options = pl.QueryOptFlags.none()
        with patch.object(mp, "fused_star_agg") as kernel:
            assert_frame_equal(query.collect(engine=self.engine, optimizations=options),
                               query.collect(optimizations=options), check_exact=True)
        kernel.assert_not_called()
        self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_native_rejection_preserves_duplicate_join_multiplicity(self):
        # Duplicate an actual matched key as well as an unreferenced key.
        extra = pl.DataFrame({"customer_id": [2, 99, 99], "region_id": [12, 3, 4]})
        query = star(self.fact, pl.concat([self.dim, extra]))
        expected = query.collect()
        error = NativeError(_ffi.ENOTSUP, "left lookup requires unique build keys")
        with pl.Config(), patch.object(mp, "fused_star_agg", side_effect=error):
            pl.Config.set_engine_affinity(self.engine)
            actual = query.collect()
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(actual["rows"].sum(), 7)
        self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_fallback_executes_user_code_once(self):
        calls = []

        def observe(batch):
            calls.append(batch.height)
            return batch

        expected = star(self.fact, self.dim).collect()
        query = star(self.fact.lazy().map_batches(observe, schema=self.fact.schema), self.dim)
        with patch.object(mp, "fused_star_agg") as kernel:
            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
        kernel.assert_not_called()
        self.assertEqual(len(calls), 1)

    def test_supported_plan_falls_back_when_metal_is_unavailable(self):
        query = star(self.fact, self.dim)
        with patch.object(mp, "get_context", return_value=SimpleNamespace(metal=False)) as context:
            assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
        context.assert_called_once()
        self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_constraints_on_repeated_left_keys_propagate_polars_error(self):
        fact = pl.concat([self.fact, pl.DataFrame({"customer_id": [2], "amount": [9]})])
        for validate in ("1:m", "1:1"):
            with self.subTest(validate=validate):
                query = star(fact, self.dim, validate=validate)
                with self.assertRaises(pl.exceptions.ComputeError) as expected:
                    query.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel):
                    with self.assertRaises(pl.exceptions.ComputeError) as actual:
                        query.collect(engine=self.engine)
                self.assertEqual(str(actual.exception), str(expected.exception))

    def test_join_validation_uses_only_filtered_matchable_keys(self):
        # Customer 2 repeats in the original input, but just one occurrence
        # survives. The two surviving null keys do not match a dimension key.
        null_row = pl.DataFrame({"customer_id": [None], "amount": [3]}, schema=self.fact.schema)
        fact = pl.concat([self.fact, null_row])
        for validate in ("1:m", "1:1", "m:1"):
            with self.subTest(validate=validate):
                query = star(fact, self.dim, validate=validate)
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                kernel.assert_called_once()

    def test_plan_callback_runs_once_on_offload(self):
        calls = []

        def record_schema(frame, schema):
            calls.append(schema)
            return frame

        query = star(self.fact, self.dim)
        expected = query.collect()
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.pipe_with_schema(record_schema).collect(engine=self.engine)
        kernel.assert_called_once()
        self.assertEqual(calls, [expected.schema])
        assert_frame_equal(actual, expected, check_exact=True)

    def test_physical_gpu_route_returns_stock_result(self):
        try:
            context = get_context()
        except OSError as error:
            self.skipTest(str(error))
        if not context.metal:
            self.skipTest("native Metal device unavailable")
        query = star(self.fact, self.dim)
        expected = query.collect()
        before = context.counters()["gpu_dispatches"]
        actual = query.collect(engine=self.engine)
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertGreater(context.counters()["gpu_dispatches"], before)


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.3.0", "requires oldest supported eager Polars")
class LegacyPolarsEngineTests(unittest.TestCase):
    def test_optional_engine_leaves_eager_api_importable(self):
        from metal_arrow.polars import MetalEngine, join

        with self.assertRaisesRegex(ImportError, "1.44.2"):
            MetalEngine()
        self.assertIs(join, mp.join)
