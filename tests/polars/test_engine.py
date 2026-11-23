"""Exercise the lazy engine through Polars' public collection entry points."""

from importlib.util import find_spec
import os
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


def revenue_by_region(fact, dim, *, threshold=0, validate="m:m"):
    """The aggregation alone: orders and revenue per region, in no defined row order."""
    amount = pl.col("amount")
    return (
        fact.lazy().filter(amount > threshold)
        .join(dim.lazy(), on="customer_id", how="left", validate=validate)
        .group_by("region_id")
        .agg(pl.len().alias("orders"), amount.sum().alias("revenue"))
    )


def after_aggregation(cutoff=8):
    """Everyday ways to finish the aggregation, and whether Polars defines the row order.

    Regions are unique, and the fixed fixtures give each region a different
    revenue and average, so the sorts by those columns have no ties.
    """
    orders, revenue = pl.col("orders"), pl.col("revenue")
    return {
        "default null order": (lambda q: q.sort("region_id"), True),
        "no sort": (lambda q: q, False),
        "descending": (lambda q: q.sort("region_id", descending=True), True),
        "descending, nulls last": (lambda q: q.sort("region_id", descending=True, nulls_last=True), True),
        "sort by the aggregate": (lambda q: q.sort("revenue", descending=True), True),
        "two sort keys": (lambda q: q.sort("orders", "region_id"), True),
        "with_columns": (lambda q: q.with_columns((revenue / orders).alias("average")).sort("average"), True),
        "filter on the aggregate": (lambda q: q.filter(revenue > cutoff).sort("region_id"), True),
        "filter without a sort": (lambda q: q.filter(revenue > cutoff), False),
        "first regions": (lambda q: q.sort("region_id", nulls_last=True).head(2), True),
        "first regions, default null order": (lambda q: q.sort("region_id").head(2), True),
        "last regions": (lambda q: q.sort("region_id").tail(2), True),
        "middle regions": (lambda q: q.sort("region_id", descending=True).slice(1, 1), True),
        "largest revenue": (lambda q: q.sort("revenue", descending=True).head(2), True),
        "top_k": (lambda q: q.top_k(2, by="revenue"), False),
        "select": (lambda q: q.select("revenue", "region_id").sort("region_id"), True),
        "rename": (lambda q: q.rename({"revenue": "sales"}).sort("sales"), True),
        "drop": (lambda q: q.drop("orders").sort("region_id"), True),
        "unique": (lambda q: q.unique().sort("region_id"), True),
        "row index": (lambda q: q.sort("region_id").with_row_index("position"), True),
        "second aggregation": (lambda q: q.group_by((orders % 2).alias("odd")).agg(revenue.max()).sort("odd"), True),
        "summary": (lambda q: q.select(pl.len().alias("regions"), revenue.max()), True),
    }


def assert_same_rows(test, actual, expected, ordered):
    """Compare with stock; sort both sides only where the query leaves the order open."""
    if not ordered:
        test.assertEqual(actual.schema, expected.schema)
        actual, expected = actual.sort(actual.columns), expected.sort(expected.columns)
    assert_frame_equal(actual, expected, check_exact=True)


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

    def test_other_dtypes_and_file_scans_delegate(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fact.parquet"
            self.fact.write_parquet(path)
            queries = [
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

    def test_polars_finishes_the_query_after_the_aggregation(self):
        for name, (finish, ordered) in after_aggregation().items():
            with self.subTest(after=name):
                query = finish(revenue_by_region(self.fact, self.dim))
                expected = query.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    actual = query.collect(engine=self.engine)
                kernel.assert_called_once()
                self.assertEqual(self.engine.last_execution["backend"], "metal", self.engine.last_execution)
                assert_same_rows(self, actual, expected, ordered)

    def test_physical_gpu_route_finishes_everyday_queries(self):
        try:
            context = get_context()
        except OSError as error:
            self.skipTest(str(error))
        if not context.metal:
            self.skipTest("native Metal device unavailable")
        for name, (finish, ordered) in after_aggregation().items():
            with self.subTest(after=name):
                query = finish(revenue_by_region(self.fact, self.dim))
                expected = query.collect()
                before = context.counters()["gpu_dispatches"]
                actual = query.collect(engine=self.engine)
                self.assertEqual(self.engine.last_execution["backend"], "metal", self.engine.last_execution)
                self.assertGreater(context.counters()["gpu_dispatches"], before)
                assert_same_rows(self, actual, expected, ordered)

    def test_group_order_request_that_polars_drops_does_not_matter(self):
        amount = pl.col("amount")
        query = (self.fact.lazy().filter(amount > 0).join(self.dim.lazy(), on="customer_id", how="left")
                 .group_by("region_id", maintain_order=True)
                 .agg(pl.len().alias("orders"), amount.sum().alias("revenue")))
        # The default join has no defined row order, so Polars plans an unordered aggregation.
        self.assertIn("AGGREGATE[maintain_order: false]", query.explain())
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        self.assertEqual(self.engine.last_execution["backend"], "metal")
        assert_same_rows(self, actual, query.collect(), ordered=False)

    def test_limit_without_a_sort_keeps_real_groups(self):
        query = revenue_by_region(self.fact, self.dim)
        groups = query.collect()
        for limited in (query.head(2), query.tail(2), query.slice(1, 5), query.head(2).filter(pl.col("orders") > 0)):
            with self.subTest(plan=limited.explain()):
                expected = limited.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    actual = limited.collect(engine=self.engine)
                kernel.assert_called_once()
                self.assertEqual(self.engine.last_execution["backend"], "metal")
                # Polars does not define which two of the three groups remain.
                self.assertEqual(actual.schema, expected.schema)
                self.assertEqual((actual.height, expected.height), (2, 2))
                self.assertEqual(actual["region_id"].n_unique(), 2)
                unknown = actual.join(groups, on=actual.columns, how="anti", nulls_equal=True)
                self.assertEqual(unknown.height, 0, unknown)

    def test_user_code_after_the_aggregation_runs_once_on_the_real_groups(self):
        seen = []

        def observe(frame):
            seen.append(frame)
            return frame

        groups = revenue_by_region(self.fact, self.dim).sort("region_id").collect()
        # The surviving non-null customer keys are unique, so every validation passes.
        for validate in ("m:m", "m:1", "1:m", "1:1"):
            with self.subTest(validate=validate):
                seen.clear()
                query = revenue_by_region(self.fact, self.dim, validate=validate).map_batches(observe).sort("region_id")
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    actual = query.collect(engine=self.engine)
                kernel.assert_called_once()
                self.assertEqual(self.engine.last_execution["backend"], "metal")
                assert_frame_equal(actual, groups, check_exact=True)
                # The join validation pass stops before this function could see a witness row.
                self.assertEqual(len(seen), 1)
                assert_frame_equal(seen[0].sort("region_id"), groups, check_exact=True)

    def test_repeated_left_keys_fail_before_later_operations_run(self):
        ran = []

        def observe(frame):
            ran.append(frame.height)
            return frame

        fact = pl.concat([self.fact, pl.DataFrame({"customer_id": [2], "amount": [9]})])
        for validate in ("1:m", "1:1"):
            with self.subTest(validate=validate):
                query = revenue_by_region(fact, self.dim, validate=validate).map_batches(observe).sort("region_id")
                with self.assertRaises(pl.exceptions.ComputeError) as expected:
                    query.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    with self.assertRaises(pl.exceptions.ComputeError) as actual:
                        query.collect(engine=self.engine)
                kernel.assert_called_once()
                self.assertEqual(str(actual.exception), str(expected.exception))
                self.assertIsNone(self.engine.last_execution)
                self.assertEqual(ran, [])

    def test_native_rejection_leaves_later_operations_to_one_polars_run(self):
        ran = []

        def observe(frame):
            ran.append(frame.height)
            return frame

        # Customer 2 now matches two regions, which the fused operation rejects.
        dim = pl.concat([self.dim, pl.DataFrame({"customer_id": [2, 99, 99], "region_id": [12, 3, 4]})])
        doubled = (pl.col("revenue") * 2).alias("doubled")
        expected = revenue_by_region(self.fact, dim).with_columns(doubled).sort("region_id").collect()
        query = revenue_by_region(self.fact, dim).map_batches(observe).with_columns(doubled).sort("region_id")
        error = NativeError(_ffi.ENOTSUP, "left lookup requires unique build keys")
        with patch.object(mp, "fused_star_agg", side_effect=error) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(actual["orders"].sum(), 7)
        self.assertEqual(ran, [expected.height])
        self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_later_operations_fail_or_succeed_as_they_do_on_the_real_groups(self):
        def fail(frame):
            raise ValueError(f"cannot use {frame.height} regions")

        # The validation witness forms a single group. Index 2 exists only in the real result.
        third = revenue_by_region(self.fact, self.dim).select(pl.col("revenue").sort().gather(2))
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            assert_frame_equal(third.collect(engine=self.engine), third.collect(), check_exact=True)
        kernel.assert_called_once()
        self.assertEqual(self.engine.last_execution["backend"], "metal")

        for query in (revenue_by_region(self.fact, self.dim).map_batches(fail).sort("region_id"),
                      revenue_by_region(self.fact, self.dim).select(pl.col("revenue").gather(3))):
            with self.subTest(plan=query.explain()):
                with self.assertRaises(Exception) as expected:
                    query.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    with self.assertRaises(type(expected.exception)) as actual:
                        query.collect(engine=self.engine)
                kernel.assert_called_once()
                self.assertEqual(str(actual.exception), str(expected.exception))
                self.assertIsNone(self.engine.last_execution)

    def test_second_planning_pass_repeats_only_plan_time_callbacks(self):
        planned, executed = [], []

        def record_schema(frame, schema):
            planned.append(schema)
            return frame

        def record_rows(frame):
            executed.append(frame.height)
            return frame

        expected = revenue_by_region(self.fact, self.dim).sort("region_id").collect()
        query = (revenue_by_region(self.fact, self.dim).pipe_with_schema(record_schema)
                 .map_batches(record_rows).sort("region_id"))
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        assert_frame_equal(actual, expected, check_exact=True)
        # Polars plans this query once to validate the join and once to finish it.
        # It executes the operations after the aggregation a single time.
        self.assertEqual(planned, [expected.schema, expected.schema])
        self.assertEqual(executed, [expected.height])

    def test_query_that_plans_differently_the_second_time_runs_on_polars(self):
        calls = []

        def unstable(frame, schema):
            calls.append(schema)
            return frame if len(calls) == 1 else frame.filter(pl.col("customer_id") != 3)

        def build():
            return (self.fact.lazy().pipe_with_schema(unstable).filter(pl.col("amount") > 0)
                    .join(self.dim.lazy(), on="customer_id", how="left").group_by("region_id")
                    .agg(pl.len().alias("orders"), pl.col("amount").sum().alias("revenue")).sort("region_id"))

        calls.append(None)  # Stock plans once; give it the query the second pass will see.
        expected = build().collect()
        calls.clear()
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = build().collect(engine=self.engine)
        kernel.assert_called_once()
        self.assertEqual(len(calls), 2)
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_sinks_and_aggregates_combined_with_other_frames_stay_on_polars(self):
        groups = revenue_by_region(self.fact, self.dim)
        names = pl.DataFrame({"region_id": [11, 12], "name": ["north", "south"]}).lazy()
        queries = {
            "joined": groups.join(names, on="region_id", how="left").sort("region_id"),
            "concatenated": pl.concat([groups, groups]).sort("region_id", "orders"),
        }
        for name, query in queries.items():
            with self.subTest(query=name), patch.object(mp, "fused_star_agg") as kernel:
                assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                kernel.assert_not_called()
                self.assertEqual(self.engine.last_execution["backend"], "polars")
        with TemporaryDirectory() as directory, patch.object(mp, "fused_star_agg") as kernel:
            path = Path(directory) / "regions.parquet"
            groups.sort("region_id").sink_parquet(path, engine=self.engine)
            kernel.assert_not_called()
            assert_frame_equal(pl.read_parquet(path), groups.sort("region_id").collect(), check_exact=True)

    def test_unrelated_plans_run_unchanged(self):
        # The search for the aggregation visits nodes of every collected query.
        lazy, dim, amount = self.fact.lazy(), self.dim.lazy(), pl.col("amount")
        nested = pl.DataFrame({"g": ["a", "b", "a"], "values": [[1, 2], [], None],
                               "pair": [{"p": 1, "q": "u"}, None, {"p": 3, "q": "w"}]}).lazy()
        groups = revenue_by_region(self.fact, self.dim)
        plans = {
            "scan": lazy,
            "filter": lazy.filter(amount > 0),
            "window": lazy.with_columns(amount.sum().over("customer_id").alias("per_customer")),
            "sort and slice": lazy.sort("customer_id", "amount", nulls_last=True).slice(2, 4),
            "empty limit": lazy.head(0),
            "unique": lazy.unique(subset="customer_id", keep="first", maintain_order=True),
            "row index": lazy.with_row_index().rename({"amount": "value"}),
            "reduction": lazy.select(amount.sum(), pl.len()),
            "explode": nested.select("g", "values").explode("values", empty_as_null=True),
            "unnest": nested.select("g", "pair").unnest("pair"),
            "unpivot": lazy.unpivot(),
            "ordered groups": lazy.group_by("customer_id", maintain_order=True).agg(amount.sum()),
            "two group keys": lazy.group_by("customer_id", "amount").agg(pl.len()).sort("customer_id", "amount"),
            "groups without aggregates": lazy.group_by("customer_id").agg().sort("customer_id"),
            "map_groups": lazy.group_by("customer_id").map_groups(lambda frame: frame.head(1), schema=self.fact.schema)
                              .sort("customer_id"),
            "inner join": lazy.join(dim, on="customer_id", how="inner").sort("customer_id", "amount"),
            "full join": lazy.join(dim, on="customer_id", how="full").sort("customer_id", "amount", "region_id"),
            "anti join": lazy.join(dim, on="customer_id", how="anti").sort("customer_id", "amount"),
            "self join": lazy.join(lazy, on="customer_id").sort("customer_id", "amount", "amount_right"),
            "concat": pl.concat([lazy, lazy]),
            "cache": lazy.cache().filter(amount > 0),
            "map_batches": lazy.map_batches(lambda frame: frame.head(4)),
            "group after map_batches": lazy.map_batches(lambda frame: frame).group_by("customer_id").agg(amount.sum())
                                           .sort("customer_id"),
            "pipe_with_schema": lazy.pipe_with_schema(lambda frame, schema: frame.select(list(schema)[::-1])),
            "top_k": lazy.top_k(3, by="amount"),
            "sql": pl.SQLContext(fact=self.fact).execute(
                "SELECT customer_id, SUM(amount) AS total FROM fact GROUP BY customer_id ORDER BY customer_id"),
            "unfiltered fact": lazy.join(dim, on="customer_id", how="left").group_by("region_id").agg(amount.sum())
                                   .sort("region_id"),
            "two fact filters": lazy.filter(amount > 0).filter(pl.col("customer_id") > 1)
                                    .join(dim, on="customer_id", how="left").group_by("region_id").agg(amount.sum())
                                    .sort("region_id"),
            "grouped by the join key": lazy.filter(amount > 0).join(dim, on="customer_id", how="left")
                                           .group_by("customer_id").agg(amount.sum()).sort("customer_id"),
            "ordered join and groups": lazy.filter(amount > 0)
                                           .join(dim, on="customer_id", how="left", maintain_order="left")
                                           .group_by("region_id", maintain_order=True).agg(amount.sum()),
            "aggregate on the right of a join": dim.join(groups, on="region_id", how="left").sort("customer_id"),
            # Polars moves these steps into the aggregation or below it.
            "filter on the region": groups.filter(pl.col("region_id") > 11).sort("region_id"),
            "only regions with a name": groups.filter(pl.col("region_id").is_not_null()).sort("region_id"),
            "select without the sum": groups.select("region_id", "orders").sort("region_id"),
            "drop the sum": groups.drop("revenue").sort("region_id"),
            "empty limit after the aggregation": groups.head(0),
        }
        for name, plan in plans.items():
            with self.subTest(plan=name), patch.object(mp, "fused_star_agg") as kernel:
                assert_frame_equal(plan.collect(engine=self.engine), plan.collect(), check_exact=True)
                kernel.assert_not_called()
                self.assertEqual(self.engine.last_execution["backend"], "polars")
                self.assertTrue(self.engine.last_execution["reason"])

    def test_panic_on_error_mode_keeps_later_operations_on_polars(self):
        # Polars chooses its error behavior at the first error of the process.
        with self.assertRaises(pl.exceptions.ColumnNotFoundError):
            self.fact.select("missing")
        query = revenue_by_region(self.fact, self.dim).sort("region_id")
        expected = query.collect()
        with patch.dict(os.environ, {"POLARS_PANIC_ON_ERR": "1"}), patch.object(mp, "fused_star_agg") as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_not_called()
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(self.engine.last_execution["backend"], "polars")
        self.assertIn("POLARS_PANIC_ON_ERR", self.engine.last_execution["reason"])


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.3.0", "requires oldest supported eager Polars")
class LegacyPolarsEngineTests(unittest.TestCase):
    def test_optional_engine_leaves_eager_api_importable(self):
        from metal_arrow.polars import MetalEngine, join

        with self.assertRaisesRegex(ImportError, "1.44.2"):
            MetalEngine()
        self.assertIs(join, mp.join)
