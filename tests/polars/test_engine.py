"""Exercise the lazy engine through Polars' public collection entry points."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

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


# Polars reads POLARS_PANIC_ON_ERR and POLARS_BACKTRACE_IN_ERR once, at the
# first error of the process, so these queries run in a fresh interpreter.
ERROR_MODE_QUERIES = """
import json
import os
import sys
from unittest.mock import patch

import polars as pl
from metal_arrow import polars as mp
from test_engine import frames, reference_kernel, revenue_by_region

fact, dim = frames()
repeated = pl.concat([fact, pl.DataFrame({"customer_id": [2], "amount": [9]})])
endings = {
    "aggregation": lambda query: query,
    "limit": lambda query: query.head(2),
    "sort": lambda query: query.sort("region_id", nulls_last=True),
    "descending": lambda query: query.sort("region_id", descending=True),
}
engine = mp.MetalEngine()


def outcome(collect):
    with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
        try:
            frame = collect()
        except BaseException as error:  # pyo3's PanicException is not an Exception
            return {"error": type(error).__name__, "message": str(error).split("\\n")[0],
                    "backtrace": "Rust backtrace" in str(error), "kernel": kernel.call_count}
    return {"rows": frame.rows(), "kernel": kernel.call_count}


# Initialize the error strategy before the valid collections.
probe = outcome(lambda: revenue_by_region(repeated, dim, validate="1:1").collect())
if sys.argv[1] == "cached-panic":
    del os.environ["POLARS_PANIC_ON_ERR"]

sources = [("unique", fact)]
if sys.argv[1] != "panic":
    sources.append(("repeated", repeated))
cases = []
for left, source in sources:
    for ending, finish in endings.items():
        for validate in ("m:m", "1:m", "1:1"):
            if sys.argv[1] == "cached-panic" and left == "repeated" and validate != "m:m":
                continue
            query = finish(revenue_by_region(source, dim, validate=validate))
            case = {"left": left, "ending": ending, "validate": validate,
                    "groups": revenue_by_region(source, dim).collect().rows(), "stock": outcome(query.collect)}
            case["engine"] = outcome(lambda: query.collect(engine=engine))
            case["execution"] = engine.last_execution
            cases.append(case)
print(json.dumps({"cases": cases, "probe": probe}))
"""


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
        accelerated_by_star_expr = {
            "inclusive bound",
            "different reduction",
            "count another column",
            "different reduction order",
            "inner join",
        }
        has_metal = get_context().metal
        for case, options in cases.items():
            with self.subTest(case=case):
                query = star(self.fact, self.dim, **options)
                with patch.object(mp, "fused_star_agg") as kernel:
                    assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                kernel.assert_not_called()
                expected_backend = "metal" if (has_metal and case in accelerated_by_star_expr) else "polars"
                self.assertEqual(self.engine.last_execution["backend"], expected_backend)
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
                kernel.assert_not_called()
                self.assertEqual(str(actual.exception), str(expected.exception))
                self.assertIsNone(self.engine.last_execution)
                self.assertEqual(ran, [])

    def test_duplicate_after_the_fact_prefix_still_validates(self):
        keys = [*range(5000), 4999]
        fact = pl.DataFrame({"customer_id": keys, "amount": [1] * len(keys)})
        for nulls_last in (True, False):
            with self.subTest(nulls_last=nulls_last):
                query = revenue_by_region(fact, self.dim, validate="1:1").sort("region_id", nulls_last=nulls_last)
                with self.assertRaises(pl.exceptions.ComputeError) as stock:
                    query.collect()
                with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    with self.assertRaises(pl.exceptions.ComputeError) as actual:
                        query.collect(engine=self.engine)
                self.assertEqual(str(actual.exception), str(stock.exception))
                self.assertEqual(kernel.call_count, int(nulls_last))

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

    def test_plan_time_and_execution_callbacks_each_run_once(self):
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
        self.assertEqual(planned, [expected.schema])
        self.assertEqual(executed, [expected.height])

    def test_each_collection_uses_its_own_plan_shape(self):
        calls = []

        def unstable(frame, schema):
            calls.append(schema)
            return frame if len(calls) == 1 else frame.filter(pl.col("customer_id") != 3)

        changed = self.fact.filter(pl.col("customer_id") != 3)
        expected = [revenue_by_region(fact, self.dim).sort("region_id").collect()
                    for fact in (self.fact, changed)]
        query = revenue_by_region(self.fact.lazy().pipe_with_schema(unstable), self.dim).sort("region_id")
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            assert_frame_equal(query.collect(engine=self.engine), expected[0], check_exact=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(self.engine.last_execution["backend"], "metal")
            assert_frame_equal(query.collect(engine=self.engine), expected[1], check_exact=True)
        kernel.assert_called_once()
        self.assertEqual(len(calls), 2)
        # Second collection changes the fact filter shape; S3 generalized star_expr_agg
        # handles compound fact predicates on Metal without reusing fused_star_agg.
        self.assertEqual(self.engine.last_execution["backend"], "metal" if get_context().metal else "polars")

    def test_each_collection_uses_the_fact_rows_from_its_own_plan(self):
        facts = self.fact, self.fact.with_columns(pl.col("amount") * 10)
        plans = [revenue_by_region(fact, self.dim) for fact in facts]
        planned = []

        def choose_plan(_frame, _schema):
            plan = plans[len(planned)]
            planned.append(plan)
            return plan

        query = plans[0].pipe_with_schema(choose_plan).sort("region_id")
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            for count, plan in enumerate(plans, 1):
                assert_frame_equal(query.collect(engine=self.engine), plan.sort("region_id").collect(),
                                   check_exact=True)
                self.assertEqual(len(planned), count)
                self.assertEqual(self.engine.last_execution["backend"], "metal")
        self.assertEqual(kernel.call_count, 2)

    def test_each_collection_checks_the_join_validation_of_its_own_plan(self):
        fact = pl.concat([self.fact, pl.DataFrame({"customer_id": [2], "amount": [9]})])
        permissive = revenue_by_region(fact, self.dim, validate="m:m")
        strict = revenue_by_region(fact, self.dim, validate="1:1")
        planned = []

        def choose_plan(_frame, _schema):
            plan = (permissive, strict)[len(planned)]
            planned.append(plan)
            return plan

        query = permissive.pipe_with_schema(choose_plan).sort("region_id")
        with self.assertRaises(pl.exceptions.ComputeError) as stock:
            strict.sort("region_id").collect()
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.collect(engine=self.engine)
            assert_frame_equal(actual, permissive.sort("region_id").collect(), check_exact=True)
            self.assertEqual(len(planned), 1)
            self.assertEqual(self.engine.last_execution["backend"], "polars")
            with self.assertRaises(pl.exceptions.ComputeError) as error:
                query.collect(engine=self.engine)
        kernel.assert_not_called()
        self.assertEqual(len(planned), 2)
        self.assertEqual(str(error.exception), str(stock.exception))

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
        accelerated_by_star_expr = {
            "two fact filters",
            "select without the sum",
            "drop the sum",
        }
        has_metal = get_context().metal
        for name, plan in plans.items():
            with self.subTest(plan=name), patch.object(mp, "fused_star_agg") as kernel:
                assert_frame_equal(plan.collect(engine=self.engine), plan.collect(), check_exact=True)
                kernel.assert_not_called()
                expected_backend = "metal" if (has_metal and name in accelerated_by_star_expr) else "polars"
                self.assertEqual(self.engine.last_execution["backend"], expected_backend)
                self.assertTrue(self.engine.last_execution["reason"])

    def test_panic_on_error_mode_keeps_every_claimed_query_on_polars(self):
        # Polars chooses its error behavior at the first error of the process,
        # so this only checks the engine's decision; see the next test.
        with self.assertRaises(pl.exceptions.ColumnNotFoundError):
            self.fact.select("missing")
        groups = revenue_by_region(self.fact, self.dim, validate="1:1")
        endings = {
            "aggregation": (groups, False),
            "sort": (groups.sort("region_id", nulls_last=True), True),
            "descending": (groups.sort("region_id", descending=True), True),
        }
        for name, (query, ordered) in endings.items():
            with self.subTest(ending=name):
                expected = query.collect()
                with patch.dict(os.environ, {"POLARS_PANIC_ON_ERR": "1"}), \
                        patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
                    actual = query.collect(engine=self.engine)
                kernel.assert_not_called()
                assert_same_rows(self, actual, expected, ordered)
                self.assertEqual(self.engine.last_execution["backend"], "polars")
                self.assertIn("POLARS_PANIC_ON_ERR", self.engine.last_execution["reason"])

    def _collect_in_error_mode(self, variable, mode):
        package = Path(mp.__file__).resolve().parents[1]
        tests = Path(__file__).resolve().parent
        env = {name: value for name, value in os.environ.items()
               if name not in ("POLARS_PANIC_ON_ERR", "POLARS_BACKTRACE_IN_ERR")}
        env[variable] = "1"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(package), str(tests), env.get("PYTHONPATH")]))
        result = subprocess.run([sys.executable, "-B", "-c", ERROR_MODE_QUERIES, mode],
                                env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def _assert_same_groups(self, case, actual, expected):
        actual = [tuple(row) for row in actual]
        if case["ending"] != "limit":
            self.assertEqual(sorted(actual, key=repr), sorted(map(tuple, expected), key=repr))
            return
        # Polars does not define which groups a limit without a sort keeps.
        self.assertEqual(len(actual), 2)
        self.assertLessEqual(set(actual), set(map(tuple, case["groups"])))

    def test_panic_on_error_from_process_start_never_panics_a_claimed_query(self):
        report = self._collect_in_error_mode("POLARS_PANIC_ON_ERR", "panic")
        self.assertEqual(report["probe"]["error"], "PanicException", "Polars did not run in panic mode")
        self.assertEqual(len(report["cases"]), 12)
        for case in report["cases"]:
            with self.subTest(ending=case["ending"], validate=case["validate"]):
                self.assertIn("rows", case["stock"], case["stock"])
                self.assertIn("rows", case["engine"], case["engine"])
                self._assert_same_groups(case, case["engine"]["rows"], case["stock"]["rows"])
                self.assertEqual(case["engine"]["kernel"], 0)
                self.assertEqual(case["execution"]["backend"], "polars")
                self.assertIn("POLARS_PANIC_ON_ERR", case["execution"]["reason"])

    def test_unsetting_panic_on_error_after_the_first_error_keeps_valid_queries_safe(self):
        report = self._collect_in_error_mode("POLARS_PANIC_ON_ERR", "cached-panic")
        self.assertEqual(report["probe"]["error"], "PanicException", "Polars did not run in panic mode")
        self.assertEqual(len(report["cases"]), 16)
        for case in report["cases"]:
            with self.subTest(left=case["left"], ending=case["ending"], validate=case["validate"]):
                self.assertIn("rows", case["stock"], case["stock"])
                self.assertIn("rows", case["engine"], case["engine"])
                self._assert_same_groups(case, case["engine"]["rows"], case["stock"]["rows"])

    def test_backtraces_in_error_messages_keep_validated_queries_on_metal(self):
        report = self._collect_in_error_mode("POLARS_BACKTRACE_IN_ERR", "backtrace")
        self.assertTrue(report["probe"]["backtrace"], "Polars did not add backtraces")
        self.assertEqual(len(report["cases"]), 24)
        for case in report["cases"]:
            with self.subTest(left=case["left"], ending=case["ending"], validate=case["validate"]):
                stock, engine = case["stock"], case["engine"]
                accelerates = case["left"] == "unique" or case["ending"] != "descending"
                self.assertEqual(engine["kernel"], int(accelerates))
                if case["left"] == "repeated" and case["validate"] != "m:m":
                    # Backtraces differ between the two runs; the error does not.
                    self.assertEqual(stock["error"], "ComputeError")
                    self.assertEqual((engine["error"], engine["message"]), (stock["error"], stock["message"]))
                    self.assertIsNone(case["execution"])
                    continue
                self.assertIn("rows", engine, engine)
                self._assert_same_groups(case, engine["rows"], stock["rows"])
                self.assertEqual(case["execution"]["backend"], "metal" if accelerates else "polars")

    def test_unexpected_errors_while_matching_fall_back_to_polars(self):
        from metal_arrow import _polars_star_plan as star_plan

        query = revenue_by_region(self.fact, self.dim).sort("region_id", nulls_last=True)
        expected = query.collect()
        with patch.object(star_plan, "_sorts_ascending_nulls_last", side_effect=AttributeError("unexpected view")), \
                patch.object(mp, "fused_star_agg") as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_not_called()
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertEqual(self.engine.last_execution["backend"], "polars")
        self.assertIn("AttributeError: unexpected view", self.engine.last_execution["reason"])

        # The failure belongs to the second group_by. The star aggregation below it still qualifies.
        match, matched = star_plan._match, []

        def fail_first(*args):
            matched.append(args[1])
            if len(matched) == 1:
                raise IndexError("unexpected view")
            return match(*args)

        query = (revenue_by_region(self.fact, self.dim).group_by((pl.col("orders") % 2).alias("odd"))
                 .agg(pl.col("revenue").max()).sort("odd"))
        with patch.object(star_plan, "_match", side_effect=fail_first), \
                patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        # The error came from the first aggregation visited, not the one that ran on Metal.
        self.assertNotEqual(matched[0], matched[1])
        assert_frame_equal(actual, query.collect(), check_exact=True)
        self.assertEqual(self.engine.last_execution["backend"], "metal")

    def test_plan_time_callbacks_above_the_aggregation_follow_each_plan(self):
        def sampler():
            cutoffs, seen = iter([0, 1000]), []

            def keep_large(frame, schema):
                seen.append(next(cutoffs))
                return frame.filter(pl.col("revenue") > seen[-1])

            return keep_large, seen

        groups = revenue_by_region(self.fact, self.dim)
        keep_large, seen = sampler()
        stock = groups.pipe_with_schema(keep_large).sort("region_id").collect()
        self.assertEqual((seen, stock.height), ([0], 3))

        keep_large, seen = sampler()
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            query = groups.pipe_with_schema(keep_large).sort("region_id")
            assert_frame_equal(query.collect(engine=self.engine), stock, check_exact=True)
            self.assertEqual(seen, [0])
            self.assertEqual(self.engine.last_execution["backend"], "metal")
            expected = groups.filter(pl.col("revenue") > 1000).sort("region_id").collect()
            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
            self.assertEqual(seen, [0, 1000])
            self.assertEqual(self.engine.last_execution["backend"], "metal")
        self.assertEqual(kernel.call_count, 2)

        # A callback that leaves the aggregation as the end of the query plans once.
        calls = []

        def unchanged(frame, schema):
            calls.append(schema)
            return frame

        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = groups.pipe_with_schema(unchanged).collect(engine=self.engine)
        kernel.assert_called_once()
        self.assertEqual(len(calls), 1)
        assert_same_rows(self, actual, groups.collect(), ordered=False)

    def test_threads_share_one_engine_for_queries_polars_finishes(self):
        endings = after_aggregation()
        names = ["no sort", "descending", "sort by the aggregate", "with_columns", "row index",
                 "second aggregation", "summary"]

        def collect(index):
            finish, ordered = endings[names[index % len(names)]]
            # Each query has its own totals, so results that cross threads cannot match.
            fact = self.fact.with_columns(pl.col("amount") * (index + 1))
            query = finish(revenue_by_region(fact, self.dim))
            expected = query.collect()
            actual = query.collect(engine=self.engine)
            return names[index % len(names)], ordered, actual, expected, self.engine.last_execution

        # The reference kernel keeps the native library out of this check of the engine's own state.
        with patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel, \
                ThreadPoolExecutor(8) as pool:
            results = list(pool.map(collect, range(112)))
        self.assertEqual(kernel.call_count, len(results))
        for name, ordered, actual, expected, report in results:
            with self.subTest(after=name):
                self.assertEqual(report["backend"], "metal", report)
                assert_same_rows(self, actual, expected, ordered)

    def test_profiling_runs_the_query_on_polars(self):
        query = revenue_by_region(self.fact, self.dim).sort("revenue")
        expected = query.collect()
        with warnings.catch_warnings(), patch.object(mp, "fused_star_agg") as kernel:
            warnings.simplefilter("ignore", DeprecationWarning)  # LazyFrame.profile since Polars 1.43
            profiles = [query.profile(engine=self.engine)]
            with pl.Config():
                pl.Config.set_engine_affinity(self.engine)
                profiles.append(query.profile())
        kernel.assert_not_called()
        # LazyFrame.profile does not call an engine's collect().
        self.assertIsNone(self.engine.last_execution)
        for frame, timings in profiles:
            assert_frame_equal(frame, expected, check_exact=True)
            self.assertEqual(timings.columns, ["node", "start", "end"])

    def test_timed_run_leaves_the_plan_to_polars(self):
        def profile(_engine, lf, *, optimizations, background=False, post_opt_callback=None):
            # Hand the engine's plan callback a run that Polars times, as profile() does.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                frame, _ = lf.profile(optimizations=optimizations, post_opt_callback=post_opt_callback)
            return frame

        query = revenue_by_region(self.fact, self.dim).sort("region_id", nulls_last=True)
        with patch.object(pl.InMemoryEngine, "collect", profile), \
                patch.object(mp, "fused_star_agg", side_effect=reference_kernel) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_not_called()
        assert_frame_equal(actual, query.collect(), check_exact=True)
        self.assertEqual(self.engine.last_execution, {"backend": "polars", "reason": "Polars is profiling the query"})


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.3.0", "requires oldest supported eager Polars")
class LegacyPolarsEngineTests(unittest.TestCase):
    def test_optional_engine_leaves_eager_api_importable(self):
        from metal_arrow.polars import MetalEngine, join

        with self.assertRaisesRegex(ImportError, "1.44.2"):
            MetalEngine()
        self.assertIs(join, mp.join)
