"""End-to-end checks for the star query over multiple Parquet files."""

from importlib.util import find_spec
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory, TemporaryFile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import NativeError, _ffi, polars as mp
    from metal_arrow._context import get_context
    from test_engine import after_aggregation, assert_same_rows


@unittest.skipUnless(find_spec("polars") and pl.__version__ == "1.44.2", "requires engine-qualified Polars")
class ParquetStarQualification(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        # Every fact file has one complete row group with amounts <= 0.
        # Later groups contain matches, unmatched keys, nulls and unused payloads.
        for part, (keys, amounts) in enumerate((
            ([1, 1, 1, None, 2, 3], [-7, 0, 10, 5, None, 4]),
            ([2, 999, 2, 4, 999, 1], [-8, 0, 7, 11, 6, 3]),
        )):
            self.write_part("fact", part, {"customer_id": keys, "amount": amounts,
                                          "memo": ["unused"] * 6, "rate": [1.75] * 6})
        for part, (keys, regions) in enumerate((
            ([1, 3, 77, 36], [10, 20, -7, 14]),
            ([2, 4, None, 88], [10, None, 99, -2]),
        )):
            self.write_part("dim", part, {"customer_id": keys, "region_id": regions,
                                         "name": ["unused"] * 4, "active": [True] * 4})
        self.engine = mp.MetalEngine()

    def write_part(self, table, part, columns):
        path = self.root / f"{table}-{part}.parquet"
        pq.write_table(pa.table(columns), path, row_group_size=2, write_statistics=True)
        metadata = pq.read_metadata(path)
        self.assertEqual(metadata.num_row_groups, 3 if table == "fact" else 2)
        if table == "fact":
            self.assertLessEqual(metadata.row_group(0).column(1).statistics.max, 0)

    def scan(self, table):
        return pl.scan_parquet(self.root / f"{table}-*.parquet")

    @staticmethod
    def revenue(fact, dim, *aggregates, validate="m:m", threshold=0):
        return (fact.filter(pl.col("amount") > threshold)
                .join(dim, how="left", on="customer_id", validate=validate)
                .group_by("region_id").agg(*aggregates).sort("region_id", nulls_last=True))

    def test_revenue_scans_physically_prune_rows_and_columns_before_gpu_dispatch(self):
        try:
            context = get_context()
        except OSError as error:
            self.skipTest(str(error))
        if not context.metal:
            self.skipTest("physical Metal execution unavailable")

        # The extra columns have independent, poorly compressible payloads.
        # Both scans need just two of the twelve columns in each file.
        rng = Random(20261123)
        for path in sorted(self.root.glob("*.parquet")):
            table = pq.read_table(path)
            for i in range(8):
                table = table.append_column(f"payload_{i}", pa.array([rng.randbytes(1024) for _ in range(table.num_rows)]))
            pq.write_table(table, path, row_group_size=2, write_statistics=True)

        revenue, orders = pl.col("amount").sum().alias("sales"), pl.len().alias("orders")
        expected = self.expected().rename({"revenue": "sales", "rows": "orders"})
        for aggs, names in (([revenue], ["sales"]), ([orders, revenue], ["orders", "sales"]),
                            ([revenue, orders], ["sales", "orders"])):
            with self.subTest(columns=names):
                query = self.revenue(self.scan("fact"), self.scan("dim"), *aggs)
                stock = query.collect()
                assert_frame_equal(stock, expected.select("region_id", *names), check_exact=True)
                before = context.counters()["gpu_dispatches"]
                # Rust writes the actual reader diagnostics to fd 2; Python's
                # redirect_stderr only captures messages from sys.stderr.
                with TemporaryFile("w+b") as logs, pl.Config(verbose=True):
                    saved = os.dup(2)
                    try:
                        os.dup2(logs.fileno(), 2)
                        actual = query.collect(engine=self.engine)
                    finally:
                        os.dup2(saved, 2)
                        os.close(saved)
                    logs.seek(0)
                    reader = [line for line in logs.read().decode().splitlines()
                              if line.startswith("[ParquetFileReader]:")]
                self.assertEqual(self.engine.last_execution["backend"], "metal", self.engine.last_execution)
                self.assertGreater(context.counters()["gpu_dispatches"], before)
                assert_frame_equal(actual, stock, check_exact=True)
                projections = [line for line in reader if "project:" in line]
                self.assertEqual(len(projections), 4, projections)
                self.assertTrue(all("project: 2 / 12," in p for p in projections), projections)
                self.assertEqual(sum('predicate: Some(' in p for p in projections), 2, projections)
                self.assertEqual(reader.count("[ParquetFileReader]: Predicate pushdown: reading 2 / 3 row groups"), 2,
                                 reader)

    def test_revenue_scan_reopens_sources_and_propagates_read_errors(self):
        fact_paths = sorted(self.root.glob("fact-*.parquet"))
        dim_paths = sorted(self.root.glob("dim-*.parquet"))
        # Build the query before the first fact path exists.
        path = fact_paths[0]
        parked = path.with_suffix(".pending")
        path.rename(parked)
        query = self.revenue(pl.scan_parquet(fact_paths), pl.scan_parquet(dim_paths), pl.col("amount").sum())
        parked.rename(path)
        first = query.collect(engine=self.engine)
        self.assertEqual(first.rows(), [(10, 20), (20, 4), (None, 22)])

        def replace_column(path, name, values):
            table = pq.read_table(path)
            field = table.schema.field(name)
            updated = table.set_column(table.schema.get_field_index(name), field, pa.array(values, type=field.type))
            staged = path.with_suffix(".new")
            pq.write_table(updated, staged, row_group_size=2)
            staged.replace(path)

        replace_column(path, "amount", [-7, 0, 31, 5, None, 4])
        replace_column(dim_paths[0], "region_id", [4, 20, -7, 14])
        updated = query.collect(engine=self.engine)
        self.assertEqual(updated.rows(), [(4, 34), (10, 7), (20, 4), (None, 22)])
        assert_frame_equal(updated, query.collect(), check_exact=True)
        self.assertEqual(first.rows(), [(10, 20), (20, 4), (None, 22)])

        fact_paths[1].unlink()
        with self.assertRaises((FileNotFoundError, pl.exceptions.PolarsError)) as stock:
            query.collect()
        with self.assertRaises(type(stock.exception)) as actual:
            query.collect(engine=self.engine)
        self.assertIn(fact_paths[1].name, str(actual.exception))

    def test_revenue_scan_preserves_duplicate_dimension_and_join_validation(self):
        # Key 1 already occurs in dim-0. A duplicate in dim-1 matches two
        # positive fact rows; both of their amounts must also reach region 88.
        self.write_part("dim", 1, {"customer_id": [2, 4, None, 1], "region_id": [10, None, 99, 88],
                                   "name": ["unused"] * 4, "active": [True] * 4})
        for validation in ("m:m", "m:1", "1:m", "1:1"):
            query = self.revenue(self.scan("fact"), self.scan("dim"), pl.len().alias("orders"),
                                 pl.col("amount").sum().alias("revenue"), validate=validation)
            with self.subTest(validation=validation):
                if validation == "m:m":
                    actual = query.collect(engine=self.engine)
                    self.assertEqual(actual.rows(), [(10, 3, 20), (20, 1, 4), (88, 2, 13), (None, 3, 22)])
                    assert_frame_equal(actual, query.collect(), check_exact=True)
                    self.assertEqual(self.engine.last_execution["backend"], "polars")
                else:
                    with self.assertRaises(pl.exceptions.ComputeError) as stock:
                        query.collect()
                    with self.assertRaises(pl.exceptions.ComputeError) as actual:
                        query.collect(engine=self.engine)
                    self.assertEqual(str(actual.exception), str(stock.exception))

    def test_left_key_validation_uses_the_real_filtered_files(self):
        # With a unique dimension the scan can reach the fused operation.
        # Two occurrences of key 1 survive the low cutoff across different
        # fact files; only one survives the high cutoff.
        for validation in ("1:m", "1:1"):
            for threshold in (0, 9):
                query = self.revenue(self.scan("fact"), self.scan("dim"), pl.col("amount").sum(),
                                     validate=validation, threshold=threshold)
                with self.subTest(validation=validation, threshold=threshold):
                    if threshold == 0:
                        with self.assertRaises(pl.exceptions.ComputeError) as stock:
                            query.collect()
                        with self.assertRaises(pl.exceptions.ComputeError) as actual:
                            query.collect(engine=self.engine)
                        self.assertEqual(str(actual.exception), str(stock.exception))
                    else:
                        actual = query.collect(engine=self.engine)
                        self.assertEqual(actual.rows(), [(10, 10), (None, 11)])
                        assert_frame_equal(actual, query.collect(), check_exact=True)

    def test_native_rejection_finishes_with_the_already_read_snapshots(self):
        query = self.revenue(self.scan("fact"), self.scan("dim"), pl.col("amount").sum())
        expected = query.collect()

        def reject(fact, dim, **_):
            self.assertEqual(set(fact.columns), {"customer_id", "amount"})
            self.assertEqual(set(dim.columns), {"customer_id", "region_id"})
            self.assertTrue((fact["amount"] > 0).all())
            for path in self.root.glob("*.parquet"):
                path.unlink()
            raise NativeError(_ffi.ENOTSUP, "native query unavailable")

        with patch.object(mp, "fused_star_agg", side_effect=reject) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        self.assertEqual(self.engine.last_execution["backend"], "polars")
        assert_frame_equal(actual, expected, check_exact=True)

    def test_revenue_scan_respects_row_limit_and_missing_column_policy(self):
        total = pl.col("amount").sum()
        facts = sorted(self.root.glob("fact-*.parquet"))
        limited = self.revenue(pl.scan_parquet(facts, n_rows=3), self.scan("dim"), total)
        self.assertEqual(limited.collect(engine=self.engine).rows(), [(10, 10)])
        # Preserve the scan's late-file schema policy. For 'insert', the absent
        # amount becomes null and all of that file's fact rows fail the filter.
        tail = pq.read_table(facts[1]).drop_columns(["amount"])
        pq.write_table(tail, facts[1], row_group_size=2)
        insert = self.revenue(pl.scan_parquet(facts, missing_columns="insert"), self.scan("dim"), total)
        self.assertEqual(insert.collect().rows(), [(10, 10), (20, 4), (None, 5)])
        assert_frame_equal(insert.collect(engine=self.engine), insert.collect(), check_exact=True)
        strict = self.revenue(pl.scan_parquet(facts, missing_columns="raise"), self.scan("dim"), total)
        with self.assertRaises(pl.exceptions.PolarsError) as stock:
            strict.collect()
        with self.assertRaises(type(stock.exception)) as actual:
            strict.collect(engine=self.engine)
        self.assertIn("amount", str(actual.exception))

    def test_statistics_setting_controls_whether_the_excluded_page_is_decoded(self):
        path = self.root / "fact-0.parquet"
        page = pq.read_metadata(path).row_group(0).column(1)
        self.assertEqual(page.path_in_schema, "amount")
        self.assertLessEqual(page.statistics.max, 0)
        # Leave the footer statistics valid, but make the first data-page
        # header unreadable. Opening this page now gives an observable error.
        with path.open("r+b") as file:
            file.seek(page.data_page_offset)
            file.write(b"\x00")
        for stats in (True, False):
            fact = pl.scan_parquet(self.root / "fact-*.parquet", use_statistics=stats)
            query = self.revenue(fact, self.scan("dim"), pl.col("amount").sum())
            with self.subTest(use_statistics=stats):
                if stats:
                    self.assertEqual(query.collect().rows(), [(10, 20), (20, 4), (None, 22)])
                    assert_frame_equal(query.collect(engine=self.engine), query.collect(), check_exact=True)
                else:
                    with self.assertRaises(pl.exceptions.ComputeError) as stock:
                        query.collect()
                    with self.assertRaises(type(stock.exception)) as actual:
                        query.collect(engine=self.engine)
                    self.assertEqual(str(actual.exception), str(stock.exception))

    def test_plain_projections_after_filter_and_join_reach_fused_operation(self):
        fact = self.scan("fact").filter(pl.col("amount") > 0).select("amount", "customer_id")
        joined = fact.join(self.scan("dim"), on="customer_id", how="left").select("region_id", "amount")
        query = (joined.group_by("region_id").agg(pl.col("amount").sum().alias("sales"), pl.len().alias("orders"))
                 .sort("region_id", nulls_last=True))
        stock = query.collect()
        with patch.object(mp, "fused_star_agg", wraps=mp.fused_star_agg) as kernel:
            actual = query.collect(engine=self.engine)
        kernel.assert_called_once()
        assert_frame_equal(actual, stock, check_exact=True)

    def test_other_operations_after_the_aggregation_keep_parquet_queries_on_polars(self):
        # Finishing these through Polars takes a second planning pass, which
        # would list the files and read their metadata again.
        aggregates = pl.len().alias("orders"), pl.col("amount").sum().alias("revenue")
        for name, (finish, ordered) in after_aggregation().items():
            with self.subTest(after=name):
                grouped = (self.scan("fact").filter(pl.col("amount") > 0)
                           .join(self.scan("dim"), on="customer_id", how="left")
                           .group_by("region_id").agg(*aggregates))
                query = finish(grouped)
                with patch.object(mp, "fused_star_agg") as kernel:
                    actual = query.collect(engine=self.engine)
                kernel.assert_not_called()
                self.assertEqual(self.engine.last_execution["backend"], "polars")
                assert_same_rows(self, actual, query.collect(), ordered)

    @staticmethod
    def star(fact, dim, *, inclusive=False):
        amount = pl.col("amount")
        return (fact.filter(amount >= 0 if inclusive else amount > 0)
                .join(dim, on="customer_id", how="left")
                .group_by("region_id")
                .agg(pl.len().alias("rows"), amount.count().alias("valid"), amount.sum().alias("revenue"))
                .sort("region_id", nulls_last=True))

    @staticmethod
    def expected(inclusive=False):
        # Adding zero-valued rows contributes one each to region 10 and null.
        counts = [4, 1, 4] if inclusive else [3, 1, 3]
        return pl.DataFrame({"region_id": [10, 20, None], "rows": counts, "valid": counts,
                             "revenue": [20, 4, 22]},
                            schema={"region_id": pl.Int64, "rows": pl.get_index_type(),
                                    "valid": pl.get_index_type(), "revenue": pl.Int64})

    def test_lazy_multi_file_scans_keep_stock_projection_predicate_and_results(self):
        for inclusive in (False, True):
            with self.subTest(inclusive=inclusive):
                query = self.star(self.scan("fact"), self.scan("dim"), inclusive=inclusive)
                # Inspect stock's pinned optimized plan for pushdown, then execute the
                # same query under affinity. Routing decisions never parse this text.
                plan = query.explain()
                self.assertEqual(plan.count("PROJECT 2/4 COLUMNS"), 2, plan)
                self.assertIn("SELECTION:", plan)
                expected = self.expected(inclusive)
                assert_frame_equal(query.collect(), expected, check_exact=True)
                with pl.Config(), patch.object(mp, "fused_star_agg") as kernel:
                    pl.Config.set_engine_affinity(self.engine)
                    assert_frame_equal(query.collect(), expected, check_exact=True)
                kernel.assert_not_called()
                self.assertEqual(self.engine.last_execution["backend"], "polars")

    def test_projected_parquet_frames_reach_the_real_fused_entry_point(self):
        # Explicitly materializing the two projections makes this an in-memory
        # query. Always call the real kernel; verify physical dispatch when available.
        fact = self.scan("fact").select("customer_id", "amount").collect().lazy()
        dim = self.scan("dim").select("customer_id", "region_id").collect().lazy()
        query = self.star(fact, dim)
        expected = self.expected()
        assert_frame_equal(query.collect(), expected, check_exact=True)
        try:
            context = get_context()
        except OSError:
            context = None
        has_metal = context is not None and context.metal
        if has_metal:
            before = context.counters()["gpu_dispatches"]
        with patch.object(mp, "fused_star_agg", wraps=mp.fused_star_agg) as kernel:
            assert_frame_equal(query.collect(engine=self.engine), expected, check_exact=True)
        kernel.assert_called_once()
        self.assertEqual(self.engine.last_execution["backend"], "metal" if has_metal else "polars")
        if has_metal:
            self.assertGreater(context.counters()["gpu_dispatches"], before)


if __name__ == "__main__":
    unittest.main()
