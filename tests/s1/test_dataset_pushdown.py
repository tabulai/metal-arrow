"""Dataset column and predicate pushdown before native import."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _ffi


class DatasetPredicatePushdownTests(unittest.TestCase):
    def test_scan_filter_cannot_hide_checked_overflow(self):
        table = pa.table({"keep": [True, False], "v": [2, (1 << 63) - 1]})
        safe = ma.col("keep")
        checked = (ma.col("v") + 1) > 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checked.parquet"
            pq.write_table(table, path, row_group_size=1)
            ds = ma.dataset(path, execution="cpu")
            # Both branches of & are evaluated. A later filter cannot
            # eliminate a row before the earlier predicate evaluates it.
            for query in (ds.filter(safe & checked), ds.filter(checked).filter(safe)):
                self.assertIsNone(query.pushdown_filter)
                for run in (query.collect, query.count):
                    with self.assertRaises(ma.NativeError) as err:
                        run()
                    self.assertEqual(err.exception.status, _ffi.EOVERFLOW)
            with self.assertRaises(ma.NativeError) as err:
                ds.count(safe & checked)
            self.assertEqual(err.exception.status, _ffi.EOVERFLOW)

            # A genuinely earlier filter and wrapping arithmetic remain pushable.
            for query in (ds.filter(safe).filter(checked), ds.filter(safe & checked, overflow="wrap")):
                self.assertIsNotNone(query.pushdown_filter)
                self.assertEqual(query.to_arrow()["v"].to_pylist(), [2])


class DatasetJoinPushdownTests(unittest.TestCase):
    def setUp(self):
        self.fact = pa.table({
            "unused": [81, 82, 83, 84],
            "id": [1, 2, 3, 4],
            "flag": [1, 0, 1, 1],
            "amount": [11, 12, 13, 14],
            "dup": [100, 200, 300, 400],
        })
        self.dim = pa.table({"key": [1, 1, 3], "dup": [7, 8, 9], "region": [10, 20, 10]})

    def test_parquet_filter_join_aggregate_projects_actual_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "orders.parquet"
            pq.write_table(self.fact, path, row_group_size=2)
            query = (
                ma.dataset(path, execution="cpu")
                .filter(ma.col("flag") > 0)
                .join(ma.dataset(self.dim), "id", right_on="key")
                .groupby("region", order="sorted")
                .agg({"total": ("amount", "sum")})
            )
            # Keep the filter column, join key, measure and left collision witness.
            columns = ["id", "flag", "amount", "dup"]
            self.assertEqual(query.projected_columns, columns)
            with patch.object(query, "_source", Mock(wraps=query._source)) as source:
                result = query.to_arrow()
            source.scanner.assert_called_once()
            self.assertEqual(source.scanner.call_args.kwargs["columns"], columns)
            self.assertIsNotNone(source.scanner.call_args.kwargs["filter"])
            self.assertEqual(result.to_pydict(), {"region": [10, 20], "total": [24, 11]})

    def test_left_join_custom_suffixes_and_unmatched_rows(self):
        query = (
            ma.dataset(self.fact, execution="cpu")
            .join(self.dim, "id", right_on="key", how="left", suffixes=("_a", "_b"))
            .select("dup_b", "dup_a", "region")
        )
        self.assertEqual(query.projected_columns, ["id", "dup"])
        self.assertEqual(query.to_arrow().to_pydict(), {
            "dup_b": [7, 8, None, 9, None],
            "dup_a": [100, 100, 200, 300, 400],
            "region": [10, 20, None, 10, None],
        })

    def test_join_top_k_keeps_unselected_sort_key(self):
        query = (
            ma.dataset(self.fact)
            .join(self.dim.select(["key", "region"]), "id", right_on="key")
            .sort_by("amount", ascending=False)
            .select("id", "region")
            .head(2)
        )
        self.assertEqual(query.projected_columns, ["id", "amount"])
        for route in ("cpu", "auto", "gpu") if ma.get_context().metal else ("cpu", "auto"):
            with self.subTest(route=route):
                self.assertEqual(query.to_arrow(execution=route).to_pydict(), {
                    "id": [3, 1], "region": [10, 10],
                })

    def test_semi_and_anti_join_keep_only_left_keys_and_requested_columns(self):
        for how, amounts in (("semi", [11, 13]), ("anti", [12, 14])):
            with self.subTest(how=how):
                query = (
                    ma.dataset(self.fact, execution="cpu")
                    .join(self.dim, "id", right_on="key", how=how)
                    .select("amount")
                )
                self.assertEqual(query.projected_columns, ["id", "amount"])
                self.assertEqual(query.to_arrow().to_pydict(), {"amount": amounts})

    def test_terminal_count_preserves_multiplicity_and_predicate_columns(self):
        query = ma.dataset(self.fact, execution="cpu").join(self.dim, "id", right_on="key")
        self.assertIsNone(query.projected_columns)  # collect() needs the full joined table.
        with patch.object(query, "_scan_base_table", wraps=query._scan_base_table) as scan:
            self.assertEqual(query.count(), 3)
            self.assertEqual(scan.call_args.args[0], ["id", "dup"])
            self.assertEqual(query.count((ma.col("amount") > 11) & (ma.col("region") == 10)), 1)
            self.assertEqual(scan.call_args.args[0], ["id", "amount", "dup"])

    def test_collision_witness_survives_multiple_joins(self):
        dim2 = pa.table({"region": [10, 20], "amount": [3, 4]})
        query = (
            ma.dataset(self.fact, execution="cpu")
            .join(self.dim, "id", right_on="key")
            .join(dim2, "region")
            .select("amount_y")
        )
        self.assertEqual(query.projected_columns, ["id", "amount", "dup"])
        self.assertEqual(query.to_arrow().to_pydict(), {"amount_y": [3, 4, 3]})

    def test_duplicate_join_output_still_fails_even_for_count(self):
        for name in ("dup_x", "dup_y"):
            with self.subTest(name=name):
                fact = self.fact.append_column(name, self.fact["amount"])
                joined = ma.dataset(fact, execution="cpu").join(self.dim, "id", right_on="key")
                self.assertEqual(joined.select("region").projected_columns, ["id", "dup", name])
                for run in (joined.select("region").collect, joined.count):
                    with self.assertRaisesRegex(ma.NativeError, "join output column names") as err:
                        run()
                    self.assertEqual(err.exception.status, _ffi.EINVAL)

    def test_conservative_fallbacks(self):
        source = ma.dataset(self.fact, execution="cpu")
        right = ma.dataset(self.dim).select("key", "region")
        with patch.object(right, "collect", side_effect=AssertionError("unexpected RHS scan")):
            self.assertIsNone(source.join(right, "id", right_on="key").select("region").projected_columns)
        for suffixes in (("", "_b"), ("_a", "_a")):
            query = source.join(self.dim, "id", right_on="key", suffixes=suffixes)
            self.assertIsNone(query.select("region").projected_columns)
        missing = source.join(self.dim, "id", right_on="key").select("missing")
        self.assertIsNone(missing.projected_columns)
        with self.assertRaises(KeyError):
            missing.collect()

    def test_c_string_truncation_cannot_hide_duplicate_output(self):
        for name, suffix in (("dup_x", "_x\0tail"), ("dup_x\0tail", "_x")):
            with self.subTest(name=name, suffix=suffix):
                fact = self.fact.append_column(name, self.fact["amount"])
                joined = ma.dataset(fact, execution="cpu").join(
                    self.dim, "id", right_on="key", suffixes=(suffix, "_y"),
                )
                self.assertIsNone(joined.select("region").projected_columns)
                with self.assertRaisesRegex(ma.NativeError, "join output column names"):
                    joined.count()

    def test_emit_null_pruning_respects_source_nullability(self):
        strict = self.fact.set_column(0, pa.field("unused", pa.int64(), nullable=False), self.fact["unused"])
        predicates = [(ma.col("flag") > 0, ["id", "flag"]), (pa.array([True, None, True, True]), ["id"])]
        for predicate, expected in predicates:
            for table, columns in ((strict, None), (self.fact, expected)):
                query = ma.dataset(table).filter(predicate, null_selection="emit_null").select("id")
                self.assertEqual(query.projected_columns, columns)
