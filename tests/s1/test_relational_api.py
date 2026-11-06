"""Arrow-facing input, metadata and lifetime contracts for the relational operations."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT))
from bench.pandas_dropin.p2_fixture import make_frames, run_pipeline, verify_result, verify_stages
import metal_arrow as rel
from metal_arrow import _ffi as f
from metal_arrow._context import get_context


class Once:
    """A table producer whose stream may be requested only once."""

    def __init__(self, table):
        self.table = table
        self.calls = 0

    def __arrow_c_stream__(self, requested_schema=None):
        self.calls += 1
        if self.calls != 1:
            raise AssertionError("table stream was consumed twice")
        return self.table.__arrow_c_stream__(requested_schema)


class RelationalApiTest(unittest.TestCase):
    def test_predicate_stream_preserves_schema_and_takes_new_snapshot(self):
        route_names = ["cpu", "gpu"] if get_context().metal else ["cpu"]
        key = pa.field("k", pa.int64(), metadata={"unit": "items"})
        schema = pa.schema([key], metadata={"origin": "fixture"})
        for route in route_names:
            with self.subTest(execution=route):
                source = np.array([-3, 0, 5], dtype=np.int64)
                table = pa.Table.from_arrays([pa.array(source)], schema=schema)
                once = Once(table)
                first = rel.filter_where(once, "k", ">", pa.scalar(0), execution=route)
                source[1] = 7
                second = rel.filter_where(table, "k", ">", 0, execution=route)
                self.assertEqual(once.calls, 1)
                self.assertEqual(first.to_pydict(), {"k": [5]})
                self.assertEqual(second.to_pydict(), {"k": [7, 5]})
                self.assertTrue(first.schema.equals(schema, check_metadata=True))

    def test_rejects_ambiguous_names_and_invalid_types(self):
        table = pa.table({"k": pa.array([1, 2], type=pa.int64()), "x": [4, 5]})
        duplicate = table.rename_columns(["k", "k"])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            rel.filter_where(duplicate, "k", ">", 0)
        with self.assertRaises(KeyError):
            rel.group_sum(table, "absent", "x")
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            rel.left_join_unique(table, table, on="k")
        with self.assertRaises(TypeError):
            rel.left_join_unique(table, pa.table({"k": ["1"]}), on="k")
        with self.assertRaises(ValueError):
            rel.group_sum(table, "k", "x", overflow="saturate")
        with self.assertRaises(TypeError):
            rel.filter_where(table, "k", ">", pa.scalar(None, type=pa.int64()))
        with self.assertRaises(OverflowError):
            rel.filter_where(table, "k", ">", 1 << 63)
        with self.assertRaises(TypeError):
            rel.filter_where({"k": [1]}, "k", ">", 0)

    def test_frozen_p2_pipeline_matches_stock(self):
        fact, dim = make_frames("smoke", "arrow")
        expected = run_pipeline(fact, dim)
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            with self.subTest(execution=route):
                selected = rel.filter_where(fact, "amount", ">", 0, execution=route)
                enriched = rel.left_join_unique(selected, dim, on="customer_id", execution=route)
                totals = rel.group_sum(enriched, "region_id", "amount", overflow="wrap", execution=route)
                actual = totals.to_pandas(types_mapper=pd.ArrowDtype).set_index("region_id")["amount"]
                pd.testing.assert_series_equal(actual, expected, check_exact=True)
                verify_result("smoke", "arrow", actual)

                # Arrow tables select positions and carry no pandas row labels.
                # Restore stock's selected index to check the intermediate row
                # values against the frozen independent positional oracle.
                filtered = selected.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
                filtered.index = fact.index[fact["amount"].gt(0).fillna(False).to_numpy(dtype=bool)]
                merged = enriched.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)
                verify_stages("smoke", "arrow", fact, dim, filtered, merged)

    def test_mutating_dimension_between_joins_matches_stock(self):
        left = pa.table({"id": [20, 10, 999]})
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            with self.subTest(execution=route):
                keys = np.array([10, 20], dtype=np.int64)
                regions = np.array([1, 2], dtype=np.int64)
                dim = pa.table({"id": pa.array(keys), "region": pa.array(regions)})

                def joined():
                    result = rel.left_join_unique(left, dim, on="id", execution=route)
                    expected = left.to_pandas(types_mapper=pd.ArrowDtype).merge(
                        dim.to_pandas(types_mapper=pd.ArrowDtype), on="id", how="left", sort=False)
                    pd.testing.assert_frame_equal(result.to_pandas(types_mapper=pd.ArrowDtype),
                                                  expected, check_exact=True)
                    return result

                before = joined()
                keys[1], regions[0] = 999, 19
                after = joined()
                self.assertEqual(before["region"].to_pylist(), [2, 1, None])
                self.assertEqual(after["region"].to_pylist(), [None, 19, 2])

    def test_fused_gather_admission_and_budget_replay(self):
        context = get_context()
        if not context.metal:
            self.skipTest("fused Python routing requires Metal")
        left = pa.table({"id": [None, 5, 0, -8]})
        right = pa.table({"id": [None, 5, -8], "qty": [3, None, -(1 << 63)]})
        with patch.object(context.lib, "ma_chunked_left_gather_i64", create=True, return_value=f.EOOM) as fused:
            data = rel.left_join_unique(left, right, "id", execution="gpu")
            self.assertEqual(data["qty"].to_pylist(), [3, None, None, -(1 << 63)])
            fused.assert_called_once()
        with patch.object(context.lib, "ma_chunked_left_gather_i64", create=True, side_effect=AssertionError("fused")):
            multi = right.append_column("other", right["qty"])
            self.assertEqual(rel.left_join_unique(left, multi, "id", execution="gpu")["qty"].to_pylist(),
                             data["qty"].to_pylist())
            self.assertEqual(rel.left_join_unique(left, right, "id", execution="cpu")["qty"].to_pylist(),
                             data["qty"].to_pylist())
        with patch.object(context.lib, "ma_chunked_left_gather_i64", create=True, new=None):
            self.assertTrue(rel.left_join_unique(left, right, "id", execution="gpu").equals(data))

    def test_duplicate_precedes_early_payload_import_failure(self):
        context = get_context()
        if not context.metal:
            self.skipTest("fused Python routing requires Metal")
        left = pa.table({"id": [3, None]})
        for build_ids in ([1, 3, 1], [None, 7, None]):
            with self.subTest(build_ids=build_ids):
                right = pa.table({"id": build_ids, "qty": [11, 12, 13]})
                original_import = context.import_chunked
                failed_imports = []

                def fail_payload(column):
                    if column.equals(right["qty"]):
                        failed_imports.append(True)
                        raise rel.NativeError(f.EOOM, "budget exhausted while importing the payload")
                    return original_import(column)

                with patch.object(context, "import_chunked", side_effect=fail_payload):
                    with patch.object(context.lib, "ma_chunked_left_gather_i64", create=True,
                                      side_effect=AssertionError("payload was not imported")):
                        with self.assertRaisesRegex(rel.NativeError, "unique build keys") as error:
                            rel.left_join_unique(left, right, "id", execution="gpu")
                self.assertEqual(error.exception.status, f.ENOTSUP)
                self.assertEqual(failed_imports, [True])

    def test_join_payload_field_and_left_buffer_lifetime(self):
        left = pa.table({"id": [11, 3, 99]})
        address = left.column("id").chunk(0).buffers()[1].address
        payload = pa.field("qty", pa.int32(), nullable=False, metadata={"unit": "items"})
        schema = pa.schema([pa.field("id", pa.int64()), payload])
        right = pa.Table.from_arrays([pa.array([3, 11]), pa.array([5, 7], pa.int32())], schema=schema)
        stream = Once(right)
        out = rel.left_join_unique(left, stream, on="id", execution="cpu")
        del left, right, stream
        self.assertEqual(out.column("id").chunk(0).buffers()[1].address, address)
        self.assertEqual(out.to_pydict(), {"id": [11, 3, 99], "qty": [7, 5, None]})
        self.assertTrue(out.schema.field("qty").equals(payload.with_nullable(True), check_metadata=True))


if __name__ == "__main__":
    unittest.main()
