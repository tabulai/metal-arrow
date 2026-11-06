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
    def test_group_max_minus_min_independent_nulls_and_wide_differences(self):
        i32 = pa.int32()
        keys = pa.chunked_array([["b", "a", "c"], [], ["a", None, "b", "d", "e"]])
        a = pa.chunked_array([[2**31-1], [None, -2**31, 5, 100, None, 3, None]], type=i32)
        b = pa.chunked_array([[None, 12, 2**31-1, None, -20], [-2**31, None, 8]], type=i32)
        table = pa.table({"dept": keys, "high": a, "low": b}).replace_schema_metadata({b"source": b"fixture"})
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            answer = rel.group_max_minus_min(Once(table), "dept", "high", "low", result_name="span", execution=route)
            self.assertEqual(answer.to_pydict(), {"dept": ["b", "a", "c", "d", "e"],
                                                  "span": [2**32-1, -7, -(2**32-1), None, None]})
            self.assertEqual(answer["span"].type, pa.int64())
            self.assertEqual(answer["dept"].type, pa.string())
            self.assertEqual(answer.schema.metadata, table.schema.metadata)

    def test_group_max_minus_min_pandas_categories_and_integer_codes(self):
        df = pd.DataFrame({"k": pd.Categorical(["B", "A", None, "B"], categories=["unused", "A", "B"],
                                               ordered=True),
                           "v": np.array([4, 9, -6, -3], dtype=np.int32)})
        field = pa.field("k", pa.dictionary(pa.int8(), pa.string(), ordered=True))
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            out = rel.group_max_minus_min(df, "k", "v", "v", execution=route)
            self.assertEqual(out.to_pydict(), {"k": ["A", "B"], "max_minus_min": [0, 7]})
            self.assertTrue(out["k"].type.ordered)
            self.assertEqual(out["k"].chunk(0).dictionary.to_pylist(), df.k.cat.categories.tolist())
            table = pa.table({"g": pa.array([4, 2, 4], pa.int32()), "v": pa.array([9, 8, 3], pa.int32())})
            bounded = rel.group_max_minus_min(table, "g", "v", "v", cardinality=5, execution=route)
            inferred = rel.group_max_minus_min(table, "g", "v", "v", execution=route)
            self.assertTrue(inferred.equals(bounded))
            self.assertEqual(bounded.to_pydict(), {"g": [2, 4], "max_minus_min": [0, 6]})
            empty = pa.Table.from_batches([], schema=pa.schema([field, pa.field("v", pa.int32())]))
            self.assertEqual(rel.group_max_minus_min(empty, "k", "v", "v", execution=route).num_rows, 0)

    def test_group_max_minus_min_remaps_labels_and_rejects_bad_codes(self):
        def chunk(indices, labels):
            return pa.DictionaryArray.from_arrays(pa.array(indices, type=pa.int8()), labels)
        keys = pa.chunked_array([chunk([0, 1], ["x", "y"]), chunk([0, 1], ["y", "x"])])
        table = pa.table({"k": keys, "v": pa.array([5, -1, 2, 3], pa.int32())})
        with self.assertRaisesRegex(ValueError, "distinct"):
            rel.group_max_minus_min(table, "k", "v", "v", result_name="k")
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            out = rel.group_max_minus_min(table, "k", "v", "v", execution=route)
            self.assertEqual(out.to_pydict(), {"k": ["x", "y"], "max_minus_min": [2, 3]})
            bad = pa.table({"k": pa.array([2], pa.int32()), "v": pa.array([None], pa.int32())})
            with self.assertRaises(rel.NativeError) as error:
                rel.group_max_minus_min(bad, "k", "v", "v", cardinality=2, execution=route)
            self.assertEqual(error.exception.status, f.EINVAL)

    def test_group_top_two_gathers_original_values_and_preserves_ties(self):
        keys = pa.chunked_array([[4, 1, 4], [], [1, 0, None, 3, 3, 4, 4, 2, 2]], type=pa.int32())
        vals = pa.chunked_array([[0.0, -np.inf, -0.0, None, np.inf], [9, np.nan, None, -1, -7, 8, 8]],
                                type=pa.float64())
        schema = pa.schema([pa.field("group", pa.int32()), pa.field("v", pa.float64(), metadata={"unit": "m"})],
                           metadata={"source": "fixture"})
        table = pa.Table.from_arrays([keys, vals], schema=schema)
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            result = rel.group_top_two(Once(table), "group", "v", execution=route)
            self.assertEqual(result["group"].to_pylist(), [0, 1, 2, 2, 4, 4])
            values = result["v"].to_numpy()
            np.testing.assert_array_equal(values, [np.inf, -np.inf, 8, 8, 0., -0.])
            np.testing.assert_array_equal(np.signbit(values[-2:]), [False, True])
            self.assertEqual(result.schema.metadata, schema.metadata)
            self.assertEqual(result.schema.field("v").metadata, {b"unit": b"m"})

    def test_group_top_two_from_pandas_and_empty_inputs(self):
        df = pd.DataFrame({"code": np.array([1, 0, 1, 1], dtype=np.int32), "val": [4.5, 2., 7., 7.],
                           "unused": [5, 6, 7, 8]}, index=[99, 88, 77, 66])
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            result = rel.group_top_two(df, "code", "val", cardinality=2, execution=route).to_pandas()
            pd.testing.assert_frame_equal(result, df.iloc[[1, 2, 3], :2].reset_index(drop=True))
            empty = rel.group_top_two(df.iloc[:0], "code", "val", execution=route)
            self.assertEqual(empty.to_pydict(), {"code": [], "val": []})

    def test_group_top_two_bounds_and_types(self):
        table = pa.table({"g": pa.array([3], type=pa.int32()), "v": [np.nan]})
        for bound in (0, True, 2**20 + 1):
            with self.assertRaisesRegex(ValueError, "cardinality"):
                rel.group_top_two(table, "g", "v", cardinality=bound)
        with self.assertRaises(rel.NativeError) as error:
            rel.group_top_two(table, "g", "v", cardinality=3, execution="cpu")
        self.assertEqual(error.exception.status, f.EINVAL)
        with self.assertRaisesRegex(TypeError, "int32 key"):
            rel.group_top_two(table, "v", "g")

    def test_two_categorical_keys_from_pandas(self):
        frame = pd.DataFrame({
            "a": pd.Categorical(["z", "x", "z", None, "x", "z"], categories=["x", "unused", "z"]),
            "b": pd.Categorical(["L", "R", "L", "R", None, "R"], ordered=True),
            "v": pd.array([2**31 - 1, None, 2**31 - 1, -5, 1, -(2**31)], dtype="Int32"),
        })
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            result = rel.group_sum(frame, ["a", "b"], "v", execution=route)
            self.assertEqual(result.to_pydict(), {"a": ["z", "x", "z"], "b": ["L", "R", "R"],
                                                 "v": [2**32 - 2, 0, -(2**31)]})
            self.assertTrue(result["b"].type.ordered)
            self.assertEqual(result["v"].type, pa.int64())

    def test_two_key_chunk_dictionaries_and_empty_inputs(self):
        def encoded(indices, labels, width):
            return pa.DictionaryArray.from_arrays(pa.array(indices, type=width), pa.array(labels, type=pa.string()))

        a = pa.chunked_array([encoded([0, 1], ["a", "b"], pa.int8()), encoded([1, 0], ["b", "a"], pa.int8())])
        b = pa.chunked_array([encoded([0, 0, 0, 0], ["X"], pa.int16())])
        values = pa.chunked_array([[2], [None, -3, 9]], type=pa.int32())
        table = pa.table({"a": a, "b": b, "v": values})
        all_missing = table.set_column(0, "a", encoded([None] * 4, [], pa.int8()))
        no_chunks = pa.Table.from_batches([], schema=table.schema)
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            result = rel.group_sum(table, ("a", "b"), "v", execution=route)
            self.assertEqual(result.to_pydict(), {"a": ["a", "b"], "b": ["X", "X"], "v": [-1, 9]})
            for empty in [all_missing, no_chunks]:
                out = rel.group_sum(empty, ["a", "b"], "v", execution=route)
                self.assertEqual(out.num_rows, 0)
                self.assertEqual(out["a"].type, a.type)

    def test_two_key_noncanonical_labels(self):
        values = pa.array([7], type=pa.int32())
        for labels in [["x", "x"], ["x", None]]:
            bad = pa.DictionaryArray.from_arrays(pa.array([0], type=pa.int8()), labels)
            with self.assertRaisesRegex(ValueError, "distinct and non-null"):
                rel.group_sum(pa.table({"a": bad, "b": bad, "v": values}), ["a", "b"], "v")

    def test_two_key_sparse_groups_order_and_metadata(self):
        def encoded(indices, labels, ordered):
            return pa.DictionaryArray.from_arrays(pa.array(indices, type=pa.int16()), labels, ordered=ordered)

        keys = [encoded([256, 0, None, 256, 0, 1, 256, 0], range(257), False),
                encoded([256, 0, 5, 256, None, 1, 0, 256], range(257), True)]
        values = pa.array([2**31-1, None, 5, 2**31-1, 4, -9, 3, -3], type=pa.int32())
        fields = [pa.field(name, array.type, metadata={b"origin": name.encode()})
                  for name, array in zip(("a", "b", "v"), [*keys, values])]
        schema = pa.schema(fields, metadata={b"batch": b"42", b"pandas": b"old frame layout"})
        table = pa.Table.from_arrays([*keys, values], schema=schema)
        expected = {"a": [256, 0, 1, 256, 0], "b": [256, 0, 1, 0, 256], "v": [2**32-2, 0, -9, 3, -3]}
        for route in (["cpu", "gpu"] if get_context().metal else ["cpu"]):
            for overflow in ("checked", "wrap"):
                with patch("metal_arrow.relational._dense_category_sum", side_effect=AssertionError("dense route")):
                    out = rel.group_sum(table, ["a", "b"], "v", execution=route, overflow=overflow)
                self.assertEqual(out.to_pydict(), expected)
                self.assertTrue(out["b"].type.ordered)
                self.assertEqual(out.schema.metadata, {b"batch": b"42"})
                for old, new in zip(schema, out.schema):
                    self.assertEqual(new.metadata, old.metadata)
            empty = table.set_column(0, fields[0], encoded([None] * len(values), range(257), False))
            self.assertEqual(rel.group_sum(empty, ["a", "b"], "v", execution=route).num_rows, 0)

    def test_two_key_widens_unordered_union_and_preserves_dense_route(self):
        def chunk(indices, labels, ordered=False):
            return pa.DictionaryArray.from_arrays(pa.array(indices, type=pa.int8()), labels, ordered=ordered)

        a = pa.chunked_array([chunk([0, 95], range(96)), chunk([94, 95], range(1, 97))])
        b = pa.chunked_array([chunk([12, 13, 14, 15], range(96))])
        v = pa.array([5, 2, 3, 4], type=pa.int32())
        with patch("metal_arrow.relational._sparse_category_sum", side_effect=AssertionError("sparse route")):
            baseline = rel.group_sum(pa.table({"a": a, "b": b, "v": v}), ["a", "b"], "v", execution="cpu")
            self.assertEqual(baseline["a"].type.index_type, pa.int8())
            disjoint = pa.chunked_array([chunk([0, 95], range(96)), chunk([0, 95], range(96, 192))])
            out = rel.group_sum(pa.table({"a": disjoint, "b": b, "v": v}), ["a", "b"], "v", execution="cpu")
            self.assertEqual(out["a"].type.index_type, pa.int16())
            self.assertEqual(out["a"].chunk(0).dictionary.to_pylist(), list(range(192)))
            self.assertEqual(out.to_pydict(), {"a": [0, 95, 96, 191], "b": [12, 13, 14, 15], "v": [5, 2, 3, 4]})
        ordered = pa.chunked_array([chunk([0, 1], [0, 1], True), chunk([0, 1], [1, 0], True)])
        with self.assertRaisesRegex(ValueError, "ordered categorical chunks"):
            rel.group_sum(pa.table({"a": ordered, "b": b, "v": v}), ["a", "b"], "v", execution="cpu")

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
