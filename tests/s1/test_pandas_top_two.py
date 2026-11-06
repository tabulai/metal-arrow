"""Grouped top two across the pandas input and output boundaries."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

import metal_arrow as ma


class PandasTopTwoTests(unittest.TestCase):
    @staticmethod
    def routes():
        return ["cpu", "gpu"] if ma.get_context().metal else ["cpu"]

    def test_projected_columns_slices_nan_ties_and_signed_zero(self):
        frame = pd.DataFrame({
            "k": np.array([2, 0, 1, 0, 1, 2, 1, 2, 3], dtype=np.int32),
            "v": [-np.inf, -0.0, np.inf, 0.0, np.inf, np.nan, 1.0, -np.inf, np.nan],
            "unused": [object() for _ in range(9)],
        }, index=np.arange(9) * 10)
        for part in (frame, frame.iloc[::-1], frame.iloc[1::2], frame.iloc[:0]):
            expected = (part[["k", "v"]].dropna().sort_values(["k", "v"], ascending=[True, False],
                                                               kind="stable")
                        .groupby("k", sort=False).head(2).reset_index(drop=True))
            for route in self.routes():
                for bound in (None, 4):
                    args = dict(cardinality=bound, execution=route)
                    table = ma.group_top_two(part, "k", "v", **args)
                    self.assertEqual(table.schema, pa.schema([pa.field("k", pa.int32(), False),
                                                               pa.field("v", pa.float64(), False)]))
                    result = ma.group_top_two(part, "k", "v", output="pandas", **args)
                    for actual in (result, table.to_pandas()):
                        pd.testing.assert_frame_equal(actual, expected)
                        np.testing.assert_array_equal(np.signbit(actual.v), np.signbit(expected.v))

    def test_results_outlive_mutations_and_subsequent_calls_refresh(self):
        key = np.array([0, 0, 1, 1], dtype=np.int32)
        measure = np.array([5.0, 1.0, 3.0, 2.0])
        frame = pd.DataFrame({"k": key, "v": measure}, copy=False)
        for route in self.routes():
            key[0], measure[1] = 0, 1.0
            def run(output):
                return ma.group_top_two(frame, "k", "v", execution=route, output=output)
            first = run("pandas")
            arrow = run("arrow")
            key[0], measure[1] = 1, 7.0
            self.assertEqual(run("pandas").to_dict("list"), {"k": [0, 1, 1], "v": [7., 5., 3.]})
            expected = {"k": [0, 0, 1, 1], "v": [5., 1., 3., 2.]}
            self.assertEqual(first.to_dict("list"), expected)
            self.assertEqual(arrow.to_pydict(), expected)

    def test_gather_uses_the_snapshots_that_selected_the_winners(self):
        key = np.array([1, 0, 0], dtype=np.int32)
        values = np.array([7.0, 5.0, -0.0])
        frame = pd.DataFrame({"k": key, "v": values}, copy=False)
        context = ma.get_context()
        original = context.table_create

        def mutate_before_gather(handles, rows):
            key.fill(9)
            values.fill(23.0)
            return original(handles, rows)

        with patch.object(context, "table_create", side_effect=mutate_before_gather):
            result = ma.group_top_two(frame, "k", "v", output="pandas")
        self.assertEqual(result.to_dict("list"), {"k": [0, 0, 1], "v": [5., -0., 7.]})
        self.assertTrue(np.signbit(result.v.iloc[1]))

    def test_nullable_inputs_and_bad_bounds(self):
        frame = pd.DataFrame({"k": pd.array([None, 1, 1, 2, 2], dtype="Int32"),
                              "v": pd.array([10, None, -1, 2, 5], dtype="Float64")})
        for route in self.routes():
            expected = ma.group_top_two(pa.Table.from_pandas(frame), "k", "v", execution=route).to_pandas()
            actual = ma.group_top_two(frame, "k", "v", execution=route, output="pandas")
            pd.testing.assert_frame_equal(actual, expected)
            bad = pd.DataFrame({"k": np.array([0, 2], np.int32), "v": [1., np.nan]})
            with self.assertRaises(ma.NativeError):
                ma.group_top_two(bad, "k", "v", cardinality=2, execution=route)
        with self.assertRaisesRegex(ValueError, "output"):
            ma.group_top_two(frame, "k", "v", output="unknown")
