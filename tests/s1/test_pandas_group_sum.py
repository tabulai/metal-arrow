"""Direct pandas Q2 input/output must agree with the generic Arrow operation."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma
from metal_arrow import _residency


def sum_pairs(source, **kwargs):
    return ma.group_sum(source, ["a", "b"], "v", **kwargs)


class PandasGroupSumTest(unittest.TestCase):
    def test_projected_dense_and_sparse_frames_match_arrow(self):
        for size_a, size_b in [(3, 2), (6, 150), (400, 250)]:
            rng = np.random.default_rng(809)
            def key(size, ordered):
                codes = rng.integers(-1, min(size, 8), 47)
                return pd.Categorical.from_codes(codes, [f"label{i}" for i in range(size)], ordered=ordered)
            frame = pd.DataFrame({"a": key(size_a, True), "b": key(size_b, False),
                                  "v": rng.integers(-2**31, 2**31, 47, dtype=np.int32)})
            for df in (frame.iloc[::-2], frame.iloc[:0]):
                arrow = pa.Table.from_pandas(df, preserve_index=False)
                wide = df.assign(unrelated=[object() for _ in range(len(df))])
                for route in (["cpu", "gpu"] if ma.get_context().metal else ["cpu"]):
                    with self.subTest(domain=(size_a, size_b), rows=len(df), route=route):
                        expected = sum_pairs(arrow, execution=route)
                        actual = sum_pairs(wide, execution=route)
                        self.assertTrue(actual.equals(expected, check_metadata=True))
                        pd.testing.assert_frame_equal(sum_pairs(wide, execution=route, output="pandas"), expected.to_pandas())

    def test_dense_snapshots_use_physical_code_widths(self):
        f = pd.DataFrame({"a": pd.Categorical(["b", "a", "b"]),
                          "b": pd.Categorical.from_codes([140, 0, 140], [str(i) for i in range(180)]),
                          "v": np.array([2**31-1, -20, 2**31-1], dtype=np.int32)})
        before = dict(_residency.stats)
        result = sum_pairs(f, output="pandas")
        self.assertEqual(result.to_dict("list"), {"a": ["b", "a"], "b": ["140", "0"], "v": [2**32-2, -20]})
        self.assertEqual(_residency.stats["imported_bytes"] - before["imported_bytes"], len(f) * (1 + 2 + 4))
        self.assertEqual(_residency.stats["unregistered_imports"] - before["unregistered_imports"], 3)
        result.loc[0, "v"] = 7
        result.loc[0, "a"] = "a"
        self.assertEqual(result.iloc[0].to_list(), ["a", "140", 7])

    def test_writable_aliases_and_invalid_keys(self):
        for cardinality in (2, 300):  # dense and sparse
            labels = np.array([f"x{i}" for i in range(cardinality)], dtype=object)
            categories = pd.Index(labels, dtype=object, copy=False)
            width = np.int8 if cardinality == 2 else np.int16
            codes_a = np.array([0, 1, 0, -1], dtype=width)
            codes_b = np.array([0, 0, 1, -1], dtype=width)
            values = np.array([5, 1, 2, -4], dtype=np.int32)
            f = pd.DataFrame({"a": pd.Categorical.from_codes(codes_a, categories=categories),
                              "b": pd.Categorical.from_codes(codes_b, categories=categories),
                              "v": values}, copy=False)
            old_arrow, old_frame = sum_pairs(f), sum_pairs(f, output="pandas")
            labels[0], codes_a[1], values[2] = "z", 0, 12
            current = sum_pairs(f, output="pandas")
            original = {"a": ["x0", "x1", "x0"], "b": ["x0", "x0", "x1"], "v": [5, 1, 2]}
            self.assertEqual(old_arrow.to_pydict(), original)
            self.assertEqual(old_frame.to_dict("list"), original)
            self.assertEqual(current.to_dict("list"), {"a": ["z", "z"], "b": ["z", "x1"], "v": [6, 12]})
            for invalid in ("x1", None):
                labels[0] = invalid
                for fmt in ("pandas", "arrow"):
                    with self.assertRaises(ValueError):
                        sum_pairs(f, output=fmt)
            labels[0] = "z"
            for codes in (codes_a, codes_b):
                for invalid in (-2, cardinality):
                    # The other key is null on this row. It cannot mask a bad code.
                    codes[3] = invalid
                    for fmt in ("pandas", "arrow"):
                        with self.assertRaises(ma.NativeError):
                            sum_pairs(f, output=fmt)
                codes[3] = -1

    def test_empty_dictionary_and_generic_output_fallbacks(self):
        codes = np.array([-1, -1], dtype=np.int8)
        f = pd.DataFrame({"a": pd.Categorical.from_codes(codes, categories=pd.Index([], dtype=object)),
                          "b": pd.Categorical(["r", "s"]), "v": np.array([1, 2], dtype=np.int32)}, copy=False)
        expected = sum_pairs(pa.Table.from_pandas(f)).to_pandas()
        pd.testing.assert_frame_equal(sum_pairs(f, output="pandas"), expected)
        codes[0] = 0
        with self.assertRaises(ma.NativeError):
            sum_pairs(f)
        f = pd.DataFrame({"a": pd.Categorical([1, 1, 2]), "b": pd.Categorical(["a", "a", "b"]),
                          "v": pd.array([1, 2, None], dtype="Int32")})
        pd.testing.assert_frame_equal(sum_pairs(f, output="pandas"), sum_pairs(pa.Table.from_pandas(f)).to_pandas())
        single = pa.table({"k": [1, 1, 2], "v": [5, -2, None]})
        pd.testing.assert_frame_equal(ma.group_sum(single, "k", "v", output="pandas"),
                                      ma.group_sum(single, "k", "v").to_pandas())
        with self.assertRaisesRegex(ValueError, "output"):
            sum_pairs(f, output="invalid")
