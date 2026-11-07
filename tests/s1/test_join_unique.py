"""Full-payload joins checked against pandas with independent key dictionaries."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
import metal_arrow as ma


def routes():
    return ("cpu", "gpu") if ma.get_context().metal else ("cpu",)


def expected(left, right, how, suffixes=("_x", "_y")):
    # The explicit API keeps the left dictionary even if its category set
    # differs from the right. Compare every value with pandas' actual merge.
    answer = left.merge(right, on="k", how=how, sort=False, suffixes=suffixes, validate="many_to_one")
    if isinstance(left.k.dtype, pd.CategoricalDtype):
        answer["k"] = answer.k.astype(left.k.dtype)
    return answer


class JoinUniqueTest(unittest.TestCase):
    def test_dense_sparse_and_mixed_integer_widths(self):
        for dtype in ("int32", "int64"):
            for values in ([4, 1, 4, 0, 2], [-2**31, 2**31-1, -2**31, 0, 7]):
                left = pd.DataFrame({"k": np.array(values, dtype=dtype), "v": [1., 2., 3., 4., 5.],
                                     "cat": pd.Categorical(["c", "b", "a", None, "c"])}, index=[3, 5, 2, 9, 1])
                right = pd.DataFrame({"k": np.array([values[1], values[0], 19], dtype=dtype),
                                      "v": [7., 8., 9.], "payload": np.array([9, 4, 1], np.int32)})
                for right_dtype in (dtype, "int64"):
                    right["k"] = right.k.astype(right_dtype)
                    for route in routes():
                        for how in ("inner", "left"):
                            with self.subTest(dtype=dtype, right=right_dtype, values=values, route=route, how=how):
                                got = ma.join_unique(left, right, "k", how=how, output="pandas", execution=route)
                                pd.testing.assert_frame_equal(got, expected(left, right, how))
                                table = ma.join_unique(left, right, "k", how=how, execution=route)
                                pd.testing.assert_frame_equal(table.to_pandas(), expected(left, right, how))

    def test_string_categories_with_unmatched_labels_and_nulls(self):
        left = pd.DataFrame({"v": np.array([1, 2, 3, 4, 5], np.int32),
                             "k": pd.Categorical(["b", "a", None, "b", "left"], categories=["left", "b", "a"]),
                             "tag": pd.Categorical(["x", "y", "x", None, "y"], ordered=True)})
        right = pd.DataFrame({"k": pd.Categorical(["right", None, "b"], categories=["b", "right"]),
                              "v": np.array([12, 13, 14], np.int32),
                              "tag": pd.Categorical(["r", "s", "r"], categories=["unused", "r", "s"])})
        for left_kind in ("category", "string"):
            for right_kind in ("category", "string"):
                a, b = left.copy(), right.copy()
                if left_kind == "string":
                    a["k"] = a.k.astype("string")
                if right_kind == "string":
                    b["k"] = b.k.astype("string")
                for how in ("inner", "left"):
                    for route in routes():
                        got = ma.join_unique(a, b, "k", how=how, output="pandas", execution=route)
                        want = expected(a, b, how)
                        if left_kind == "string":
                            want["k"] = want.k.astype(a.k.dtype)
                        pd.testing.assert_frame_equal(got, want)

    def test_arrow_chunks_offsets_stream_and_metadata(self):
        def key(codes, labels):
            return pa.DictionaryArray.from_arrays(pa.array(codes, pa.int8()), labels)
        keys = pa.chunked_array([key([1, 0], ["a", "b"]), key([0, None, 1], ["b", "left"])])
        left = pa.table({"k": keys, "v": pa.chunked_array([[1], [2, 3, 4, 5]], pa.int32())})
        right = pa.table({"k": pa.array(["b", None, "right"]), "v": pa.array([7, 8, 9], pa.int32())})
        schema = left.schema.with_metadata({b"source": b"left"})
        left = left.cast(schema)
        want = {"k": ["b", "a", "b", None, "left"], "v_x": [1, 2, 3, 4, 5],
                "v_y": [7, None, 7, 8, None]}
        for route in routes():
            for a in (left, pa.RecordBatchReader.from_batches(left.schema, left.to_batches())):
                got = ma.join_unique(a, right, "k", how="left", execution=route)
                self.assertEqual(got.to_pydict(), want)
                self.assertEqual(got.schema.metadata, {b"source": b"left"})
            a = pa.table({"k": pa.array([100, None, 3, 8, 10], pa.int32()),
                          "v": [3., 4., 5., 6., 7.]}).slice(1, 3)
            b = pa.table({"k": pa.array([99, 3, None, 88], pa.int32()),
                          "v": [10., 20., 30., 40.]}).slice(1, 2)
            pd.testing.assert_frame_equal(ma.join_unique(a, b, "k", how="left", execution=route).to_pandas(),
                                          a.to_pandas().merge(b.to_pandas(), on="k", how="left"))

    def test_empty_inputs_single_key_and_all_missing(self):
        for dtype in ("int32", "category"):
            left = pd.DataFrame({"k": pd.Series([1, 2], dtype=dtype)})
            if dtype == "category":
                left["k"] = pd.Categorical(["a", "b"])
            right = left.iloc[:0].copy()
            right["v"] = pd.Series([], dtype="int32")
            for a in (left, left.iloc[:0]):
                for b in (right, right.drop(columns="v")):
                    for route in routes():
                        for how in ("inner", "left"):
                            want = expected(a, b, how)
                            got = ma.join_unique(a, b, "k", how=how, output="pandas", execution=route)
                            pd.testing.assert_frame_equal(got, want)
                            table = ma.join_unique(pa.Table.from_pandas(a, preserve_index=False),
                                                   pa.Table.from_pandas(b, preserve_index=False), "k",
                                                   how=how, execution=route)
                            pd.testing.assert_frame_equal(table.to_pandas(), want)

    def test_wide_and_unsigned_dictionary_indices(self):
        for dtype in (pa.int64(), pa.uint8(), pa.uint32(), pa.uint64()):
            a = pa.DictionaryArray.from_arrays(pa.array([1, None, 0, 1], dtype), ["left", "b"])
            b = pa.DictionaryArray.from_arrays(pa.array([None, 0], dtype), ["b", "unused"])
            left = pa.table({"k": a})
            right = pa.table({"k": b, "v": [3., 4.]})
            for route in routes():
                result = ma.join_unique(left, right, "k", how="left", execution=route)
                self.assertEqual(result.to_pydict(), {"k": ["b", None, "left", "b"], "v": [4., 3., None, 4.]})

    def test_duplicate_build_keys_are_rejected_even_for_empty_left(self):
        for key in (pa.array([3, 3], pa.int32()), pa.array([None, None], pa.int32()),
                    pa.array(["a", "a"]), pa.array(["a", "a"]).dictionary_encode()):
            right = pa.table({"k": key})
            for n in (0, 1):
                left = right.slice(0, n)
                for route in routes():
                    with self.assertRaisesRegex(ma.NativeError, "unique build keys"):
                        ma.join_unique(left, right, "k", execution=route)

    def test_suffix_validation_and_missing_keys(self):
        a = pd.DataFrame({"k": np.array([1, 2], np.int32), "v": [1., 2.]})
        b = pd.DataFrame({"k": np.array([2], np.int32), "v": [3.]})
        for route in routes():
            got = ma.join_unique(a, b, "k", suffixes=(None, "_r"), how="left", output="pandas", execution=route)
            pd.testing.assert_frame_equal(got, expected(a, b, "left", (None, "_r")))
        for kw in ({"how": "outer"}, {"output": "numpy"}, {"suffixes": ("", "")}, {"suffixes": "xy"}):
            with self.assertRaises(ValueError):
                ma.join_unique(a, b, "k", **kw)
        with self.assertRaises(KeyError):
            ma.join_unique(a, b, "missing")
        with self.assertRaises(TypeError):
            ma.join_unique(a, b, ["k"])
        with self.assertRaises(ValueError):
            ma.join_unique(a.assign(v_x=0), b, "k")
        with self.assertRaises(TypeError):
            ma.join_unique(a.astype({"k": "float64"}), b, "k")

    def test_fresh_keys_and_independent_pandas_results(self):
        a = pd.DataFrame({"k": np.array([2, 1, 2], np.int32), "v": np.array([1, 2, 3], np.int32)})
        b = pd.DataFrame({"k": np.array([2, 3], np.int32), "w": np.array([7, 8], np.int32)})
        for route in routes():
            first = ma.join_unique(a, b, "k", how="left", output="pandas", execution=route)
            first.loc[0, "v"] = 100
            self.assertEqual(a.loc[0, "v"], 1)
            b.loc[0, "k"] = 1
            second = ma.join_unique(a, b, "k", how="left", output="pandas", execution=route)
            pd.testing.assert_frame_equal(second, expected(a, b, "left"))
            b.loc[0, "k"] = 2

    def test_randomized_full_join_with_dense_native_path(self):
        rng = np.random.default_rng(418)
        a = pd.DataFrame({"k": rng.integers(-1, 33, 717, dtype=np.int32),
                          "payload": rng.normal(size=717),
                          "tag": pd.Categorical(rng.choice(["x", "y", "z"], 717))})
        b = pd.DataFrame({"k": rng.permutation(np.arange(0, 32, 2, dtype=np.int32)),
                          "payload": rng.normal(size=16),
                          "tag": pd.Categorical(rng.choice(["z", "w"], 16))})
        native = getattr(ma.get_context().lib, "ma_chunked_left_lookup_i32", None)
        for route in routes():
            with patch.object(ma.get_context().lib, "ma_chunked_left_lookup_i32", wraps=native) as called:
                for how in ("inner", "left"):
                    got = ma.join_unique(a, b, "k", how=how, output="pandas", execution=route)
                    pd.testing.assert_frame_equal(got, expected(a, b, how))
                self.assertEqual(called.call_count, 2)


if __name__ == "__main__":
    unittest.main()
