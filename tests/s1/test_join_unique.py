"""Full-payload joins checked against pandas with independent key dictionaries."""
from pathlib import Path
import gc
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
        native = getattr(ma.get_context().lib, "ma_table_join_indexers", None)
        for route in routes():
            with patch.object(ma.get_context().lib, "ma_table_join_indexers", wraps=native) as called:
                for how in ("inner", "left"):
                    got = ma.join_unique(a, b, "k", how=how, output="pandas", execution=route)
                    pd.testing.assert_frame_equal(got, expected(a, b, how))
                has_writable = hasattr(ma.get_context().lib, "ma_table_join_writable")
                fused_inner = route == "gpu" and has_writable
                fused_left = has_writable
                self.assertEqual(called.call_count, 2 - int(fused_inner) - int(fused_left))

    def test_batched_fixed_width_inner_preserves_bits_and_categories(self):
        def frame(keys, prefix):
            n = len(keys)
            i = np.arange(n)
            # Cover every supported storage width, signedness, and float bits
            # that ordinary numeric equality cannot distinguish.
            data = {
                "k": np.asarray(keys, dtype=np.int32),
                prefix + "i8": (i % 127 - 63).astype(np.int8),
                prefix + "u16": (65000 + i % 500).astype(np.uint16),
                prefix + "i32": (i * -31).astype(np.int32),
                prefix + "i64": np.iinfo(np.int64).min + i.astype(np.int64),
                prefix + "u64": np.uint64(1 << 63) + i.astype(np.uint64),
                prefix + "f32": np.resize(np.array([0x80000000, 0x7f800000, 0xff800000,
                                                      0x7fc000ab, 0x3fa00000], np.uint32), n).view(np.float32),
                prefix + "f64": np.resize(np.array([0x8000000000000000, 0x7ff0000000000000,
                                                      0xfff0000000000000, 0x7ff80000000000ab,
                                                      0x3ff4000000000000], np.uint64), n).view(np.float64),
            }
            for width, count in ((8, 3), (16, 131), (32, 32769)):
                labels = pd.Index([f"{prefix}{j}" for j in range(count)])
                data[prefix + f"cat{width}"] = pd.Categorical.from_codes(
                    np.resize([-1, 0, count - 1, 1], n), labels, ordered=True)
            return pd.DataFrame(data, index=np.arange(n)[::-1] + 70)

        left = frame(np.resize([3, 2, 0, 5, -1, 3, 4], 515), "l_")
        right = frame([4, 0, 2, 1, 3], "r_")
        want = expected(left, right, "inner")
        for route in routes():
            with self.subTest(route=route):
                got = ma.join_unique(left, right, "k", output="pandas", execution=route)
                pd.testing.assert_frame_equal(got, want, check_exact=True)
                for name in ("l_f32", "r_f32", "l_f64", "r_f64"):
                    bits = np.uint32 if name.endswith("32") else np.uint64
                    np.testing.assert_array_equal(got[name].to_numpy().view(bits),
                                                  want[name].to_numpy().view(bits))
                for name in ("l_cat8", "r_cat8", "l_cat16", "r_cat16", "l_cat32", "r_cat32"):
                    source = left if name.startswith("l_") else right
                    self.assertEqual(got[name].dtype, source[name].dtype)
                    self.assertEqual(got[name].cat.codes.dtype, source[name].cat.codes.dtype)

    def test_fused_gpu_is_used_for_eligible_inner_and_auto(self):
        context = ma.get_context()
        entrypoint = ("ma_table_join_writable"
                      if hasattr(context.lib, "ma_table_join_writable")
                      else "ma_table_join")
        native = getattr(context.lib, entrypoint, None)
        if not context.metal or native is None:
            self.skipTest("requires the Metal join entry point")
        left = pd.DataFrame({"k": np.resize(np.array([3, -1, 1, 3, 0], np.int32), 1027),
                             "v": np.arange(1027, dtype=np.float64),
                             "cat": pd.Categorical(np.resize(["a", None, "b"], 1027))})
        right = pd.DataFrame({"k": np.array([3, 0, 2], np.int32),
                              "w": np.array([9, 8, 7], np.uint16)})
        for route in ("gpu", "auto", None):
            with self.subTest(route=route), patch.object(context.lib, entrypoint, wraps=native) as called:
                before = context.counters()
                got = ma.join_unique(left, right, "k", output="pandas", execution=route)
                after = context.counters()
                pd.testing.assert_frame_equal(got, expected(left, right, "inner"), check_exact=True)
                self.assertEqual(called.call_count, 1)
                self.assertGreater(after["gpu_dispatches"], before["gpu_dispatches"])

    def test_int32_categorical_key_reuses_one_fresh_native_snapshot(self):
        context = ma.get_context()
        if not context.metal or not hasattr(context.lib, "ma_table_join_writable"):
            self.skipTest("requires the Metal writable join entry point")
        count = 40_000  # pandas uses int32 codes above its int16 category limit.
        labels = pd.Index([f"key{i}" for i in range(count)])
        left = pd.DataFrame({
            "k": pd.Categorical.from_codes(np.tile(np.arange(count, dtype=np.int32)[::-1], 2),
                                            labels, ordered=True),
            "v": np.arange(2 * count, dtype=np.int32),
            "tag": pd.Categorical(np.resize(["left", None, "other"], 2 * count),
                                  categories=["unused", "other", "left"], ordered=True),
        })
        # Different dictionary order and right-only labels require real label
        # alignment. L+R fits the native dense domain while half the left
        # rows are unmatched, so every output column is actually gathered.
        right_labels = pd.Index([f"absent{i}" for i in range(count // 2)] +
                                list(labels[:count // 2][::-1]))
        right = pd.DataFrame({
            "k": pd.Categorical.from_codes(np.arange(count, dtype=np.int32), right_labels),
            "v": np.arange(count, dtype=np.float64) * 0.25,
            "tag": pd.Categorical(np.resize([None, "right", "last"], count),
                                  categories=["right", "unused", "last"]),
        })
        self.assertEqual(left.k.array.codes.dtype, np.dtype("int32"))
        self.assertEqual(right.k.array.codes.dtype, np.dtype("int32"))
        want = expected(left, right, "inner")
        before = dict(ma._residency.stats)
        counters = context.counters()
        got = ma.join_unique(left, right, "k", output="pandas", execution="gpu")
        delta = {name: value - before[name] for name, value in ma._residency.stats.items()}
        self.assertEqual(delta["unregistered_imports"], 2 + len(got.columns) - 1)
        physical_bytes = sum(
            len(frame) * (frame[name].array.codes.dtype.itemsize
                          if isinstance(frame[name].dtype, pd.CategoricalDtype)
                          else frame[name].dtype.itemsize)
            for side, frame in enumerate((left, right)) for name in frame
            if not (side == 1 and name == "k"))
        self.assertEqual(delta["imported_bytes"], 4 * (len(left) + len(right)) + physical_bytes - 4 * len(left))
        self.assertEqual(delta["hits"], 0)
        self.assertEqual(delta["native_hit_bytes"], 0)
        self.assertGreater(context.counters()["gpu_dispatches"], counters["gpu_dispatches"])
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        for name, source in (("k", left.k), ("tag_x", left.tag), ("tag_y", right.tag)):
            self.assertEqual(got[name].dtype, source.dtype)
            self.assertFalse(np.shares_memory(got[name].array.codes, source.array.codes))
        left_before, right_before = left.copy(deep=True), right.copy(deep=True)
        got.loc[0, ["k", "v_x", "v_y", "tag_x", "tag_y"]] = [labels[-1], -7, -8., "unused", "unused"]
        pd.testing.assert_frame_equal(left, left_before, check_exact=True)
        pd.testing.assert_frame_equal(right, right_before, check_exact=True)
        saved = got.copy(deep=True)
        left.loc[count // 2, ["k", "v", "tag"]] = [labels[0], -20, "unused"]
        right.loc[count // 2, ["k", "v", "tag"]] = [right_labels[-1], -30., "unused"]
        pd.testing.assert_frame_equal(got, saved, check_exact=True)

    def test_inner_outputs_are_writable_independent_and_keep_source_categories(self):
        for route in routes():
            left = pd.DataFrame({"k": np.array([2, 1, 2, 0], np.int32),
                                 "v": np.array([7, 8, 9, 10], np.int32),
                                 "cat": pd.Categorical(["b", "a", None, "b"],
                                                       categories=["unused", "a", "b"], ordered=True)})
            right = pd.DataFrame({"k": np.array([2, 0], np.int32),
                                  "v": np.array([2.5, -0.0], np.float64),
                                  "cat": pd.Categorical(["x", None], categories=["y", "x"], ordered=True)})
            want = expected(left, right, "inner")
            got = ma.join_unique(left, right, "k", output="pandas", execution=route)
            for column, source, original in (("k", left, "k"), ("v_x", left, "v"), ("v_y", right, "v")):
                self.assertFalse(np.shares_memory(got[column].to_numpy(), source[original].to_numpy()))
            left.loc[0, ["k", "v", "cat"]] = [0, 111, "a"]
            right.loc[0, ["k", "v", "cat"]] = [1, 222., "y"]
            pd.testing.assert_frame_equal(got, want, check_exact=True)
            # Exercise output writes before and after input destruction and
            # another native call, which may reuse cached native allocations.
            got.loc[0, ["v_x", "v_y", "cat_x", "cat_y"]] = [17, 18., "unused", "y"]
            self.assertEqual(left.loc[0, "v"], 111)
            self.assertEqual(right.loc[0, "v"], 222.)
            want.loc[0, ["v_x", "v_y", "cat_x", "cat_y"]] = [17, 18., "unused", "y"]
            del left, right
            gc.collect()
            replacement = pd.DataFrame({"k": np.arange(11, dtype=np.int32), "p": np.arange(11, dtype=np.int64)})
            ma.join_unique(replacement, replacement, "k", output="pandas", execution=route)
            pd.testing.assert_frame_equal(got, want, check_exact=True)
            got.loc[0, "v_y"] = 19.
            self.assertEqual(got.loc[0, "v_y"], 19.)

    def test_readonly_strided_payloads_and_no_matches(self):
        def readonly(values):
            values.flags.writeable = False
            return values

        left = pd.DataFrame({"k": readonly(np.arange(18, dtype=np.int32)[::2]),
                             "v": readonly(np.arange(18, dtype=np.float64)[::2])}, copy=False)
        right = pd.DataFrame({"k": readonly(np.array([4, 0, 8, 2], np.int32)),
                              "w": readonly(np.arange(8, dtype=np.int16)[::2]),
                              "cat": pd.Categorical(["x", None, "y", "x"], categories=["y", "unused", "x"])}, copy=False)
        original_left, original_right = left.copy(deep=True), right.copy(deep=True)
        for route in routes():
            for a, b in ((left, right), (left.assign(k=left.k + 100), right),
                         (left.iloc[:0], right), (left, right.iloc[:0])):
                with self.subTest(route=route, left=len(a), right=len(b)):
                    got = ma.join_unique(a, b, "k", output="pandas", execution=route)
                    pd.testing.assert_frame_equal(got, expected(a, b, "inner"), check_exact=True)
                    if len(got):
                        got.loc[0, ["v", "w", "cat"]] = [91., 92, "unused"]
        pd.testing.assert_frame_equal(left, original_left)
        pd.testing.assert_frame_equal(right, original_right)

    def test_extension_payloads_nullable_keys_and_left_join_fallback(self):
        left = pd.DataFrame({"k": pd.array([None, 2, 1, None, 7], dtype="Int32"),
                             "v": pd.array([1, None, 3, 4, 5], dtype="Int16"),
                             "tag": pd.array(["a", None, "b", "a", "c"], dtype="string"),
                             "flag": pd.array([True, False, None, True, False], dtype="boolean")})
        right = pd.DataFrame({"k": pd.array([1, None, 2], dtype="Int32"),
                              "v": pd.array([2., None, 4.], dtype="Float64"),
                              "when": pd.date_range("2024-01-01", periods=3, tz="UTC")})
        for route in routes():
            for how in ("inner", "left"):
                got = ma.join_unique(left, right, "k", how=how, output="pandas", execution=route)
                pd.testing.assert_frame_equal(got, expected(left, right, how), check_exact=True)

    def test_wide_and_unsupported_payloads_remain_complete(self):
        left = pd.DataFrame({"k": np.array([2, 0, 1, 2], np.int32),
                             **{f"v{i}": np.arange(4, dtype=np.int32) + i for i in range(33)}})
        right = pd.DataFrame({"k": np.array([2, 0], np.int32), "w": np.array([3., 4.])})
        unusual = pd.DataFrame({"k": np.array([2, 0, 1, 2], np.int32),
                                "flag": [True, False, True, False],
                                "half": np.array([1., -0., np.nan, 3.], np.float16),
                                "object": pd.Series([[1], None, {"a": 2}, [3]], dtype=object)})
        for route in routes():
            for frame in (left, unusual):
                got = ma.join_unique(frame, right, "k", output="pandas", execution=route)
                pd.testing.assert_frame_equal(got, expected(frame, right, "inner"), check_exact=True)

    def test_right_dictionary_alignment_keeps_distinct_absent_labels(self):
        # Large unused left dictionaries must not force unbounded dense lookup;
        # different right-only labels must never collapse to one build key.
        for count in (4, 8193):
            labels = [f"label{i}" for i in range(count)]
            left = pd.DataFrame({"k": pd.Categorical([labels[-1], None, labels[0], labels[-1], labels[1]],
                                                       categories=labels, ordered=True),
                                 "row": np.arange(5, dtype=np.int32)})
            right = pd.DataFrame({"k": pd.Categorical(["absent-b", labels[-1], None, "absent-a"],
                                                        categories=["absent-a", labels[-1], "unused", "absent-b"]),
                                  "v": np.array([10, 20, 30, 40], np.int32)})
            for route in routes():
                for how in ("inner", "left"):
                    with self.subTest(count=count, route=route, how=how):
                        got = ma.join_unique(left, right, "k", how=how, output="pandas", execution=route)
                        pd.testing.assert_frame_equal(got, expected(left, right, how), check_exact=True)
                duplicate = pd.concat([right, right.iloc[[0]]], ignore_index=True)
                for a in (left, left.iloc[:0]):
                    with self.assertRaisesRegex(ma.NativeError, "unique build keys"):
                        ma.join_unique(a, duplicate, "k", output="pandas", execution=route)

    def test_sparse_inner_fallback_does_not_hide_duplicate_build_keys(self):
        left = pd.DataFrame({"k": np.array([2**31-1, -2**31, 7, 2**31-1], np.int32),
                             "v": np.array([1, 2, 3, 4], np.int8)})
        right = pd.DataFrame({"k": np.array([-2**31, 2**31-1], np.int32),
                              "w": np.array([7., 8.], np.float64)})
        for route in routes():
            got = ma.join_unique(left, right, "k", output="pandas", execution=route)
            pd.testing.assert_frame_equal(got, expected(left, right, "inner"), check_exact=True)
            for build in (right, pd.DataFrame({"k": np.array([1, 2], np.int32), "w": [7., 8.]})):
                duplicate = pd.concat([build, build.iloc[[0]]], ignore_index=True)
                for probe in (left, left.iloc[:0]):
                    with self.assertRaisesRegex(ma.NativeError, "unique build keys"):
                        ma.join_unique(probe, duplicate, "k", output="pandas", execution=route)


if __name__ == "__main__":
    unittest.main()
