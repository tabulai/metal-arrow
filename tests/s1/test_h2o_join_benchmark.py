"""Small independent peer/validator checks; no native performance workloads."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


DEPS = all(importlib.util.find_spec(name) is not None for name in ("duckdb", "polars", "pandas", "pyarrow"))


@unittest.skipUnless(DEPS, "H2O benchmark peer dependencies are optional")
class JoinBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import duckdb
        import numpy as np
        import pandas as pd
        import pyarrow as pa
        from bench.h2o_join_oracle import JoinOracle, polars_index_reference
        from bench.h2o_join_pandas import arrow_query, arrow_code_query, duck_sql, duck_code_query
        cls.np, cls.pd, cls.pa = np, pd, pa
        cls.JoinOracle = JoinOracle
        cls.polars_reference = staticmethod(polars_index_reference)
        cls.arrow_query, cls.duck_sql = staticmethod(arrow_query), staticmethod(duck_sql)
        cls.arrow_code_query = staticmethod(arrow_code_query)
        cls.duck_code_query = staticmethod(duck_code_query)
        def frame(ids, measures):
            d = {name: np.asarray(values, dtype=np.int32) for name, values in ids.items()}
            d.update({"id" + str(int(name[2:]) + 3): pd.Categorical([f"id{v:03d}" for v in values])
                      for name, values in ids.items()})
            d.update(measures)
            return pd.DataFrame(d)
        cls.left = frame({"id1": [1, 2, 3, 1, 2, 3, 1, 2], "id2": [1, 2, 3, 4, 5, 1, 2, 3],
                          "id3": [3, 1, 8, 2, 7, 4, 6, 5]}, {"v1": [i + .125 for i in range(8)]})
        cls.right = {
            "small": frame({"id1": [1, 2, 4]}, {"v2": [.25, .5, .75]}),
            "medium": frame({"id1": [2, 3, 1, 2, 3], "id2": [1, 2, 4, 5, 6]},
                            {"v2": [.25, .5, .75, 1., 1.25]}),
            "big": frame({"id1": [2, 3, 1, 2, 3, 1, 2], "id2": [1, 2, 4, 5, 6, 3, 1],
                           "id3": [1, 3, 4, 5, 6, 7, 9]}, {"v2": [i + .75 for i in range(7)]})}
        cls.connection = duckdb.connect(":memory:", config={"threads": "2"})

    @classmethod
    def tearDownClass(cls):
        cls.connection.close()

    def oracle(self, right_name, key, how):
        right = self.right[right_name]
        reference = self.polars_reference(self.pa.Table.from_pandas(self.left, preserve_index=False),
                                          self.pa.Table.from_pandas(right, preserve_index=False), key, how)
        return self.JoinOracle(self.left, right, key, how, reference)

    def test_all_five_queries_and_peer_output_dtypes(self):
        from bench.h2o_join_pandas import QUERIES
        for query, (name, key, how) in QUERIES.items():
            with self.subTest(query=query):
                right, oracle = self.right[name], self.oracle(name, key, how)
                self.connection.register("h2o_join_left", self.left)
                self.connection.register("h2o_join_right", right)
                results = [self.left.merge(right, on=key, how=how), self.arrow_query(self.left, right, key, how),
                           self.connection.execute(self.duck_sql(self.left, right, key, how)).df(),
                           self.duck_code_query(self.connection, self.left, right, key, how),
                           self.arrow_code_query(self.left, right, key, how)]
                for result in results:
                    self.assertTrue(oracle.verify(result)["exact"])
                    self.assertTrue(oracle.verify(result.iloc[::-1].reset_index(drop=True))["exact"])
                if query == "j3":
                    self.assertEqual(str(results[0].id1_y.dtype), "float64")
                    self.assertEqual(str(results[2].id1_y.dtype), "Int32")
                    self.assertEqual(str(results[3].id1_y.dtype), "float64")
                    self.assertEqual(str(results[4].id1_y.dtype), "float64")

    def test_optimized_peer_outputs_are_writable_and_independent(self):
        from bench.h2o_join_pandas import QUERIES
        for query, (name, key, how) in QUERIES.items():
            right = self.right[name]
            left_before, right_before = self.left.copy(deep=True), right.copy(deep=True)
            for call in (lambda: self.arrow_query(self.left, right, key, how),
                         lambda: self.arrow_code_query(self.left, right, key, how),
                         lambda: self.duck_code_query(self.connection, self.left, right, key, how)):
                with self.subTest(query=query, call=call):
                    result = call()
                    self.oracle(name, key, how).verify(result)
                    for column in result:
                        if isinstance(result[column].dtype, self.pd.CategoricalDtype):
                            categories = result[column].cat.categories
                            result.loc[0, column] = categories[1 if result[column].iloc[0] == categories[0] else 0]
                        else:
                            result.loc[0, column] = -111
                    self.pd.testing.assert_frame_equal(self.left, left_before)
                    self.pd.testing.assert_frame_equal(right, right_before)

    def test_peer_helpers_borrow_codes_without_copying_a_series(self):
        from pandas.core.arrays.categorical import CategoricalAccessor
        from bench.h2o_join_materialize import arrow_to_pandas, code_frames
        from bench.h2o_join_pandas import QUERIES
        dictionary_table = self.pa.Table.from_pandas(self.left, preserve_index=False)
        def forbidden(_):
            raise AssertionError("Series.cat.codes copies the row codes under pandas 3")
        # Prevent both value access and dtype-only access through the copying
        # accessor. The peer joins still construct their own writable outputs.
        with patch.object(CategoricalAccessor, "codes", property(forbidden)):
            decoded = arrow_to_pandas(dictionary_table, {name: self.left[name] for name in self.left})
            a, _ = code_frames(self.left, self.right["small"], "id1")
            for name in ("id4", "id5", "id6"):
                self.assertTrue(self.np.shares_memory(a[name].to_numpy(copy=False), self.left[name].array.codes))
            outputs = []
            for _, (name, key, how) in QUERIES.items():
                for call in (lambda: self.arrow_code_query(self.left, self.right[name], key, how),
                             lambda: self.duck_code_query(self.connection, self.left, self.right[name], key, how)):
                    outputs.append((name, key, how, call()))
        self.pd.testing.assert_frame_equal(decoded, self.left)
        for name, key, how, result in outputs:
            self.assertTrue(self.oracle(name, key, how).verify(result)["exact"])

    def test_code_alignment_uses_labels_and_rejects_bad_key_domains(self):
        from bench.h2o_join_materialize import code_frames
        pd, np = self.pd, self.np
        left = pd.DataFrame({"key": pd.Categorical(["b", "a", "b"], categories=["b", "a"]), "x": [1, 2, 3]})
        right = pd.DataFrame({"key": pd.Categorical(["a", "c", "b"], categories=["c", "b", "a"]), "y": [4, 5, 6]})
        a, b = code_frames(left, right, "key")
        self.assertEqual(a.key.tolist(), [0, 1, 0])
        self.assertEqual(b.key.tolist(), [1, 2, 0])
        self.assertEqual(len(set(b.key)), 3)
        missing = pd.DataFrame({"key": pd.Categorical(["a", None])})
        with self.assertRaises(ValueError):
            code_frames(left, missing, "key")
        invalid = pd.Categorical.from_codes(np.array([0, 1], dtype=np.int8), categories=["a", "b"])
        invalid._codes[1] = 9  # deliberate foreign mutation of the producer's codes
        with self.assertRaises(ValueError):
            code_frames(left, pd.DataFrame({"key": invalid}), "key")
        repeated = pd.Categorical(["a", "b"])
        repeated.categories.values[1] = "a"  # bypass the Index's immutable API
        with self.assertRaises(ValueError):
            code_frames(left, pd.DataFrame({"key": repeated}), "key")

    def test_rejects_changed_payload_fraction_null_duplicate_and_key(self):
        oracle = self.oracle("medium", "id2", "left")
        good = self.left.merge(self.right["medium"], on="id2", how="left")
        for kind in ("float", "fractional-int", "null", "duplicate", "key", "label"):
            with self.subTest(corruption=kind):
                bad = good.copy(deep=True)
                if kind == "float":
                    bad.loc[0, "v1"] += .125
                elif kind == "fractional-int":
                    bad.loc[0, "id1_y"] += .5
                elif kind == "null":
                    bad.loc[0, "v2"] = self.np.nan
                elif kind == "duplicate":
                    bad = self.pd.concat([bad.iloc[:-1], bad.iloc[[0]]], ignore_index=True)
                elif kind == "key":
                    bad.loc[0, "id3"] = 0
                else:
                    bad["id4_x"] = bad.id4_x.cat.add_categories(["wrong"])
                    bad.loc[0, "id4_x"] = "wrong"
                with self.assertRaises(AssertionError):
                    oracle.verify(bad)

    def test_reordered_category_dictionaries_preserve_label_equality(self):
        oracle = self.oracle("small", "id1", "inner")
        result = self.arrow_query(self.left, self.right["small"], "id1", "inner")
        for name in result:
            if isinstance(result[name].dtype, self.pd.CategoricalDtype):
                result[name] = result[name].cat.reorder_categories(result[name].cat.categories[::-1])
        self.assertTrue(oracle.verify(result)["exact"])

    def test_reference_failure_keeps_previous_complete_file(self):
        from bench.h2o_join_oracle import write_reference
        reference = self.pa.table({"id3": self.pa.array([1], type=self.pa.int32()),
                                   "__h2o_right_row": self.pa.array([0], type=self.pa.int32())})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.feather"
            write_reference(reference, path, "fixture-digest", "j1")
            previous = path.read_bytes()
            with patch("bench.h2o_join_oracle.feather.write_feather", side_effect=OSError("full disk")):
                with self.assertRaises(OSError):
                    write_reference(reference, path, "replacement-digest", "j1")
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(Path(directory).glob("*.partial")), [])


if __name__ == "__main__":
    unittest.main()
