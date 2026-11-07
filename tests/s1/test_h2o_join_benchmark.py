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
        from bench.h2o_join_pandas import arrow_query, duck_sql
        cls.np, cls.pd, cls.pa = np, pd, pa
        cls.JoinOracle = JoinOracle
        cls.polars_reference = staticmethod(polars_index_reference)
        cls.arrow_query, cls.duck_sql = staticmethod(arrow_query), staticmethod(duck_sql)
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
                           self.connection.execute(self.duck_sql(self.left, right, key, how)).df()]
                for result in results:
                    self.assertTrue(oracle.verify(result)["exact"])
                    self.assertTrue(oracle.verify(result.iloc[::-1].reset_index(drop=True))["exact"])
                if query == "j3":
                    self.assertEqual(str(results[0].id1_y.dtype), "float64")
                    self.assertEqual(str(results[2].id1_y.dtype), "Int32")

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
