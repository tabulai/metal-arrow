"""Polars grouped-aggregation parity for both explicit native execution routes."""
from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("polars"):
    import polars as pl
    from polars.testing import assert_frame_equal

    from metal_arrow import polars as mp
    from metal_arrow._context import get_context


@unittest.skipUnless(find_spec("polars"), "optional Polars dependency is not installed")
class PolarsRelationalGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.context = get_context()
        except OSError as error:
            raise unittest.SkipTest(f"native library unavailable: {error}") from error
        cls.routes = ["cpu"] + (["gpu"] if cls.context.metal else [])
        cls.specs = [mp.Aggregate("len", alias="rows"), mp.Aggregate("count", "amount", alias="valid"),
                     mp.Aggregate("sum", "amount", alias="revenue")]

    def compare(self, frame, expected, specs=None):
        for route in self.routes:
            with self.subTest(route=route):
                before = self.context.counters()["gpu_dispatches"]
                result = mp.group_agg(frame, by=["region"], aggs=self.specs if specs is None else specs,
                                      execution=route)
                assert_frame_equal(result, expected, check_exact=True)
                if frame.height:
                    self.assertEqual(self.context.counters()["gpu_dispatches"] > before, route == "gpu")

    @staticmethod
    def stock(frame):
        return frame.group_by("region", maintain_order=True).agg(
            pl.len().alias("rows"), pl.col("amount").count().alias("valid"),
            pl.col("amount").sum().alias("revenue"),
        )

    @staticmethod
    def frame(keys, values):
        return pl.DataFrame([pl.Series("region", keys, dtype=pl.Int64), pl.Series("amount", values, dtype=pl.Int64)])

    def test_dense_sliced_independently_chunked_and_wrapping_sums(self):
        def chunks(name, first, second):
            return pl.concat([pl.Series(name, first, dtype=pl.Int64),
                              pl.Series(name, second, dtype=pl.Int64)], rechunk=False)
        low, high = -(1 << 63), (1 << 63) - 1
        keys = chunks("region", [99, 0, None, 255, 7], [0, 255, None, 1])
        values = chunks("amount", [444, high, -10], [low, None, 1, -1, None, 0])
        frame = pl.DataFrame([keys, values]).slice(1)
        expected = self.stock(frame)
        self.assertEqual(expected.rows(), [(0, 2, 2, low), (None, 2, 1, -10), (255, 2, 2, high),
                                           (7, 1, 0, 0), (1, 1, 1, 0)])
        self.compare(frame, expected)

    def test_sparse_retry_keeps_null_key_and_first_group_order(self):
        # A late out-of-range key forces a full dense retry. Thousands of
        # distinct keys exercise sparse table growth while zero and null recur.
        rng = np.random.default_rng(702)
        domain = [-(1 << 63), (1 << 63) - 1, *range(-1800, 1801), None]
        keys = [None, 0] * 1200 + domain + [domain[i] for i in rng.integers(len(domain), size=13000)]
        values = [None if i % 7 == 0 else i % 31 - 15 for i in range(len(keys))]
        frame = self.frame(keys, values)
        expected = self.stock(frame)
        self.assertEqual(expected.height, len(domain))
        self.compare(frame, expected)

    def test_empty_and_all_null_groups(self):
        for keys, values, rows in (([], [], []), ([None, None], [None, None], [(None, 2, 0, 0)]),
                                   ([None, None, None], [1, None, -1], [(None, 3, 2, 0)])):
            with self.subTest(keys=keys, values=values):
                frame = self.frame(keys, values)
                expected = self.stock(frame)
                self.assertEqual(expected.rows(), rows)
                self.assertEqual(expected.dtypes, [pl.Int64, pl.get_index_type(), pl.get_index_type(), pl.Int64])
                self.compare(frame, expected)

    def test_output_order_aliases_subsets_and_keys_as_measure(self):
        frame = self.frame([None, 5, None, -4, 5], [23, None, -4, None, 5])
        group = frame.group_by("region", maintain_order=True)
        specs = [mp.Aggregate("sum", "amount"), mp.Aggregate("len"), mp.Aggregate("sum", "amount", alias="twice")]
        self.compare(frame, group.agg(pl.col("amount").sum(), pl.len(), pl.col("amount").sum().alias("twice")), specs)
        self.compare(frame, group.agg(pl.col("region").count().alias("present")),
                     [mp.Aggregate("count", "region", alias="present")])
        self.compare(frame.select("region"), group.agg(pl.len()), [mp.Aggregate("len")])

    def test_input_changes_are_observed_and_retained_output_owns_its_values(self):
        keys = np.array([5, 9, 5, 9], dtype=np.int64)
        values = np.array([1, 2, 3, 4], dtype=np.int64)
        for route in self.routes:
            with self.subTest(route=route):
                keys[:] = [5, 9, 5, 9]
                values[:] = [1, 2, 3, 4]
                frame = self.frame(keys, values)
                first = mp.group_agg(frame, "region", self.specs, execution=route)
                keys[0], values[1] = 9, -10
                self.assertEqual(frame["region"][0], 9)
                second = mp.group_agg(frame, "region", self.specs, execution=route)
                assert_frame_equal(second, self.stock(frame), check_exact=True)
                del frame, second
                self.assertEqual(first.rows(), [(5, 2, 2, 4), (9, 2, 2, 6)])

    def test_unsupported_specs_and_colliding_output_names(self):
        frame = self.frame([1, 2, None], [11, None, 6])
        with self.assertRaises(pl.exceptions.DuplicateError):
            mp.group_agg(frame, "region", [mp.Aggregate("count", "amount"), mp.Aggregate("sum", "amount")])
        with self.assertRaises(pl.exceptions.DuplicateError):
            mp.group_agg(frame, "region", [mp.Aggregate("len", alias="region")])
        with self.assertRaisesRegex(ValueError, "one measure"):
            mp.group_agg(frame, "region", [mp.Aggregate("count", "region", alias="a"), mp.Aggregate("sum", "amount")])
        with self.assertRaises(TypeError):
            mp.group_agg(frame.with_columns(pl.col("amount").cast(pl.Int32)), "region", self.specs)
        with self.assertRaises(pl.exceptions.ColumnNotFoundError):
            mp.group_agg(frame, "region", [mp.Aggregate("sum", "missing")])
        with self.assertRaises(TypeError):
            mp.group_agg(frame, ["region", "amount"], self.specs)
        with self.assertRaises(ValueError):
            mp.Aggregate("mean", "amount")


if __name__ == "__main__":
    unittest.main()
