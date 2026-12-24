"""Filtered Parquet scans: native terms against the PyArrow route and Arrow itself."""

from decimal import Decimal
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import col
from metal_arrow import parquet as mp


def _referenced(expr):
    names, stack = set(), [expr._ast] if expr is not None else []
    while stack:
        node = stack.pop()
        if isinstance(node, tuple) and node:
            if node[0] == "col":
                names.add(node[1])
            else:
                stack.extend(node[1:])
    return names


class ParquetFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "data.parquet"
        rng = np.random.default_rng(5)
        n = 20_011
        modes = np.array(["AIR", "MAIL", "SHIP", "RAIL", "TRUCK"])
        cls.source = pa.table({
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "key": pa.array(rng.integers(0, 5_000, n).astype(np.int32)),
            "other": pa.array(rng.integers(0, 5_000, n).astype(np.int32)),
            "day": pa.array(rng.integers(-800, 12_000, n).astype(np.int32)).cast(pa.date32()),
            "price": pa.array([Decimal(int(v)).scaleb(-2) for v in rng.integers(-10**6, 10**6, n)],
                              pa.decimal128(15, 2)),
            "qty": pa.array([Decimal(int(v)) for v in rng.integers(1, 51, n)], pa.decimal128(15, 2)),
            "mode": pa.array(modes[rng.integers(0, 5, n)]),
            "note": pa.array([f"n{v}x{v % 7}" for v in rng.integers(0, 10**6, n)]),
        })
        # Some groups end up with no passing rows for range filters on id.
        pq.write_table(cls.source, cls.path, row_group_size=1_000, store_decimal_as_integer=True,
                       compression="zstd", use_dictionary=["mode", "qty"])
        cls.transforms = {"price": mp.unscaled(scale=2), "qty": mp.whole(scale=2), "day": mp.date_days(),
                          "mode": mp.index_in(["AIR", "MAIL", "SHIP"])}
        # The same values PyArrow-side, as a reference table.
        cls.values = pa.table({
            "id": cls.source["id"], "key": cls.source["key"], "other": cls.source["other"],
            "day": pc.cast(cls.source["day"], pa.int32()),
            "price": mp.unscaled(scale=2)(cls.source["price"]),
            "qty": mp.whole(scale=2)(cls.source["qty"]),
            "mode": pc.index_in(cls.source["mode"], value_set=pa.array(["AIR", "MAIL", "SHIP"])),
            "note": cls.source["note"],
        })

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def engines(self):
        return ("native", "pyarrow") if mp.native_available() else ("pyarrow",)

    def check(self, columns, expected_mask, *, filter=None, isin=None, transforms=None):
        expected = self.values.filter(expected_mask).select(columns)
        # read_parquet rejects transforms of columns a call does not use.
        used = set(columns) | set(isin or ()) | set(_referenced(filter))
        transforms = {k: t for k, t in (transforms or self.transforms).items() if k in used}
        for engine in self.engines():
            with self.subTest(engine=engine, filter=repr(filter), isin=list(isin or ())):
                got = ma.read_parquet(self.path, columns, transforms=transforms,
                                      engine=engine, filter=filter, isin=isin).to_arrow()
                got.validate(full=True)
                self.assertEqual(got.column_names, columns)
                for name in columns:
                    self.assertEqual(got[name].to_pylist(), expected[name].to_pylist(), name)

    def test_ranges_and_filter_only_columns(self):
        v = self.values
        self.check(["id", "price"],
                   pc.and_(pc.greater_equal(v["day"], 100), pc.less(v["day"], 4000)),
                   filter=(col("day") >= 100) & (col("day") < 4000))
        # Literal on the left, and a filter that removes whole row groups.
        self.check(["key", "qty"], pc.and_(pc.less(v["id"], 2500), pc.greater(v["id"], 17_000 - 15_000)),
                   filter=(2500 > col("id")) & (col("id") > 2000))

    def test_column_comparisons_and_decimals(self):
        v = self.values
        self.check(["id", "key"], pc.and_(pc.less(v["key"], v["other"]), pc.greater(v["price"], 0)),
                   filter=(col("key") < col("other")) & (col("price") > 0))
        self.check(["qty"], pc.equal(v["qty"], 7), filter=col("qty") == 7)

    def test_whole_output_checks_only_selected_rows(self):
        path = Path(self.directory.name) / "whole.parquet"
        src = pa.table({"id": [0, 1, 2], "amount": pa.array(
            [Decimal("1.00"), Decimal("1.50"), Decimal("-3.00")], pa.decimal128(15, 2))})
        for integer in (True, False):
            for dictionary in (True, False):
                pq.write_table(src, path, compression="snappy", store_decimal_as_integer=integer,
                               use_dictionary=dictionary)
                for engine in self.engines():
                    with self.subTest(integer=integer, dictionary=dictionary, engine=engine):
                        def read(**conditions):
                            return ma.read_parquet(path, ["amount"], transforms={"amount": mp.whole(2)},
                                                   engine=engine, **conditions).to_arrow()["amount"].to_pylist()

                        self.assertEqual(read(filter=col("id") != 1), [1, -3])
                        self.assertEqual(read(isin={"id": [0]}), [1])
                        self.assertEqual(read(filter=col("id") < 0), [])
                        with patch.dict(os.environ, MA_PARQUET_LIBZSTD="1"):
                            self.assertEqual(read(filter=col("id") == 0), [1])
                        # A residual predicate or sparse key set runs after native filtering.
                        self.assertEqual(read(filter=(col("id") >= 0) & (col("id") + 1 == 3)), [-3])
                        self.assertEqual(read(isin={"id": [0, 2**60]}), [1])
                        for args in ({}, {"filter": col("id") == 1}, {"filter": col("id") + 1 == 2}):
                            with self.assertRaises(ValueError):
                                read(**args)

    def test_whole_predicate_checks_every_input_row(self):
        path = Path(self.directory.name) / "whole-input.parquet"
        pq.write_table(pa.table({"id": [0, 1], "amount": pa.array(
            [Decimal("1.00"), Decimal("1.50")], pa.decimal128(15, 2))}), path, row_group_size=1)
        for engine in self.engines():
            # Even a group rejected by an earlier term must have exact predicate inputs.
            for args in ({"filter": (col("id") == 0) & (col("amount") > 0)},
                         {"filter": (col("id") == 0) & (col("amount") + 1 > 0)},
                         {"filter": col("id") == 0, "isin": {"amount": [1]}}):
                with self.subTest(engine=engine, conditions=repr(args)), self.assertRaises(ValueError):
                    ma.read_parquet(path, ["id"], transforms={"amount": mp.whole(2)}, engine=engine, **args)

    def test_label_codes(self):
        v = self.values
        self.check(["id", "mode"], pc.is_valid(v["mode"]), filter=col("mode").is_valid())
        self.check(["id"], pc.fill_null(pc.equal(v["mode"], 2), False), filter=col("mode") == 2)
        self.check(["id", "mode"], pc.fill_null(pc.not_equal(v["mode"], 1), False), filter=col("mode") != 1)

    def test_boolean_predicates_and_negation(self):
        transforms = {**self.transforms, "note": mp.ends_with("x3")}
        hit = pc.ends_with(self.source["note"], "x3")
        self.check(["id"], hit, filter=col("note"), transforms=transforms)
        self.check(["id", "key"], pc.and_(pc.invert(hit), pc.less(self.values["key"], 100)),
                   filter=~col("note") & (col("key") < 100), transforms=transforms)

    def test_key_sets(self):
        v = self.values
        dense = np.array([3, 3, 17, 4999, 1200, 1201], dtype=np.int64)
        self.check(["id", "key"], pc.is_in(v["key"], value_set=pa.array(dense)), isin={"key": dense})
        # Too sparse for a bitmap: applied after the scan instead.
        sparse = np.array([5, 2**60], dtype=np.int64)
        self.check(["key"], pc.is_in(v["id"], value_set=pa.array(sparse)), isin={"id": sparse})
        # Accept Arrow arrays and Metal Arrow columns of keys.
        keys = pa.array([10, 20, 30], pa.int32())
        self.check(["id"], pc.is_in(v["key"], value_set=keys), isin={"key": ma.table(pa.table({"k": keys})).column("k")})
        empty = np.array([], dtype=np.int64)
        self.check(["id"], pc.is_in(v["key"], value_set=pa.array(empty)), isin={"key": empty})

    def test_isin_keys_must_fit_signed_int64(self):
        path = Path(self.directory.name) / "key-bounds.parquet"
        pq.write_table(pa.table({
            "row_id": pa.array([0, 1, 2, 3], type=pa.int64()),
            "key": pa.array([-(2**63), -1, 0, 2**63 - 1], type=pa.int64()),
        }), path, use_dictionary=False)

        for engine in self.engines():
            def row_ids(keys):
                result = ma.read_parquet(path, ["row_id"], engine=engine, isin={"key": keys})
                return result.to_arrow()["row_id"].to_pylist()

            with self.subTest(engine=engine):
                self.assertEqual(row_ids(np.array([-1], dtype=np.int64)), [1])
                self.assertEqual(row_ids(np.array([2**63 - 1], dtype=np.uint64)), [3])
                self.assertEqual(row_ids(pa.array([None, 2**63 - 1], type=pa.uint64())), [3])
            for value in (2**63, 2**64 - 1):
                for keys in (np.array([value], dtype=np.uint64),
                             pa.array([None, value], type=pa.uint64())):
                    with self.subTest(engine=engine, value=value, input_type=type(keys).__name__):
                        with self.assertRaisesRegex(OverflowError, "isin keys must fit in signed int64"):
                            row_ids(keys)

    def test_residual_conditions(self):
        v = self.values
        mask = pc.and_(pc.or_(pc.less(v["key"], 50), pc.greater(v["other"], 4950)), pc.greater(v["day"], 0))
        self.check(["id"], mask, filter=((col("key") < 50) | (col("other") > 4950)) & (col("day") > 0))
        self.check(["id"], pc.greater(pc.add(v["key"], 1), 4000), filter=col("key") + 1 > 4000)

    def test_years_and_everything_together(self):
        v = self.values
        years = mp.year()(self.source["day"])
        transforms = {**self.transforms, "day": mp.year()}
        mask = pc.and_(pc.and_(pc.equal(years, 1995), pc.is_valid(v["mode"])),
                       pc.is_in(v["other"], value_set=pa.array(np.arange(0, 5000, 3))))
        self.check(["id", "price", "mode"], mask, filter=(col("day") == 1995) & col("mode").is_valid(),
                   isin={"other": np.arange(0, 5000, 3)}, transforms=transforms)

    def test_no_rows(self):
        for engine in self.engines():
            got = ma.read_parquet(self.path, ["id", "mode"], transforms={"mode": self.transforms["mode"]}, engine=engine,
                                  filter=col("id") < 0)
            self.assertEqual(got.num_rows, 0)
            self.assertEqual(got.column_names, ["id", "mode"])


if __name__ == "__main__":
    unittest.main()
