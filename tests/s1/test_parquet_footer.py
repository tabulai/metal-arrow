"""Footers of Parquet files by different writers, as the native routes read them.

The native test of the footer reader checks each file and damaged copies of its footer: reading in
order and in pieces must give what a plain reader gives. Scans and a fused query must then find the
right pages in files with many row groups. Only the native tests may read files with damaged pages: a
query could have the GPU decode them, from which it might not recover. Some TPC-H tests give the plans
wrong statistics for intact pages, because their kernels compare every key with that range.
"""

from collections import Counter
from datetime import date, timedelta
import importlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import metal_arrow as ma
from metal_arrow import _tpch_fused as tf
from metal_arrow import parquet as mp
from metal_arrow.parquet import _plugin
from tpch_tables import SINGLE_PAGES

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = os.environ.get("MA_LIBRARY") or os.environ.get("MA_S1_LIBRARY") or ROOT / ".build/s1/libmetalarrow.dylib"
CHECKER = Path(LIBRARY).parent / "ma_parquet_footer_test"
PRIORITIES = ["1-URGENT", "2-HIGH", "3-MEDIUM", "4-NOT SPECIFIED", "5-LOW"]


def table(rows):
    rng = np.random.default_rng(5)
    words = np.array(["", "a", "word", "a longer label"])
    return pa.table({
        "key": np.arange(rows, dtype=np.int64),
        "number": rng.integers(-2**62, 2**62, rows),
        "small": rng.integers(0, 90, rows).astype(np.int32),
        "day": pa.array(rng.integers(0, 20_000, rows).astype(np.int32)).cast(pa.date32()),
        "price": pa.array(rng.integers(0, 10**9, rows).astype(np.int32)).cast(pa.decimal128(15, 2)),
        "word": words[rng.integers(0, 4, rows)],
        "note": pc.utf8_slice_codeunits(pa.array([str(v) for v in rng.integers(1, 10**18, rows)]), 0, 11),
        "gaps": pa.array(rng.integers(0, 100, rows), mask=rng.random(rows) < 0.01),
    })


def installed(module):
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def write_files(directory):
    """Files whose footers are long enough to be read in pieces, and some with short ones."""
    many = table(70_000)
    for name, rows, options in (
        ("arrow", 70_000, {"row_group_size": 50}),
        ("arrow-plain", 70_000, {"row_group_size": 50, "use_dictionary": False, "compression": "zstd"}),
        ("arrow-index", 70_000, {"row_group_size": 50, "write_page_index": True, "data_page_version": "2.0"}),
        ("arrow-bare", 70_000, {"row_group_size": 50, "write_statistics": False, "store_schema": False}),
        ("few-groups", 1_000, {"row_group_size": 400}),
        ("one-group", 1_000, {}),
        ("no-rows", 0, {}),
    ):
        pq.write_table(many.slice(0, rows), directory / f"{name}.parquet", **options)
    if polars := installed("polars"):
        polars.from_arrow(many).write_parquet(directory / "polars.parquet", row_group_size=50)
    if duckdb := installed("duckdb"):  # its row groups have at least 2,048 rows
        many = table(1_500_000)
        duckdb.sql(f"copy many to '{directory}/duckdb.parquet' (format parquet, compression zstd, row_group_size 2048)")
    return sorted(directory.iterdir())


class ParquetFooterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = write_files(Path(cls.enterClassContext(tempfile.TemporaryDirectory())))

    @unittest.skipUnless(CHECKER.exists(), "the native tests are not built")
    def test_reading_in_order_and_in_pieces(self):
        done = subprocess.run([CHECKER, *self.files], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.count("damaged copies"), len(self.files))

    @unittest.skipUnless(mp.native_available(), "Native Parquet reader unavailable")
    def test_scans(self):
        columns = ["key", "number", "small"]
        for path in self.files:
            with self.subTest(path=path.name):
                got = ma.read_parquet(path, columns, engine="native").to_arrow()
                self.assertTrue(got.equals(pq.read_table(path, columns=columns, use_threads=False)))


class FusedRouteFooterTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q04"):
            self.skipTest("requires the Metal TPC-H fused routes")
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write(self, orders):
        """Four rows of lineitem and a row group for each order; every third order has a late row."""
        first = date(1993, 7, 1)
        keys = np.arange(1, orders + 1)
        labels = np.array(PRIORITIES)[keys % 5]
        pq.write_table(pa.table({"o_orderkey": keys, "o_orderdate": [first] * orders, "o_orderpriority": labels}),
                       self.root / "orders.parquet", compression="zstd", **SINGLE_PAGES)
        late = np.repeat(keys % 3 == 0, 4)
        pq.write_table(pa.table({
            "l_orderkey": np.repeat(keys, 4),
            "l_commitdate": [first] * (4 * orders),
            "l_receiptdate": [first + timedelta(days=int(x)) for x in late],
            "l_comment": [f"{i * 7919 % 10007}" * (i % 5) for i in range(4 * orders)],
        }), self.root / "lineitem.parquet", row_group_size=4, compression="zstd", **SINGLE_PAGES)
        return Counter(labels[keys % 3 == 0].tolist())

    def query(self):
        day = (date(1993, 7, 1) - date(1970, 1, 1)).days
        result = tf.try_tpch_q04(self.root, day, day + 90, PRIORITIES)
        return result and dict(zip(*result.to_pydict().values()))

    def test_many_row_groups(self):
        expected = self.write(3000)
        self.assertGreater((self.root / "lineitem.parquet").stat().st_size, 1 << 20)
        self.assertEqual(self.query(), expected)


if __name__ == "__main__":
    unittest.main()
