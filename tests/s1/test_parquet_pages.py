"""Page decoding routes of the native Parquet reader against PyArrow.

The bundled Zstd route handles uncompressed and Zstd V1 pages; everything
else, and every chunk when MA_PARQUET_LIBZSTD is set, goes through
libparquet. Both must decode the same values, including dictionaries larger
than their data pages, which libparquet's reused page buffer overwrites.
"""

from decimal import Decimal
import itertools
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


@unittest.skipUnless(mp.native_available(), "Native Parquet reader unavailable")
class ParquetPageRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(9)
        n = 9_001
        # Wide, mostly distinct values per group make each dictionary page
        # larger than the index page that follows it.
        words = [f"label-{i:04d}-" + "x" * 40 for i in range(700)]
        cls.source = pa.table({
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "big": pa.array(rng.integers(-2**62, 2**62, n)),
            "small": pa.array(rng.integers(0, 600, n).astype(np.int32)),
            "day": pa.array(rng.integers(0, 20_000, n).astype(np.int32)).cast(pa.date32()),
            "cents": pa.array([Decimal(int(v)).scaleb(-2) for v in rng.integers(-10**9, 10**9, n)],
                              pa.decimal128(15, 2)),
            "word": pa.array([words[i] for i in rng.integers(0, len(words), n)]),
            "note": pa.array([f"n{v}" for v in rng.integers(0, 10**9, n)]),
        })
        cls.transforms = {"cents": mp.unscaled(scale=2), "day": mp.year(),
                          "word": mp.index_in(words[:420:7]), "note": mp.ends_with("7")}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def write(self, compression, dictionary, version, page_size):
        name = f"{compression}-{dictionary}-{version}-{page_size}.parquet"
        path = Path(self.directory.name) / name
        pq.write_table(self.source, path, row_group_size=1_500, compression=compression,
                       use_dictionary=["small", "big", "word"] if dictionary else False,
                       data_page_version=version, data_page_size=page_size, store_decimal_as_integer=True)
        return path

    def test_routes_match_pyarrow(self):
        columns = list(self.source.column_names)
        cases = itertools.product(("zstd", "snappy", "none"), (True, False), ("1.0", "2.0"), (1 << 20, 2048))
        for compression, dictionary, version, page_size in cases:
            path = self.write(compression, dictionary, version, page_size)
            expected = ma.read_parquet(path, columns, transforms=self.transforms, engine="pyarrow").to_arrow()
            for libparquet in (False, True):
                env = {"MA_PARQUET_LIBZSTD": "1"} if libparquet else {}
                with self.subTest(compression=compression, dictionary=dictionary, version=version,
                                  page_size=page_size, libparquet=libparquet), patch.dict(os.environ, env):
                    got = ma.read_parquet(path, columns, transforms=self.transforms, engine="native").to_arrow()
                    got.validate(full=True)
                    self.assertTrue(got.equals(expected))
                    # The filtered route gathers plain pages directly.
                    used = {k: self.transforms[k] for k in ("cents", "word", "note")}
                    filtered = ma.read_parquet(path, ["big", "cents", "word"], transforms=used,
                                               engine="native", filter=(col("small") < 300) & col("note"))
                    mask = pc.and_(pc.less(self.source["small"], 300), pc.ends_with(self.source["note"], "7"))
                    self.assertTrue(filtered.to_arrow().equals(expected.filter(mask).select(["big", "cents", "word"])))


@unittest.skipUnless(mp.native_available(), "Native Parquet reader unavailable")
class DuckDBDictionaryTests(unittest.TestCase):
    """DuckDB writes one PLAIN_DICTIONARY page and one index page per chunk,
    the layout the reader's single-dictionary fast paths decode."""

    def setUp(self):
        try:
            import duckdb
        except ImportError:
            self.skipTest("requires the benchmark's DuckDB writer")
        self.db = duckdb.connect(config={"threads": 1})
        self.addCleanup(self.db.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_dictionaries_larger_than_their_index_pages(self):
        labels = [f"label-{i}" + "x" * 40 for i in range(0, 300, 7)]
        transforms = {"cents": mp.unscaled(scale=2), "word": mp.index_in(labels), "day": mp.year()}
        for compression in ("ZSTD", "SNAPPY", "UNCOMPRESSED"):
            path = self.dir / f"{compression}.parquet"
            # 2,048-row groups with 400 distinct 8-byte values or 300 distinct
            # 46-byte labels: each dictionary outgrows its 9-bit indices.
            self.db.execute(
                "COPY (SELECT i::BIGINT AS id, (i % 400 + 5000000000)::BIGINT AS big,"
                " 'label-' || (i % 300)::VARCHAR || repeat('x', 40) AS word,"
                " DATE '1990-01-01' + (i * 37 % 300)::INTEGER AS day,"
                " ((i * 7919) % 100000 * 0.01)::DECIMAL(15, 2) AS cents FROM range(20011) t(i))"
                f" TO ? (FORMAT PARQUET, COMPRESSION {compression}, ROW_GROUP_SIZE 2048)", [str(path)])
            meta = pq.ParquetFile(path).metadata
            names = [meta.schema.column(i).name for i in range(meta.num_columns)]
            for name in ("big", "word", "day"):
                encodings = meta.row_group(0).column(names.index(name)).encodings
                self.assertEqual(encodings, ("PLAIN_DICTIONARY",), f"{compression} {name} layout changed")
            expected = mp.read_parquet(path, transforms=transforms, engine="pyarrow").to_arrow()
            for libparquet in (False, True):
                env = {"MA_PARQUET_LIBZSTD": "1"} if libparquet else {}
                with self.subTest(compression=compression, libparquet=libparquet), patch.dict(os.environ, env):
                    got = mp.read_parquet(path, transforms=transforms, engine="native").to_arrow()
                    got.validate(full=True)
                    self.assertTrue(got.equals(expected))


if __name__ == "__main__":
    unittest.main()
